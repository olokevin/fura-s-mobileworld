"""EXP-P1-2: Multi-instance D6 (FuRA-S screened success-likelihood ES) trained jointly across F01--F08.

Differences from single-task methods/e3/d6.py:
  - Accepts comma-separated --tasks (e.g. MastodonReplyF01Task,...,MastodonReplyF08Task).
  - Maintains a per-task elite buffer (shortest unique successful trajectories per task, up to --elite-per-task each)
    so the likelihood objective covers all solved training instances rather than collapsing to one instance.
  - Cold start & screened rollouts cycle across training tasks, prioritizing unsolved tasks first so every instance
    gains elite coverage within the matched rollout budget.
  - Evaluates periodically on held-out --eval-tasks (e.g. F09--F16).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "workers")]
from methods.e3.harness import E3Pool, summary  # noqa: E402
from mwt.entropic import entropic  # noqa: E402
from mwt.es_client import EsServer  # noqa: E402
from mwt.logprob import prompt_len, resp_logp  # noqa: E402
from mwt.pool import Job  # noqa: E402

EVAL_PSEED = 10000


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True, help="comma-separated training tasks (e.g. F01..F08)")
    p.add_argument("--eval-tasks", default=None, help="comma-separated eval tasks (default: --tasks)")
    p.add_argument("--scope", default="fura_s_paper")
    p.add_argument("--sigma", type=float, default=0.03)
    p.add_argument("--pairs", type=int, default=24)
    p.add_argument("--rollouts", type=int, default=8, help="rollouts per screened iteration (1 per task across 8 tasks)")
    p.add_argument("--cold-pairs", type=int, default=8)
    p.add_argument("--elite-per-task", type=int, default=1)
    p.add_argument("--keep-per-task", type=int, default=4)
    p.add_argument("--gamma", type=float, default=math.log(2.0))
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--budget", type=int, default=320)
    p.add_argument("--eval-every", type=int, default=8)
    p.add_argument("--eval-reps", type=int, default=4)
    p.add_argument("--perturb", type=float, default=0.0)
    p.add_argument("--ui", default=None)
    p.add_argument("--servers", required=True)
    p.add_argument("--envs", required=True)
    p.add_argument("--max-step", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    args = parse()
    out = Path(args.out)
    (out / "elite").mkdir(parents=True, exist_ok=True)
    train_tasks = args.tasks.split(",")
    eval_tasks = args.eval_tasks.split(",") if args.eval_tasks else train_tasks

    servers = [EsServer(u) for u in args.servers.split(",")]
    env_urls = args.envs.split(",")
    S = len(servers)
    G = len(env_urls) // S
    pool = E3Pool(env_urls[: S * G], out / "episodes", args.max_step)
    groups = [pool.envs[i * G : (i + 1) * G] for i in range(S)]
    infos = [s.init(args.scope) for s in servers]
    json.dump({**vars(args), "dim": infos[0]["dim"], "method": "d6_multi_instance"}, open(out / "meta.json", "w"), indent=1)
    log = open(out / "history.jsonl", "a")
    rng = random.Random(args.seed + 1)
    used, pk = 0, 0
    succ_by_task: dict[str, list] = {t: [] for t in train_tasks}
    state_lock = threading.Lock()

    def goto(si: int, path, sign: float = 1.0) -> None:
        for seeds, cs in (path if sign > 0 else reversed(path)):
            servers[si].update(seeds, [sign * c for c in cs])

    def keep(e) -> dict:
        r = {k: v for k, v in e.record().items() if k in ("task", "ok", "success", "partial", "steps", "error")}
        r["perturbations"] = len(e.extra.get("events", []))
        return r

    def add_success(si: int, e, it: int) -> bool:
        task = e.job.task
        steps = [(m, r) for m, r in e.result.calls if isinstance(r, str) and r]
        if not steps:
            return False
        try:
            t = json.load(open(e.root / task / "traj.json"))
            sig = json.dumps([s.get("action") for s in next(iter(t.values()))["traj"]])
        except Exception:  # noqa: BLE001
            sig = json.dumps([r for _, r in steps])
        with state_lock:
            if any(x["sig"] == sig for x in succ_by_task[task]):
                return False
        st = [prompt_len(servers[si].url, m) for m, _ in steps]
        with state_lock:
            buf = succ_by_task[task]
            if any(x["sig"] == sig for x in buf):
                return False
            buf.append({"n": len(steps), "sig": sig, "steps": [(m, r, x) for (m, r), x in zip(steps, st)], "it": it})
            buf.sort(key=lambda x: (x["n"], -x["it"]))
            del buf[args.keep_per_task :]
            (out / "elite" / f"{task}_elite0.json").write_text(buf[0]["sig"])
        return True

    def rollout_pairs(path, task_member_list, it: int, tag: str) -> list:
        """task_member_list: [(task, seed, sign), ...]"""
        nonlocal used, pk
        todo = list(range(len(task_member_list)))
        res = [None] * len(task_member_list)

        def worker(si: int) -> None:
            nonlocal pk
            goto(si, path)
            try:
                while True:
                    with state_lock:
                        if not todo:
                            return
                        m = todo.pop(0)
                        pk += 1
                        my_pk = pk
                    task, seed, sign = task_member_list[m]
                    servers[si].update([seed], [sign * args.sigma])
                    try:
                        job = Job(task, 0.0, record=True, meta={"perturb": args.perturb, "pseed": 7919 * my_pk, "ui": args.ui})
                        e = pool.run([job], servers[si].url, f"{tag}/m{m}", "train", envs=groups[si])[0]
                        if not e.ok:
                            e = pool.run([job], servers[si].url, f"{tag}/m{m}_retry", "train", envs=groups[si])[0]
                        if e.ok and e.success > 0.5:
                            add_success(si, e, it)
                    finally:
                        servers[si].update([seed], [-sign * args.sigma])
                    res[m] = keep(e)
            finally:
                goto(si, path, -1.0)

        with ThreadPoolExecutor(S) as ex:
            list(ex.map(worker, range(S)))
        used += len(task_member_list)
        return res

    def likelihood(path, members) -> np.ndarray:
        # Equal weight per solved task (so hard/longer tasks aren't drowned out)
        task_steps = []
        for t in train_tasks:
            steps = [x for s in succ_by_task[t][: args.elite_per_task] for x in s["steps"]]
            if steps:
                task_steps.append((t, steps))
        flat = [x for _, st in task_steps for x in st]
        slices = []
        off = 0
        for _, st in task_steps:
            slices.append((off, off + len(st)))
            off += len(st)

        todo = list(range(len(members)))
        lik = np.zeros(len(members))

        def worker(si: int) -> None:
            goto(si, path)
            try:
                while True:
                    with state_lock:
                        if not todo:
                            return
                        m = todo.pop(0)
                    seed, sign = members[m]
                    servers[si].update([seed], [sign * args.sigma])
                    try:
                        with ThreadPoolExecutor(args.concurrency) as ex:
                            lp = list(ex.map(lambda x: resp_logp(servers[si].url, *x), flat))
                    finally:
                        servers[si].update([seed], [-sign * args.sigma])
                    lik[m] = float(np.mean([np.mean(lp[a:b]) for a, b in slices]))
            finally:
                goto(si, path, -1.0)

        with ThreadPoolExecutor(S) as ex:
            list(ex.map(worker, range(S)))
        return lik

    def evaluate(it: int, path) -> float:
        t0 = time.time()
        all_jobs = [(t, k) for t in eval_tasks for k in range(args.eval_reps)]
        parts = [all_jobs[i::S] for i in range(S)]

        def go(i):
            goto(i, path)
            try:
                jobs = [Job(t, 0.0, meta={"perturb": args.perturb, "pseed": EVAL_PSEED + k, "ui": args.ui}) for t, k in parts[i]]
                return pool.run(jobs, servers[i].url, f"eval_i{it}/s{i}", "eval", envs=groups[i])
            finally:
                goto(i, path, -1.0)

        with ThreadPoolExecutor(S) as ex:
            eps = [e for es in ex.map(go, range(S)) for e in es]
        sm = summary(eps)
        per_t = {t: summary([e for e in eps if e.job.task == t])["success"] for t in eval_tasks}
        elite_cov = {t: [x["n"] for x in succ_by_task[t]] for t in train_tasks}
        rec = {
            "kind": "eval", "gen": it, "rollouts": used, "path": path, "summary": sm,
            "success": per_t, "mean_success": sm["success"], "episodes": [keep(e) for e in eps],
            "elite_steps": elite_cov, "time": time.time() - t0, "budget": pool.budget(),
        }
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"eval iter {it} rollouts {used}: mean={sm['success']:.3f} per_t={ {k.replace('MastodonReply',''): round(v,2) for k,v in per_t.items()} } "
              f"solved_elites={sum(1 for v in succ_by_task.values() if v)}/{len(train_tasks)} ({time.time()-t0:.0f}s)", flush=True)
        return sm["success"]

    head = []
    it = 0
    evaluate(0, head)
    task_rr = 0
    while used < args.budget:
        it += 1
        t0 = time.time()
        n_solved = sum(1 for v in succ_by_task.values() if v)
        unsolved = [t for t in train_tasks if not succ_by_task[t]]

        # Cold-start phase until at least half of training tasks have an elite, or pure cold start when 0 solved
        if n_solved == 0:
            seeds = [rng.randrange(1 << 31) for _ in range(args.cold_pairs)]
            members = [(s, sg) for s in seeds for sg in (1.0, -1.0)]
            tm = [(train_tasks[(task_rr + idx) % len(train_tasks)], s, sg) for idx, (s, sg) in enumerate(members)]
            task_rr += len(members)
            res = rollout_pairs(head, tm, it, f"i{it}")
            f = np.array([r["partial"] if r["ok"] else 0.0 for r in res])
            lik, chosen, mode = None, list(range(len(members))), "cold"
        else:
            seeds = [rng.randrange(1 << 31) for _ in range(args.pairs)]
            members = [(s, sg) for s in seeds for sg in (1.0, -1.0)]
            t1 = time.time()
            lik = likelihood(head, members)
            t_lik = time.time() - t1
            n_roll = min(args.rollouts, args.budget - used)
            chosen = [int(i) for i in np.argsort(-lik)[:n_roll]]
            # Prioritize unsolved training tasks in rollouts so elite buffer covers hard instances (e.g. F02, F06, F08)
            roll_tasks = []
            for idx in range(n_roll):
                if unsolved and idx < len(unsolved):
                    roll_tasks.append(unsolved[idx])
                else:
                    roll_tasks.append(train_tasks[(task_rr + idx) % len(train_tasks)])
            task_rr += n_roll
            tm = [(roll_tasks[k], members[i][0], members[i][1]) for k, i in enumerate(chosen)]
            res_c = rollout_pairs(head, tm, it, f"i{it}")
            res = [None] * len(members)
            for i, r in zip(chosen, res_c):
                res[i] = r
            f, mode = lik, "screened"

        q, beta, _ = entropic(f, args.gamma)
        coeffs = [float(args.sigma * (q[2 * j] - q[2 * j + 1])) for j in range(len(seeds))]
        head = head + [(seeds, coeffs)]
        ran = [r for r in res if r is not None]
        rec = {
            "kind": "gen", "gen": it, "mode": mode, "seeds": seeds, "tilt_coeffs": coeffs, "q": q.tolist(),
            "beta": None if math.isinf(beta) else beta, "chosen": chosen, "members": res, "rollouts": used,
            "member_success": float(np.mean([r["success"] for r in ran if r["ok"]] or [0.0])),
            "solved_tasks": sum(1 for v in succ_by_task.values() if v),
            "elite_steps": {t: [x["n"] for x in succ_by_task[t]] for t in train_tasks},
            "time_lik": None if lik is None else t_lik, "budget": pool.budget(), "time": time.time() - t0,
        }
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"iter {it} ({mode}): member_succ={rec['member_success']:.2f} solved={rec['solved_tasks']}/{len(train_tasks)} "
              f"rollouts={used} ({time.time()-t0:.0f}s)", flush=True)
        if it % args.eval_every == 0 or used >= args.budget:
            evaluate(it, head)


if __name__ == "__main__":
    main()
