"""EXP-TD: Direct online FuRA-S ES adaptation on a shifted deployment environment (real Android UI + runtime shift).

Supports:
  - Compound real-Android deployment shift via --ui (e.g. "font+density+dark") AND --perturb (e.g. 0.15).
  - Optional --init-history HIST:ITER (or ES history.jsonl) to warm-start directly from an offline clean-trained
    specialist, testing how fast ES adapts an offline specialist when train-deployment discrepancy breaks it!
  - Uses D6 (screened success-likelihood + cold-start outcome ES) with 0 external LLM, strictly forward-only.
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
from mwt.es_client import EsServer, load_gens  # noqa: E402
from mwt.logprob import prompt_len, resp_logp  # noqa: E402
from mwt.pool import Job  # noqa: E402

EVAL_PSEED = 10000


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--scope", default="fura_s_paper")
    p.add_argument("--sigma", type=float, default=0.03)
    p.add_argument("--pairs", type=int, default=24)
    p.add_argument("--rollouts", type=int, default=4)
    p.add_argument("--cold-pairs", type=int, default=8)
    p.add_argument("--elite", type=int, default=2)
    p.add_argument("--keep", type=int, default=8)
    p.add_argument("--gamma", type=float, default=math.log(2.0))
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--budget", type=int, default=240)
    p.add_argument("--eval-every", type=int, default=4)
    p.add_argument("--eval-reps", type=int, default=16)
    p.add_argument("--perturb", type=float, default=0.15)
    p.add_argument("--ui", default="font+density+dark")
    p.add_argument("--init-history", default=None, help="optional ES history.jsonl (or d6 history.jsonl:ITER) to warm-start")
    p.add_argument("--servers", required=True)
    p.add_argument("--envs", required=True)
    p.add_argument("--max-step", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    return p.parse_args()


def load_init_path(spec: str):
    if ":" in spec:
        hist, k = spec.rsplit(":", 1)
        return next(d for d in map(json.loads, open(hist)) if d["kind"] == "eval" and d["gen"] == int(k))["path"]
    gens = load_gens(spec)
    return [(r["seeds"], r["coeffs"]) for r in gens]


def main() -> None:
    args = parse()
    out = Path(args.out)
    (out / "elite").mkdir(parents=True, exist_ok=True)
    servers = [EsServer(u) for u in args.servers.split(",")]
    env_urls = args.envs.split(",")
    S = len(servers)
    G = len(env_urls) // S
    pool = E3Pool(env_urls[: S * G], out / "episodes", args.max_step)
    groups = [pool.envs[i * G : (i + 1) * G] for i in range(S)]
    infos = [s.init(args.scope) for s in servers]

    init_path = load_init_path(args.init_history) if args.init_history else []
    if init_path:
        print(f"Warm-starting with {len(init_path)} ES updates from {args.init_history}", flush=True)
        for s in servers:
            for seeds, cs in init_path:
                s.update(seeds, cs)

    json.dump({**vars(args), "dim": infos[0]["dim"], "method": "d6_deploy_shift"}, open(out / "meta.json", "w"), indent=1)
    log = open(out / "history.jsonl", "a")
    rng = random.Random(args.seed + 1)
    used, pk = 0, 0
    succ = []
    state_lock = threading.Lock()

    def goto(si: int, path, sign: float = 1.0) -> None:
        for seeds, cs in (path if sign > 0 else reversed(path)):
            servers[si].update(seeds, [sign * c for c in cs])

    def keep(e) -> dict:
        r = {k: v for k, v in e.record().items() if k in ("task", "ok", "success", "partial", "steps", "error")}
        r["perturbations"] = len(e.extra.get("events", []))
        return r

    def add_success(si: int, e, it: int) -> bool:
        steps = [(m, r) for m, r in e.result.calls if isinstance(r, str) and r]
        if not steps:
            return False
        try:
            t = json.load(open(e.root / e.job.task / "traj.json"))
            sig = json.dumps([s.get("action") for s in next(iter(t.values()))["traj"]])
        except Exception:  # noqa: BLE001
            sig = json.dumps([r for _, r in steps])
        with state_lock:
            if any(x["sig"] == sig for x in succ):
                return False
        st = [prompt_len(servers[si].url, m) for m, _ in steps]
        with state_lock:
            if any(x["sig"] == sig for x in succ):
                return False
            succ.append({"n": len(steps), "sig": sig, "steps": [(m, r, x) for (m, r), x in zip(steps, st)], "it": it})
            succ.sort(key=lambda x: (x["n"], -x["it"]))
            del succ[args.keep :]
            for k, x in enumerate(succ[: args.elite]):
                (out / "elite" / f"elite{k}.json").write_text(x["sig"])
        return True

    def rollout(path, members, it: int, tag: str) -> list:
        nonlocal used, pk
        todo = list(range(len(members)))
        res = [None] * len(members)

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
                    seed, sign = members[m]
                    servers[si].update([seed], [sign * args.sigma])
                    try:
                        job = Job(args.task, 0.0, record=True, meta={"perturb": args.perturb, "pseed": 7919 * my_pk, "ui": args.ui})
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
        used += len(members)
        return res

    def likelihood(path, members) -> np.ndarray:
        flat = [x for s in succ[: args.elite] for x in s["steps"]]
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
                    lik[m] = float(np.mean(lp))
            finally:
                goto(si, path, -1.0)

        with ThreadPoolExecutor(S) as ex:
            list(ex.map(worker, range(S)))
        return lik

    def evaluate(it: int, path) -> float:
        t0 = time.time()
        reps = list(range(args.eval_reps))
        parts = [reps[i::S] for i in range(S)]

        def go(i):
            goto(i, path)
            try:
                jobs = [Job(args.task, 0.0, meta={"perturb": args.perturb, "pseed": EVAL_PSEED + k, "ui": args.ui}) for k in parts[i]]
                return pool.run(jobs, servers[i].url, f"eval_i{it}/s{i}", "eval", envs=groups[i])
            finally:
                goto(i, path, -1.0)

        with ThreadPoolExecutor(S) as ex:
            eps = [e for es in ex.map(go, range(S)) for e in es]
        sm = summary(eps)
        rec = {
            "kind": "eval", "gen": it, "rollouts": used, "path": init_path + path, "delta_path": path,
            "summary": sm, "success": {args.task: sm["success"]}, "episodes": [keep(e) for e in eps],
            "elite_steps": [x["n"] for x in succ], "time": time.time() - t0, "budget": pool.budget(),
        }
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"eval iter {it} rollouts {used}: success {sm['success']:.3f} steps {sm['steps_success']} "
              f"recovery {sm['recovery']} elite {[x['n'] for x in succ]} ({time.time() - t0:.0f}s)", flush=True)
        return sm["success"]

    head = []
    it = 0
    evaluate(0, head)
    while used < args.budget:
        it += 1
        t0 = time.time()
        if not succ:
            seeds = [rng.randrange(1 << 31) for _ in range(args.cold_pairs)]
            members = [(s, sg) for s in seeds for sg in (1.0, -1.0)]
            res = rollout(head, members, it, f"i{it}")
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
            res_c = rollout(head, [members[i] for i in chosen], it, f"i{it}")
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
            "elite_steps": [x["n"] for x in succ], "time_lik": None if lik is None else t_lik,
            "budget": pool.budget(), "time": time.time() - t0,
        }
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"iter {it} ({mode}): member_succ={rec['member_success']:.2f} elite={rec['elite_steps']} rollouts={used} ({time.time()-t0:.0f}s)", flush=True)
        if it % args.eval_every == 0 or used >= args.budget:
            evaluate(it, head)


if __name__ == "__main__":
    main()
