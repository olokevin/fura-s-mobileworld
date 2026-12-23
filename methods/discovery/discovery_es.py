"""Discovery-ES: fast BP-free specialist search on one MobileWorld task.

Ideas from TTT-Discover (arXiv 2601.16175) moved to parameter space:
- entropic update: from state s, 16 antithetic members s +- sigma eps_j (--episodes greedy episodes each) give rewards
  r; q = softmax(beta r) with beta set by KL(q || uniform) = ln 2 (mwt/entropic.py); the new point is the
  mean of the tilted search distribution, s + sigma sum_j (q_j+ - q_j-) eps_j (replaces ES's z-scored mean step);
- --select chain: always expand the newest tilt point (iterative, like ES);
  --select puct: archive of states (tilt points and the best member of every expansion) chosen by PUCT
  (mwt/archive.py), so the search can return to under-visited good states instead of following one chain.
Model evaluated for the learning curve: chain = current head; puct = archive incumbent (expanded state with best Q).
--fitness succlik (D4): member episodes are recorded; every successful episode
  goes into a buffer (last --buffer successes); member fitness = mean over buffer steps of log pi_member(a_t | s_t) by
  teacher forcing (vLLM prompt_logprobs, no environment). Until the first success exists the fitness is the outcome.
--stop-after K: stop after K consecutive evaluations with success 1.0.
--init HIST:ITER (chain only): continue from the state evaluated at iteration ITER of an earlier run's history.jsonl
  (its path and training-rollout count carry over; iterations continue from ITER). The success buffer is not saved,
  so it starts empty.
Outputs in --out: meta.json, history.jsonl, episodes/ (traj.json + result.txt of every episode).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "workers")]
from mwt.archive import Archive  # noqa: E402
from mwt.entropic import entropic  # noqa: E402
from mwt.es_client import EsServer  # noqa: E402
from mwt.logprob import prompt_len, resp_logp  # noqa: E402
from mwt.pool import EpisodePool, Job  # noqa: E402


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--select", choices=["chain", "puct"], default="chain")
    p.add_argument("--scope", default="fura_s_paper")
    p.add_argument("--sigma", type=float, default=0.03)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--episodes", type=int, default=4, help="episodes per member")
    p.add_argument("--gamma", type=float, default=math.log(2.0), help="KL(q || uniform) target")
    p.add_argument("--c", type=float, default=1.0, help="PUCT exploration constant")
    p.add_argument("--cap", type=int, default=64, help="archive size")
    p.add_argument("--budget", type=int, default=960, help="training rollouts")
    p.add_argument("--eval-every", type=int, default=2, help="expansions between evaluations")
    p.add_argument("--eval-reps", type=int, default=16)
    p.add_argument("--reward", choices=["partial", "success"], default="partial")
    p.add_argument("--fitness", choices=["outcome", "succlik"], default="outcome")
    p.add_argument("--buffer", type=int, default=8, help="succlik: successful episodes kept")
    p.add_argument("--concurrency", type=int, default=8, help="succlik: parallel scoring requests per server")
    p.add_argument("--stop-after", type=int, default=0, help="stop after K consecutive evals at success 1.0 (0 = off)")
    p.add_argument("--init", default=None, help="HIST:ITER, continue a chain from that run's eval state")
    p.add_argument("--servers", required=True)
    p.add_argument("--envs", required=True)
    p.add_argument("--max-step", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    return p.parse_args()


def dist(path, sigma: float) -> float:
    """Distance from theta_0 in units of sigma (noise directions are ~orthogonal)."""
    return math.sqrt(sum(c * c for _, cs in path for c in cs)) / sigma


def main() -> None:
    args = parse()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    servers = [EsServer(u) for u in args.servers.split(",")]
    env_urls = args.envs.split(",")
    S = len(servers)
    G = len(env_urls) // S
    pool = EpisodePool(env_urls[:S * G], out / "episodes", args.max_step)
    groups = [pool.envs[i * G:(i + 1) * G] for i in range(S)]
    infos = [s.init(args.scope) for s in servers]
    json.dump({**vars(args), "dim": infos[0]["dim"], "method": "discovery_es"}, open(out / "meta.json", "w"), indent=1)
    log = open(out / "history.jsonl", "a")
    rng = random.Random(args.seed + 1)
    used = 0

    def goto(si: int, path, sign: float = 1.0) -> None:
        for seeds, cs in (path if sign > 0 else reversed(path)):
            servers[si].update(seeds, [sign * c for c in cs])

    succ_buf = []  # successful episodes: [(messages, response, prompt_len), ...] per episode

    def episodes(si: int, n: int, tag: str, kind: str = "train") -> list:
        rec = args.fitness == "succlik" and kind == "train"
        eps = pool.run([Job(args.task, 0.0, None, None, record=rec) for _ in range(n)], servers[si].url, tag, kind,
                       envs=groups[si])
        if rec:
            for e in eps:
                if e.ok and e.success > 0.5:
                    steps = [(m, r) for m, r in e.result.calls if isinstance(r, str) and r]
                    if steps:
                        starts = [prompt_len(servers[si].url, m) for m, _ in steps]
                        succ_buf.append([(m, r, st) for (m, r), st in zip(steps, starts)])
                        del succ_buf[:-args.buffer]
        return [{k: v for k, v in e.record().items() if k in ("task", "ok", "success", "partial", "steps", "error")}
                for e in eps]

    def succlik(path, seeds) -> np.ndarray:
        """Mean teacher-forced log-prob of the buffer steps under each member (+eps_0, -eps_0, +eps_1, ...)."""
        flat = [x for ep in succ_buf for x in ep]
        members = [(j, sign) for j in range(len(seeds)) for sign in (1.0, -1.0)]
        todo = list(range(len(members)))
        out = np.zeros(len(members))

        def worker(si: int) -> None:
            goto(si, path)
            try:
                while True:
                    try:
                        m = todo.pop(0)
                    except IndexError:
                        return
                    j, sign = members[m]
                    servers[si].update([seeds[j]], [sign * args.sigma])
                    try:
                        with ThreadPoolExecutor(args.concurrency) as ex:
                            lp = list(ex.map(lambda x: resp_logp(servers[si].url, x[0], x[1], x[2]), flat))
                    finally:
                        servers[si].update([seeds[j]], [-sign * args.sigma])
                    out[m] = float(np.mean(lp))
            finally:
                goto(si, path, -1.0)

        with ThreadPoolExecutor(S) as ex:
            list(ex.map(worker, range(S)))
        return out

    def utility(res: list) -> float:
        ok = [r[args.reward] for r in res if r["ok"]]
        return float(np.mean(ok)) if ok else 0.0

    def evaluate(it: int, path, sid) -> float:
        t0 = time.time()
        n = [args.eval_reps // S + (i < args.eval_reps % S) for i in range(S)]

        def run(i):
            goto(i, path)
            try:
                return episodes(i, n[i], f"eval_i{it}/s{i}", "eval")
            finally:
                goto(i, path, -1.0)

        with ThreadPoolExecutor(S) as ex:
            res = list(ex.map(run, range(S)))
        flat = [r for rs in res for r in rs if r["ok"]]
        succ = float(np.mean([r["success"] for r in flat])) if flat else 0.0
        rec = {"kind": "eval", "gen": it, "rollouts": used, "state": sid, "dist_sigma": dist(path, args.sigma),
               "path": path, "time": time.time() - t0, "success": {args.task: succ}, "n": {args.task: len(flat)},
               "episodes": flat, "budget": pool.budget()}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"eval iter {it} rollouts {used} state {sid} dist {rec['dist_sigma']:.2f}sigma: success {succ:.3f} "
              f"({len(flat)} ep) {rec['time']:.0f}s", flush=True)
        return succ

    def expand(path, seeds, it: int) -> np.ndarray:
        """Rewards of the 16 antithetic members around `path`, ordered (+eps_0, -eps_0, +eps_1, ...)."""
        nonlocal used
        members = [(j, sign) for j in range(len(seeds)) for sign in (1.0, -1.0)]
        todo = list(range(len(members)))
        res = [None] * len(members)

        def worker(si: int) -> None:
            goto(si, path)
            try:
                while True:
                    try:
                        m = todo.pop(0)
                    except IndexError:
                        return
                    j, sign = members[m]
                    servers[si].update([seeds[j]], [sign * args.sigma])
                    try:
                        r = episodes(si, args.episodes, f"i{it}/m{m}")
                        if not any(x["ok"] for x in r):
                            r = episodes(si, args.episodes, f"i{it}/m{m}_retry")
                    finally:
                        servers[si].update([seeds[j]], [-sign * args.sigma])
                    res[m] = r
            finally:
                goto(si, path, -1.0)

        with ThreadPoolExecutor(S) as ex:
            list(ex.map(worker, range(S)))
        used += args.episodes * len(members)
        return np.array([utility(r) for r in res]), res

    it = 0
    init = None
    if args.init:
        assert args.select == "chain", "--init continues a chain"
        hist, k = args.init.rsplit(":", 1)
        init = next(d for d in map(json.loads, open(hist)) if d["kind"] == "eval" and d["gen"] == int(k))
        used, it = int(init["rollouts"]), int(k)
    root_R = evaluate(it, [] if init is None else init["path"], 0)
    streak = 0
    arch = Archive(root_R, args.c, args.cap, args.gamma)
    head = arch.states[0] if init is None else arch.add(init["path"], root_R, 0, "tilt")
    while used < args.budget:
        it += 1
        t0 = time.time()
        if args.select == "chain":
            s = head
            sc = None
        else:
            sc = arch.scores()
            s = arch.select()
        seeds = [rng.randrange(1 << 31) for _ in range(args.pairs)]
        r, res = expand(s.path, seeds, it)
        lik, t_lik = None, time.time()
        if args.fitness == "succlik" and succ_buf:
            lik = succlik(s.path, seeds)
        t_lik = time.time() - t_lik
        q, beta, v = entropic(r if lik is None else lik, args.gamma)
        coeffs = [float(args.sigma * (q[2 * j] - q[2 * j + 1])) for j in range(args.pairs)]
        arch.backup(s, r)
        tilt = arch.add(s.path + [(seeds, coeffs)], v, s.sid, "tilt")
        b = int(np.argmax(r))
        best = arch.add(s.path + [([seeds[b // 2]], [args.sigma * (1.0 if b % 2 == 0 else -1.0)])], r[b], s.sid,
                        "member")
        head = tilt
        rec = {"kind": "gen", "gen": it, "tasks": [args.task], "selected": s.sid, "selected_kind": s.kind,
               "selected_n": s.n, "scores": sc, "seeds": seeds, "rewards": r.tolist(), "q": q.tolist(),
               "beta": None if math.isinf(beta) else beta, "soft_value": v, "tilt": tilt.sid, "best_member": best.sid,
               "tilt_coeffs": coeffs, "dist_sigma": dist(tilt.path, args.sigma), "members": res, "rollouts": used,
               "archive": {k: {"R": x.R, "Q": x.Q(args.gamma), "n": x.n, "parent": x.parent, "kind": x.kind}
                           for k, x in arch.states.items()},
               "member_success": float(np.mean([x["success"] for m in res for x in m if x["ok"]])),
               "fitness": args.fitness if lik is not None else "outcome",
               "succlik": None if lik is None else lik.tolist(), "buffer_eps": len(succ_buf),
               "buffer_steps": sum(map(len, succ_buf)), "time_succlik": t_lik,
               "budget": pool.budget(), "time": time.time() - t0}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        lk = "" if lik is None else f" succlik [{lik.min():.2f}, {lik.max():.2f}] buffer {len(succ_buf)} ({t_lik:.0f}s)"
        print(f"iter {it}: expanded {s.sid} ({s.kind}, n {s.n}) r max {r.max():.3f} mean {r.mean():.3f} "
              f"beta {beta:.2f} V {v:.3f}{lk}; archive {len(arch.states)}; rollouts {used}; {rec['time']:.0f}s",
              flush=True)
        if it % args.eval_every == 0 or used >= args.budget:
            inc = head if args.select == "chain" else arch.incumbent()
            streak = streak + 1 if evaluate(it, inc.path, inc.sid) >= 1.0 else 0
            if args.stop_after and streak >= args.stop_after:
                print(f"stop: {streak} consecutive evaluations at 1.0", flush=True)
                break


if __name__ == "__main__":
    main()
