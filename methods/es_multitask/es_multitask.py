"""Multi-task ES on MobileWorld with a model-level fitness aggregator (methods/es_multitask/fitness.py).

Per generation every member theta +- sigma eps runs --episodes-per-task episodes of EVERY task in --tasks (same
tasks for all members, so they are compared on the same instances). The per-task mean rewards form R (members x
tasks); --agg turns R into one fitness per member; the update is the antithetic z-scored ES step of es_family.py:
theta += (alpha / N) sum_i (z_i+ - z_i-) eps_i, alpha = kappa * sigma.

Evaluation (gen 0, every --eval-every, last): the center on every task x --eval-reps at --eval-temperature.
Outputs in --out: meta.json, history.jsonl (gen / eval records in the es_family.py format, so
methods/eval.py --history can replay the center), final_stats.json.
Episode loop, scoring and ES server: mwt library.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "workers")]
from mwt.es_client import EsServer  # noqa: E402
from mwt.pool import EpisodePool, Job  # noqa: E402

from methods.es_multitask.fitness import AGGREGATORS, aggregate, es_coeffs  # noqa: E402


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True, help="comma-separated MobileWorld task names")
    p.add_argument("--agg", choices=AGGREGATORS, default="mean")
    p.add_argument("--tau", type=float, default=1.0, help="ztask_softmin temperature")
    p.add_argument("--scope", default="fura_s_paper")
    p.add_argument("--sigma", type=float, default=0.03)
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--episodes-per-task", type=int, default=1)
    p.add_argument("--generations", type=int, default=15)
    p.add_argument("--member-temperature", type=float, default=0.0)
    p.add_argument("--eval-temperature", type=float, default=0.0)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-reps", type=int, default=16)
    p.add_argument("--reward", choices=["partial", "success"], default="partial")
    p.add_argument("--servers", required=True)
    p.add_argument("--envs", required=True, help="container URLs, split evenly over the servers")
    p.add_argument("--max-step", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    args = parse()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = args.tasks.split(",")
    T, K = len(tasks), args.episodes_per_task
    servers = [EsServer(u) for u in args.servers.split(",")]
    env_urls = args.envs.split(",")
    S = len(servers)
    G = len(env_urls) // S
    pool = EpisodePool(env_urls[:S * G], out / "episodes", args.max_step)
    groups = [pool.envs[i * G:(i + 1) * G] for i in range(S)]
    infos = [s.init(args.scope) for s in servers]
    N = 2 * args.pairs
    alpha = args.kappa * args.sigma
    json.dump({**vars(args), "alpha": alpha, "dim": infos[0]["dim"], "rollouts_per_gen": N * T * K,
               "method": "es_multitask"}, open(out / "meta.json", "w"), indent=1)
    log = open(out / "history.jsonl", "a")
    lock = threading.Lock()
    rng = random.Random(args.seed + 1)

    def episodes(si: int, jobs: list, tag: str, kind: str = "train") -> list:
        eps = pool.run([Job(t, temp, crn, None) for t, temp, crn in jobs], servers[si].url, tag, kind, envs=groups[si])
        return [{k: v for k, v in e.record().items() if k in ("task", "ok", "success", "partial", "steps", "error")}
                for e in eps]

    def evaluate(gen: int) -> None:
        t0 = time.time()
        jobs = [(t, args.eval_temperature, None) for t in tasks for _ in range(args.eval_reps)]
        chunks = [jobs[i::S] for i in range(S)]
        with ThreadPoolExecutor(S) as ex:
            res = list(ex.map(lambda i: episodes(i, chunks[i], f"eval_g{gen}/s{i}", "eval"), range(S)))
        flat = [r for rs in res for r in rs if r["ok"]]
        per = {t: [r for r in flat if r["task"] == t] for t in tasks}
        rec = {"kind": "eval", "gen": gen, "time": time.time() - t0,
               "success": {t: float(np.mean([r["success"] for r in v])) if v else None for t, v in per.items()},
               "partial": {t: float(np.mean([r["partial"] for r in v])) if v else None for t, v in per.items()},
               "n": {t: len(v) for t, v in per.items()}, "episodes": flat, "budget": pool.budget()}
        sv = [v for v in rec["success"].values() if v is not None]
        rec["success_mean"], rec["success_min"] = float(np.mean(sv)), float(np.min(sv))
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"eval gen {gen}: mean {rec['success_mean']:.3f} min {rec['success_min']:.3f} {rec['success']} "
              f"{rec['time']:.0f}s", flush=True)

    evaluate(0)
    for gen in range(1, args.generations + 1):
        t0 = time.time()
        seeds = [rng.randrange(1 << 31) for _ in range(args.pairs)]
        crn = [rng.randrange(1 << 31) if args.member_temperature > 0 else None for _ in range(T * K)]
        members = [(i, sd, sign) for i, sd in enumerate(seeds) for sign in (1.0, -1.0)]
        R = np.zeros((N, T))
        detail = [None] * N
        todo = list(range(N))

        def worker(si: int) -> None:
            while True:
                with lock:
                    if not todo:
                        return
                    m = todo.pop(0)
                _, sd, sign = members[m]
                servers[si].perturb(sd, sign * args.sigma)
                try:
                    jobs = [(t, args.member_temperature, crn[j * K + k]) for j, t in enumerate(tasks) for k in range(K)]
                    res = episodes(si, jobs, f"g{gen}/m{m}")
                    if not any(r["ok"] for r in res):  # every episode hit an infrastructure error: retry once
                        res = episodes(si, jobs, f"g{gen}/m{m}_retry")
                finally:
                    servers[si].restore()
                for j, t in enumerate(tasks):
                    ok = [r[args.reward] for r in res if r["task"] == t and r["ok"]]
                    R[m, j] = float(np.mean(ok)) if ok else 0.0
                detail[m] = res

        with ThreadPoolExecutor(S) as ex:
            list(ex.map(worker, range(S)))
        f = aggregate(R, args.agg, args.tau)
        coeffs = es_coeffs(f, alpha)
        for s in servers:
            s.update(seeds, coeffs)
        succ = [r["success"] for d in detail for r in d if r["ok"]]
        rec = {"kind": "gen", "gen": gen, "tasks": tasks, "seeds": seeds, "coeffs": coeffs,
               "fitness": f.tolist(), "R": R.tolist(), "task_mean": R.mean(0).tolist(), "task_std": R.std(0).tolist(),
               "member_success": float(np.mean(succ)) if succ else None, "members": detail,
               "budget": pool.budget(), "time": time.time() - t0}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"gen {gen}: task mean {np.round(R.mean(0), 3).tolist()} std {np.round(R.std(0), 3).tolist()} "
              f"member success {rec['member_success']} {rec['time']:.0f}s", flush=True)
        if gen % args.eval_every == 0 or gen == args.generations:
            evaluate(gen)
    json.dump(servers[0].stats(), open(out / "final_stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()
