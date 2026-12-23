"""ES over FuRA-S on a MobileWorld task family (train instances), evaluated on held-out instances.

Per generation: --tasks-per-gen instances are drawn from --train-tasks; every member theta +- sigma eps runs one episode
of each (common to all members, so members are compared on the same instances) at --member-temperature (0 = greedy,
the default ES rollout setting; with T > 0 the episodes use common random numbers). A member's
fitness is its mean reward (checker partial credit, = 1 on success); fitness is z-scored over the population and
theta += (alpha / N) sum_i (z_i+ - z_i-) eps_i, alpha = kappa * sigma (es_single.py's update).
Rollouts per generation = 2 * pairs * tasks-per-gen.

Evaluation (gen 0, every --eval-every, last): the center at --eval-temperature on every test instance x --eval-reps and
every train instance x --train-eval-reps, spread over all servers. Optional --demo-file is in context everywhere.
Outputs in --out: meta.json, history.jsonl (gen and eval records, each with the cumulative rollout budget),
final_stats.json.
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

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / 'workers')]
from mwt.es_client import EsServer  # noqa: E402
from mwt.pool import EpisodePool, Job  # noqa: E402


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train-tasks", required=True)
    p.add_argument("--test-tasks", required=True)
    p.add_argument("--scope", default="fura_s_paper")
    p.add_argument("--sigma", type=float, default=0.03)
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--tasks-per-gen", type=int, default=2)
    p.add_argument("--generations", type=int, default=15)
    p.add_argument("--member-temperature", type=float, default=0.0)
    p.add_argument("--eval-temperature", type=float, default=0.7)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-reps", type=int, default=2)
    p.add_argument("--train-eval-reps", type=int, default=1)
    p.add_argument("--reward", choices=["partial", "success"], default="partial")
    p.add_argument("--servers", required=True)
    p.add_argument("--envs", required=True, help="container URLs, split evenly over the servers")
    p.add_argument("--max-step", type=int, default=30)
    p.add_argument("--demo-file", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    args = parse()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train, test = args.train_tasks.split(","), args.test_tasks.split(",")
    servers = [EsServer(u) for u in args.servers.split(",")]
    env_urls = args.envs.split(",")
    S = len(servers)
    G = len(env_urls) // S
    assert G >= args.tasks_per_gen, f"need >= {args.tasks_per_gen} containers per server"
    pool = EpisodePool(env_urls[:S * G], out / "episodes", args.max_step)
    groups = [pool.envs[i * G:(i + 1) * G] for i in range(S)]
    demo = open(args.demo_file).read() if args.demo_file else None
    infos = [s.init(args.scope) for s in servers]
    N = 2 * args.pairs
    alpha = args.kappa * args.sigma
    json.dump({**vars(args), "alpha": alpha, "dim": infos[0]["dim"], "rollouts_per_gen": N * args.tasks_per_gen},
              open(out / "meta.json", "w"), indent=1)
    log = open(out / "history.jsonl", "a")
    lock = threading.Lock()
    rng = random.Random(args.seed + 1)

    def episodes(si: int, jobs: list, tag: str, kind: str = "train") -> list:
        """jobs: (task, temperature, crn_seed or None); run on server si's container group."""
        eps = pool.run([Job(t, temp, crn, demo) for t, temp, crn in jobs], servers[si].url, tag, kind, envs=groups[si])
        return [{k: v for k, v in e.record().items() if k in ("task", "ok", "success", "partial", "steps", "error")}
                for e in eps]

    def evaluate(gen: int) -> None:
        t0 = time.time()
        jobs = [(t, args.eval_temperature, None, "test") for t in test for _ in range(args.eval_reps)]
        jobs += [(t, args.eval_temperature, None, "train") for t in train for _ in range(args.train_eval_reps)]
        chunks = [jobs[i::S] for i in range(S)]
        with ThreadPoolExecutor(S) as ex:
            res = list(ex.map(lambda i: episodes(i, [j[:3] for j in chunks[i]], f"eval_g{gen}/s{i}", "eval"),
                              range(S)))
        flat = [(j[3], r) for i in range(S) for j, r in zip(chunks[i], res[i])]
        rec = {"kind": "eval", "gen": gen, "time": time.time() - t0}
        for split in ("test", "train"):
            rs = [r for s, r in flat if s == split and r["ok"]]
            rec[f"{split}_success"] = float(np.mean([r["success"] for r in rs])) if rs else None
            rec[f"{split}_partial"] = float(np.mean([r["partial"] for r in rs])) if rs else None
            rec[f"{split}_n"] = len(rs)
        rec["episodes"] = [{"split": s, **r} for s, r in flat]
        rec["budget"] = pool.budget()
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"eval gen {gen}: test {rec['test_success']} ({rec['test_n']}) train {rec['train_success']} "
              f"({rec['train_n']}) {rec['time']:.0f}s", flush=True)

    evaluate(0)
    for gen in range(1, args.generations + 1):
        t0 = time.time()
        tasks = rng.sample(train, args.tasks_per_gen)
        seeds = [rng.randrange(1 << 31) for _ in range(args.pairs)]
        crn = [rng.randrange(1 << 31) if args.member_temperature > 0 else None for _ in tasks]
        members = [(i, sd, sign) for i, sd in enumerate(seeds) for sign in (1.0, -1.0)]
        fitness, detail = [None] * N, [None] * N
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
                    jobs = [(t, args.member_temperature, c) for t, c in zip(tasks, crn)]
                    res = episodes(si, jobs, f"g{gen}/m{m}")
                    if not any(r["ok"] for r in res):  # every episode hit an infrastructure error: retry once
                        res = episodes(si, jobs, f"g{gen}/m{m}_retry")
                finally:
                    servers[si].restore()
                ok = [r for r in res if r["ok"]]
                fitness[m] = float(np.mean([r[args.reward] for r in ok])) if ok else 0.0
                detail[m] = res

        with ThreadPoolExecutor(S) as ex:
            list(ex.map(worker, range(S)))
        f = np.array(fitness)
        if f.std() > 0:
            z = (f - f.mean()) / (f.std() + 1e-8)
            coeffs = [float(alpha / N * (z[2 * i] - z[2 * i + 1])) for i in range(args.pairs)]
        else:  # no fitness variance: zero update
            coeffs = [0.0] * args.pairs
        for s in servers:
            s.update(seeds, coeffs)
        succ = [r["success"] for d in detail for r in d if r["ok"]]
        rec = {"kind": "gen", "gen": gen, "tasks": tasks, "seeds": seeds, "coeffs": coeffs, "fitness": fitness,
               "fitness_mean": float(f.mean()), "fitness_std": float(f.std()),
               "member_success": float(np.mean(succ)) if succ else None, "n_success": int(sum(succ)),
               "members_with_success": int(sum(any(r["success"] for r in d) for d in detail)),
               "members": detail, "budget": pool.budget(), "time": time.time() - t0}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"gen {gen} {tasks}: fitness {f.mean():.3f} std {f.std():.3f} member success {rec['member_success']} "
              f"{rec['time']:.0f}s", flush=True)
        if gen % args.eval_every == 0 or gen == args.generations:
            evaluate(gen)
    json.dump(servers[0].stats(), open(out / "final_stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()
