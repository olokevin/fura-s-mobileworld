"""Plain ES (members roll out themselves) on one MobileWorld task, with a step-derived member fitness.

Same loop and update as es_family.py (the demo1 C0 control): every member theta +- sigma eps_i runs --episodes
episodes of --task at --member-temperature (common random numbers if > 0; 0 = greedy), fitness is z-scored over the
population and theta += (alpha / N) sum_i (z_i+ - z_i-) eps_i, alpha = kappa * sigma. The center is evaluated at
--temperature. Only the member fitness differs (--fitness):

  outcome  mean checker partial credit over the member's episodes (= C0).
  anchor   population-pooled anchor advantage. All steps of all members' episodes of the generation are grouped by
           screenshot dHash (anchor states, mwt.rewards.anchor_groups). With G_t = gamma^(T-1-t) R (R = partial credit),
           V(g) = mean G over the steps in group g and Q(g, a) = mean G over the steps in g whose action falls in the
           same action bucket a; A_t = Q(g_t, a_t) - V(g_t) (0 if g was seen in only one episode). A member's fitness
           is the mean over its episodes of sum_t A_t: by the performance-difference lemma this estimates
           J(member) - J(population), and pooling Q over the population removes the member's own luck.
  dense    R + beta * progress - lam * malformed_frac. progress = max_t phi(s_t), where phi(s) = (k+1)/L for the
           earliest step k (dHash match) of a successful episode of length L from another episode of this generation,
           max over those episodes; 0 if s matches none.
           malformed_frac = share of the episode's steps whose tool call does not parse.

Outputs in --out: meta.json, history.jsonl (gen records with per-episode steps, hashes and action buckets; eval
records), final_stats.json. --resume replays history.jsonl onto fresh servers and continues.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / 'workers')]
from mwt.es_client import EsServer  # noqa: E402
from mwt.pool import EpisodePool, Job  # noqa: E402
from mwt.rewards import action_bucket, anchor_groups, dhash_image, malformed  # noqa: E402


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--fitness", choices=["outcome", "anchor", "dense"], required=True)
    p.add_argument("--scope", default="fura_s_paper")
    p.add_argument("--sigma", type=float, default=0.03)
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--episodes", type=int, default=4, help="episodes per member")
    p.add_argument("--generations", type=int, default=15)
    p.add_argument("--temperature", type=float, default=0.7, help="eval temperature (and member, unless set below)")
    p.add_argument("--member-temperature", type=float, default=None,
                   help="member rollout temperature; 0 = greedy (no CRN needed). Default: --temperature")
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-reps", type=int, default=16)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--hash-thr", type=int, default=10, help="dHash Hamming distance (of 256 bits) for one anchor")
    p.add_argument("--coord-bin", type=int, default=108, help="pixel bin of click coordinates for action buckets")
    p.add_argument("--beta", type=float, default=0.5, help="dense: weight of progress")
    p.add_argument("--lam", type=float, default=0.5, help="dense: weight of the malformed-step fraction")
    p.add_argument("--servers", required=True)
    p.add_argument("--envs", required=True, help="container URLs, split evenly over the servers")
    p.add_argument("--max-step", type=int, default=30)
    p.add_argument("--demo-file", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def read_steps(root: Path, task: str, bin_px: int) -> list:
    """Per step of the episode under root/<task>: dHash (hex) of the screenshot the agent acted on, action bucket,
    malformed flag. Screenshot <task>-<id>-<step>.png is the observation before the action of that step."""
    d = root / task
    try:
        traj = next(iter(json.load(open(d / "traj.json")).values()))["traj"]
    except (OSError, ValueError, StopIteration, KeyError):
        return []
    shots = {int(f.stem.rsplit("-", 1)[1]): f for f in (d / "screenshots").glob(f"{task}-*.png")}
    steps = []
    for s in traj:
        k = int(s["step"])
        h = None
        if k in shots:
            try:
                h = np.packbits(dhash_image(Image.open(shots[k]))).tobytes().hex()
            except OSError:
                pass
        steps.append({"h": h, "a": action_bucket(s.get("action") or {}, bin_px),
                      "bad": malformed(s.get("prediction") or "")})
    return steps


def unhex(h: str) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes.fromhex(h), dtype=np.uint8)).astype(bool)


def anchor_fitness(detail: list, gamma: float, thr: int) -> tuple:
    """detail[m] = list of episode dicts (ok, partial, steps). Returns (fitness per member, diagnostics)."""
    rows = []  # (member, episode id, G, action bucket, hash)
    eid = 0
    for m, eps in enumerate(detail):
        for ep in eps:
            if not ep["ok"]:
                continue
            T = max(1, len(ep["steps"]))
            for t, s in enumerate(ep["steps"]):
                rows.append((m, eid, gamma ** (T - 1 - t) * ep["partial"], s["a"], s["h"]))
            eid += 1
    if not rows:
        return [0.0] * len(detail), {}
    groups = anchor_groups([unhex(r[4]) if r[4] else None for r in rows], thr)
    G = np.array([r[2] for r in rows])
    ep_of = np.array([r[1] for r in rows])
    A = np.zeros(len(rows))
    shared = 0
    for g in set(groups[groups >= 0].tolist()):
        idx = np.where(groups == g)[0]
        if len(set(ep_of[idx].tolist())) < 2:
            continue
        shared += 1
        V = G[idx].mean()
        by_a = {}
        for i in idx:
            by_a.setdefault(rows[i][3], []).append(i)
        for ii in by_a.values():
            A[ii] = G[ii].mean() - V
    per_ep = {}
    for (m, e, *_), a in zip(rows, A):
        per_ep.setdefault((m, e), 0.0)
        per_ep[(m, e)] += a
    fit = []
    for m in range(len(detail)):
        v = [s for (mm, _), s in per_ep.items() if mm == m]
        fit.append(float(np.mean(v)) if v else 0.0)
    diag = {"anchor_groups": int(groups.max() + 1), "shared_groups": shared, "steps": len(rows),
            "steps_nonzero": int((np.abs(A) > 1e-9).sum())}
    return fit, diag


def dense_fitness(detail: list, beta: float, lam: float, thr: int) -> tuple:
    eps = [(m, ep) for m, d in enumerate(detail) for ep in d if ep["ok"]]
    refs = []  # (episode index in eps, hashes as bool arrays) of successful episodes
    for j, (_, ep) in enumerate(eps):
        if ep["success"] and ep["steps"]:
            refs.append((j, [unhex(s["h"]) if s["h"] else None for s in ep["steps"]]))
    vals = {m: [] for m in range(len(detail))}
    progs = []
    for j, (m, ep) in enumerate(eps):
        prog = 0.0
        for s in ep["steps"]:
            if not s["h"]:
                continue
            h = unhex(s["h"])
            for jr, hs in refs:
                if jr == j:
                    continue
                # earliest match: a screen the successful episode also passes early on (home, feed) is no progress
                k = next((k for k, r in enumerate(hs) if r is not None and np.count_nonzero(h != r) <= thr), None)
                if k is not None:
                    prog = max(prog, (k + 1) / len(hs))
        bad = float(np.mean([s["bad"] for s in ep["steps"]])) if ep["steps"] else 0.0
        ep["progress"], ep["malformed_frac"] = prog, bad
        progs.append(prog)
        vals[m].append(ep["partial"] + beta * prog - lam * bad)
    fit = [float(np.mean(v)) if v else 0.0 for m, v in vals.items()]
    return fit, {"refs": len(refs), "progress_mean": float(np.mean(progs)) if progs else None}


def main() -> None:
    args = parse()
    if args.member_temperature is None:
        args.member_temperature = args.temperature
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    servers = [EsServer(u) for u in args.servers.split(",")]
    env_urls = args.envs.split(",")
    S = len(servers)
    Gs = len(env_urls) // S
    assert Gs >= args.episodes, f"need >= {args.episodes} containers per server"
    pool = EpisodePool(env_urls[:S * Gs], out / "episodes", args.max_step)
    groups = [pool.envs[i * Gs:(i + 1) * Gs] for i in range(S)]
    demo = open(args.demo_file).read() if args.demo_file else None
    infos = [s.init(args.scope) for s in servers]
    N = 2 * args.pairs
    alpha = args.kappa * args.sigma
    hist = out / "history.jsonl"
    rng = random.Random(args.seed + 1)
    start = 1
    if args.resume and hist.exists():
        for line in open(hist):
            rec = json.loads(line)
            if rec.get("kind") != "gen":
                continue
            for s in servers:
                s.update(rec["seeds"], rec["coeffs"])
            start = rec["gen"] + 1
            if "budget" in rec:  # rollouts spent before the resume (runs logged by this version)
                pool.used = Counter(rec["budget"])
            if args.member_temperature > 0:
                rng.randrange(1 << 31)  # crn seed of that generation
            for _ in range(args.pairs):
                rng.randrange(1 << 31)
        print(f"resumed: replayed {start - 1} generations", flush=True)
    else:
        json.dump({**vars(args), "alpha": alpha, "dim": infos[0]["dim"], "rollouts_per_gen": N * args.episodes},
                  open(out / "meta.json", "w"), indent=1)
    log = open(hist, "a")
    lock = threading.Lock()

    def episodes(si: int, jobs: list, tag: str, kind: str = "train") -> list:
        """jobs: (temperature, crn_seed or None); run on server si's container group."""
        def post(e):  # read the trajectory before the pool deletes the screenshots
            e.extra["steps"] = read_steps(e.root, args.task, args.coord_bin)

        eps = pool.run([Job(args.task, temp, crn, demo) for temp, crn in jobs], servers[si].url, tag, kind, post,
                       envs=groups[si])
        return [{"ok": e.ok, "success": e.success, "partial": e.partial, "n_steps": e.result.steps,
                 "error": e.result.error[:200], "reason": e.reason[:200], "steps": e.extra["steps"]} for e in eps]

    def evaluate(gen: int) -> None:
        t0 = time.time()
        per = [args.eval_reps // S + (1 if i < args.eval_reps % S else 0) for i in range(S)]
        with ThreadPoolExecutor(S) as ex:
            res = list(ex.map(lambda i: episodes(i, [(args.temperature, None)] * per[i], f"eval_g{gen}/s{i}", "eval"),
                              range(S)))
        rs = [r for x in res for r in x if r["ok"]]
        rec = {"kind": "eval", "gen": gen, "time": time.time() - t0,
               "success": float(np.mean([r["success"] for r in rs])) if rs else None,
               "partial": float(np.mean([r["partial"] for r in rs])) if rs else None, "n": len(rs),
               "episodes": [{k: v for k, v in r.items() if k != "steps"} | {"n_bad": sum(s["bad"] for s in r["steps"])}
                            for x in res for r in x], "budget": pool.budget()}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"eval gen {gen}: success {rec['success']} partial {rec['partial']} ({rec['n']}) "
              f"{rec['time']:.0f}s", flush=True)

    if start == 1:
        evaluate(0)
    for gen in range(start, args.generations + 1):
        t0 = time.time()
        crn0 = rng.randrange(1 << 31) if args.member_temperature > 0 else None
        seeds = [rng.randrange(1 << 31) for _ in range(args.pairs)]
        jobs = [(args.member_temperature, None if crn0 is None else crn0 + k) for k in range(args.episodes)]
        members = [(i, sd, sign) for i, sd in enumerate(seeds) for sign in (1.0, -1.0)]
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
                    res = episodes(si, jobs, f"g{gen}/m{m}")
                    if not any(r["ok"] for r in res):  # every episode hit an infrastructure error: retry once
                        res = episodes(si, jobs, f"g{gen}/m{m}_retry")
                finally:
                    servers[si].restore()
                detail[m] = res

        with ThreadPoolExecutor(S) as ex:
            list(ex.map(worker, range(S)))
        outcome = [float(np.mean([r["partial"] for r in d if r["ok"]])) if any(r["ok"] for r in d) else 0.0
                   for d in detail]
        diag = {}
        if args.fitness == "anchor":
            fitness, diag = anchor_fitness(detail, args.gamma, args.hash_thr)
        elif args.fitness == "dense":
            fitness, diag = dense_fitness(detail, args.beta, args.lam, args.hash_thr)
        else:
            fitness = outcome
        f = np.array(fitness)
        if f.std() > 1e-12:
            z = (f - f.mean()) / (f.std() + 1e-8)
            coeffs = [float(alpha / N * (z[2 * i] - z[2 * i + 1])) for i in range(args.pairs)]
        else:  # no fitness variance: zero update
            coeffs = [0.0] * args.pairs
        for s in servers:
            s.update(seeds, coeffs)
        succ = [r["success"] for d in detail for r in d if r["ok"]]
        bad = [s["bad"] for d in detail for r in d if r["ok"] for s in r["steps"]]
        rec = {"kind": "gen", "gen": gen, "seeds": seeds, "coeffs": coeffs, "crn0": crn0, "fitness": fitness,
               "outcome": outcome, "fitness_mean": float(f.mean()), "fitness_std": float(f.std()),
               "corr_fitness_outcome": float(np.corrcoef(f, outcome)[0, 1]) if f.std() > 0 and np.std(outcome) > 0
               else None, "member_success": float(np.mean(succ)) if succ else None,
               "malformed_rate": float(np.mean(bad)) if bad else None, **diag, "members": detail,
               "budget": pool.budget(), "time": time.time() - t0}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"gen {gen}: fitness {f.mean():.3f} std {f.std():.3f} member success {rec['member_success']} "
              f"malformed {rec['malformed_rate']} {diag} {rec['time']:.0f}s", flush=True)
        if gen % args.eval_every == 0 or gen == args.generations:
            evaluate(gen)
    json.dump(servers[0].stats(), open(out / "final_stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()
