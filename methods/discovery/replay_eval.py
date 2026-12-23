"""Greedy learning curve of an existing ES run, measured exactly like Discovery-ES (methods/discovery/discovery_es.py).

The ES runs (methods/es_step.py) logged the update (seeds, coeffs) of every
generation, but evaluated the center only every 5 gens and at T = 0.7. Updates are linear in the trained coordinates,
so the center after gen g is rebuilt exactly by replaying gens 1..g through EsServer.update. Each requested gen is then
evaluated with --eval-reps greedy episodes split over the servers, as in discovery_es.evaluate.
Noise is per S-vector segment (a few thousand entries), small enough that torch's CUDA RNG gives the same values on
the RTX 6000 Ada (where the runs were trained) and the A100 (checked 2026-11-17: identical up to 2^17 entries).
--dpath HIST:ITER instead evaluates a Discovery-ES state: the "path" of the eval record of iteration ITER in a
discovery_es.py history.jsonl (a list of (seeds, coeffs) updates from theta_0) is applied once and evaluated as gen ITER.
Outputs in --out: meta.json, history.jsonl (one eval record per gen, rollouts = gen * rollouts_per_gen), episodes/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "workers")]
from mwt.es_client import EsServer  # noqa: E402
from mwt.pool import EpisodePool, Job  # noqa: E402


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--hist", default=None, help="history.jsonl of the ES run")
    p.add_argument("--dpath", default=None, help="HIST:ITER, evaluate the state of a Discovery-ES eval record")
    p.add_argument("--task", required=True)
    p.add_argument("--gens", default="", help="comma-separated generations to evaluate (0 = base model)")
    p.add_argument("--scope", default="fura_s_paper")
    p.add_argument("--rollouts-per-gen", type=int, default=64)
    p.add_argument("--eval-reps", type=int, default=16)
    p.add_argument("--servers", required=True)
    p.add_argument("--envs", required=True)
    p.add_argument("--max-step", type=int, default=30)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    args = parse()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    upd, dpath = {}, None
    if args.dpath:
        hist, it = args.dpath.rsplit(":", 1)
        dpath = next(d["path"] for d in map(json.loads, open(hist)) if d["kind"] == "eval" and d["gen"] == int(it))
        gens = [int(it)]
    else:
        gens = sorted({int(g) for g in args.gens.split(",")})
        for line in open(args.hist):
            d = json.loads(line)
            if d["kind"] == "gen":
                upd[d["gen"]] = (d["seeds"], d["coeffs"])
        assert all(g in upd for g in range(1, max(gens) + 1)), "missing gen records"
    servers = [EsServer(u) for u in args.servers.split(",")]
    env_urls = args.envs.split(",")
    S = len(servers)
    G = len(env_urls) // S
    pool = EpisodePool(env_urls[:S * G], out / "episodes", args.max_step)
    groups = [pool.envs[i * G:(i + 1) * G] for i in range(S)]
    infos = [s.init(args.scope) for s in servers]
    json.dump({**vars(args), "dim": infos[0]["dim"], "method": "replay_eval"}, open(out / "meta.json", "w"), indent=1)
    done = set()
    if (out / "history.jsonl").exists():  # resume: skip gens already evaluated
        done = {json.loads(x)["gen"] for x in open(out / "history.jsonl") if x.strip()}
    log = open(out / "history.jsonl", "a")
    cur = 0  # gens applied on every server
    for g in gens:
        if dpath is not None:
            for s in servers:
                for seeds, cs in dpath:
                    s.update(seeds, cs)
        for k in range(cur + 1, g + 1) if dpath is None else []:
            for s in servers:
                s.update(*upd[k])
        cur = g
        if g in done:
            continue
        t0 = time.time()
        n = [args.eval_reps // S + (i < args.eval_reps % S) for i in range(S)]
        with ThreadPoolExecutor(S) as ex:
            res = list(ex.map(lambda i: pool.run([Job(args.task, 0.0, None, None) for _ in range(n[i])],
                                                 servers[i].url, f"eval_g{g}/s{i}", "eval", envs=groups[i]), range(S)))
        flat = [{k: v for k, v in e.record().items() if k in ("task", "ok", "success", "partial", "steps", "error")}
                for es in res for e in es]
        ok = [r for r in flat if r["ok"]]
        succ = float(np.mean([r["success"] for r in ok])) if ok else 0.0
        rec = {"kind": "eval", "gen": g, "rollouts": g * args.rollouts_per_gen, "time": time.time() - t0,
               "success": {args.task: succ}, "n": {args.task: len(ok)}, "episodes": flat, "budget": pool.budget()}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"eval gen {g} rollouts {rec['rollouts']}: success {succ:.3f} ({len(ok)} ep) {rec['time']:.0f}s",
              flush=True)


if __name__ == "__main__":
    main()
