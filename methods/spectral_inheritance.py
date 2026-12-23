"""EXP-P0-1 driver: replay FuRA-S GUI specialists, compute SVD spectral inheritance metrics, and evaluate
base / full (U' S' V'^T) / frames_only (U' S V'^T) / spectrum_only (U S' V^T) on 64 greedy episodes per task.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "workers")]
from mwt.es_client import EsServer, load_gens  # noqa: E402
from mwt.pool import EpisodePool, Job  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--history", required=True)
    p.add_argument("--tasks", required=True, help="comma-separated MobileWorld tasks")
    p.add_argument("--reps", type=int, default=64)
    p.add_argument("--modes", default="full,frames_only,spectrum_only")
    p.add_argument("--servers", required=True)
    p.add_argument("--envs", required=True)
    p.add_argument("--max-step", type=int, default=30)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = args.tasks.split(",")
    modes = args.modes.split(",")
    servers = [EsServer(u) for u in args.servers.split(",")]
    env_urls = args.envs.split(",")
    S = len(servers)
    G = len(env_urls) // S
    pool = EpisodePool(env_urls[: S * G], out / "episodes", args.max_step)
    groups = [pool.envs[i * G : (i + 1) * G] for i in range(S)]

    gens = load_gens(args.history)
    print(f"[{args.name}] Loaded {len(gens)} ES generations from {args.history}", flush=True)

    # Init fura_s_paper and replay on all servers
    for s in servers:
        info = s.init("fura_s_paper")
        print(f"  server {s.url} init dim={info['dim']}", flush=True)
        for r in gens:
            s.update(r["seeds"], r["coeffs"])

    # Decompose on all servers (save detailed metrics from server 0)
    t0 = time.time()
    spec_infos = [s.call("spectral_prepare") for s in servers]
    print(f"[{args.name}] spectral_prepare done in {time.time() - t0:.1f}s: {json.dumps(spec_infos[0]['summary'])}", flush=True)
    json.dump(spec_infos[0], open(out / "spectral_metrics.json", "w"), indent=1)

    results_path = out / "results.json"
    results = json.load(open(results_path)) if results_path.exists() else {"name": args.name, "history": args.history, "summary": spec_infos[0]["summary"], "modes": {}}

    for mode in modes:
        if mode in results["modes"]:
            print(f"[{args.name}] mode={mode} already evaluated, skipping", flush=True)
            continue
        for s in servers:
            s.call("spectral_set_mode", mode)
        t_m = time.time()
        jobs = [Job(t, 0.0, None, None) for t in tasks for _ in range(args.reps)]
        chunks = [jobs[i::S] for i in range(S)]
        with ThreadPoolExecutor(S) as ex:
            res = list(ex.map(lambda i: pool.run(chunks[i], servers[i].url, f"{mode}/s{i}", "eval", envs=groups[i]), range(S)))
        flat = [e.record() for rs in res for e in rs if e.ok]
        per_task = {}
        for t in tasks:
            ts = [r for r in flat if r["task"] == t]
            per_task[t] = {
                "n": len(ts),
                "success": float(np.mean([r["success"] for r in ts])) if ts else 0.0,
                "partial": float(np.mean([r["partial"] for r in ts])) if ts else 0.0,
                "steps_mean": float(np.mean([r["steps"] for r in ts])) if ts else 0.0,
            }
        mean_succ = float(np.mean([v["success"] for v in per_task.values()]))
        results["modes"][mode] = {
            "mean_success": mean_succ,
            "per_task": per_task,
            "seconds": round(time.time() - t_m, 1),
            "errors": sum(1 for rs in res for e in rs if not e.ok),
        }
        json.dump(results, open(results_path, "w"), indent=2)
        print(f"[{args.name}] mode={mode} mean={100*mean_succ:.2f}% per_task={ {k: round(100*v['success'], 2) for k, v in per_task.items()} } ({time.time()-t_m:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
