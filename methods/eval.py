"""Repeated-episode evaluation of one or more (task, demo) jobs on one or more ES servers; used for task screening and
for large evaluations of ES centers.

Each --job is "<name>=<task>[:<demo file>]:<reps>" (demo "-" = none). Jobs are spread over all --servers and --envs.
With --history the servers are pes_init-ed and every "gen" record (zopg.py / es_family.py / es_step.py format) up to
--gen is replayed, so a center is rebuilt from its logged (seeds, coeffs); without it the base model is evaluated.
Outputs <out>/episodes.jsonl (one line per episode, including the checker's reason) and <out>/summary.json.
Re-running with the same --out skips episodes already recorded, so an interrupted evaluation resumes.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / 'workers')]
from mwt.es_client import EsServer, load_gens, replay, unreplay  # noqa: E402
from mwt.pool import EpisodePool, Job  # noqa: E402


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--job", action="append", required=True, help="name=task[:demo_file]:reps")
    p.add_argument("--servers", required=True)
    p.add_argument("--envs", required=True)
    p.add_argument("--history", default=None)
    p.add_argument("--gen", type=int, default=None)
    p.add_argument("--scope", default="fura_s_paper", help="ES scope of the --history run (full for full-parameter ES)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-step", type=int, default=30)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    args = parse()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    servers = [EsServer(u) for u in args.servers.split(",")]
    gens = []
    if args.history:
        gens = load_gens(args.history, args.gen)
        for s in servers:
            s.init(args.scope)
        replay(servers, gens)
        stats = [s.stats() for s in servers]
        json.dump({"history": args.history, "replayed_gens": len(gens), "stats": stats},
                  open(out / "replay_stats.json", "w"), indent=1)
        print(f"replayed {len(gens)} gens on {len(servers)} servers: {stats[0]}", flush=True)

    jobs = []
    for spec in args.job:
        name, rest = spec.split("=", 1)
        parts = rest.split(":")
        task, reps = parts[0], int(parts[-1])
        demo_file = parts[1] if len(parts) == 3 and parts[1] != "-" else None
        jobs += [(name, task, demo_file, k) for k in range(reps)]
    log_path = out / "episodes.jsonl"
    done = set()
    if log_path.exists():
        done = {(r["job"], r["rep"]) for r in map(json.loads, open(log_path))}
    todo = [j for j in jobs if (j[0], j[3]) not in done]
    print(f"{len(todo)} episodes to run ({len(jobs) - len(todo)} already done)", flush=True)
    demos = {f: open(f).read() for f in {j[2] for j in jobs if j[2]}}
    pool = EpisodePool(args.envs.split(","), out / "episodes", args.max_step)
    lock = threading.Lock()
    log = open(log_path, "a")

    def post(e):
        name, rep = e.meta["job"], e.meta["rep"]
        rec = {"job": name, "rep": rep, **{k: v for k, v in e.record().items() if k not in ("reason", "error")},
               "demo": e.meta["demo"], "reason": e.reason[:400], "error": e.result.error[:200],
               "env": e.result.env_url, "server": e.result.llm_url}
        with lock:
            log.write(json.dumps(rec) + "\n")
            log.flush()

    t0 = time.time()
    # MobileWorld logs (no screenshots) go to <out>/episodes/run/ep<k>, k = index among this invocation's episodes
    pool.run([Job(task, args.temperature, demo=demos.get(df), meta={"job": name, "rep": rep, "demo": df})
              for name, task, df, rep in todo], [s.url for s in servers], "run", "eval", post)
    recs = [r for r in map(json.loads, open(log_path))]
    summary = {}
    for name in dict.fromkeys(j[0] for j in jobs):
        rs = [r for r in recs if r["job"] == name and r["ok"]]
        s = [r["success"] for r in rs]
        summary[name] = {"task": rs[0]["task"] if rs else None, "demo": rs[0]["demo"] if rs else None, "n": len(rs),
                         "errors": sum(1 for r in recs if r["job"] == name and not r["ok"]),
                         "success": float(np.mean(s)) if s else None,
                         "se": float(np.sqrt(np.mean(s) * (1 - np.mean(s)) / len(s))) if s else None,
                         "partial": float(np.mean([r["partial"] for r in rs])) if rs else None,
                         "steps": float(np.mean([r["steps"] for r in rs])) if rs else None}
        print(f"{name}: {summary[name]}", flush=True)
    json.dump({"history": args.history, "gen": gens[-1]["gen"] if gens else 0, "time": time.time() - t0,
               "jobs": summary}, open(out / "summary.json", "w"), indent=1)
    # Updates are linear in the singular values, so negated coeffs in reverse order restore the base weights; a later
    # pes_init on the same servers then starts from the base model again.
    unreplay(servers, gens)


if __name__ == "__main__":
    main()
