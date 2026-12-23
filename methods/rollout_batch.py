"""Run a batch of MobileWorld episodes against fixed model servers (no weight changes); used by the BP trainer.

Runs in the MobileWorld venv. --jobs is a JSON list of {"task", "temperature", "tag"}; episodes are spread over the
containers (one episode per container at a time) and round-robin over the servers. Writes <out>/results.jsonl
(task, tag, score, partial credit, steps, error) and, with --record, <out>/calls/ep<k>.json with every LLM call of
episode k as (messages, response). Screenshots in the messages are written once per episode as PNG files under
<out>/calls/ep<k>/ and referenced as {"type": "image_ref", "file": ...}, so a step's prompt can be rebuilt exactly.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import threading
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / 'workers')]
from mwt.pool import EpisodePool, Job  # noqa: E402


def dump_calls(calls: list, d: Path) -> list:
    d.mkdir(parents=True, exist_ok=True)
    seen: dict = {}
    out = []
    for messages, resp in calls:
        msgs = []
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                parts = []
                for p in c:
                    if p.get("type") == "image_url":
                        url = p["image_url"]["url"]
                        key = hashlib.md5(url.encode()).hexdigest()
                        if key not in seen:
                            seen[key] = f"img{len(seen)}.png"
                            (d / seen[key]).write_bytes(base64.b64decode(url.split(",", 1)[1]))
                        parts.append({"type": "image_ref", "file": seen[key]})
                    else:
                        parts.append(p)
                msgs.append({**m, "content": parts})
            else:
                msgs.append(m)
        out.append({"messages": msgs, "response": resp})
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", required=True)
    p.add_argument("--servers", required=True)
    p.add_argument("--envs", required=True)
    p.add_argument("--max-step", type=int, default=30)
    p.add_argument("--demo-file", default=None)
    p.add_argument("--record", action="store_true")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = json.load(open(args.jobs))
    servers = args.servers.split(",")
    demo = open(args.demo_file).read() if args.demo_file else None
    pool = EpisodePool(args.envs.split(","), out / "episodes", args.max_step, keep_logs=False)
    lock = threading.Lock()
    log = open(out / "results.jsonl", "a")

    def post(e):
        k, r = e.meta["ep"], e.result
        if args.record and r.ok:
            calls = dump_calls(r.calls, out / "calls" / f"ep{k}")
            json.dump(calls, open(out / "calls" / f"ep{k}.json", "w"))
        job = {key: e.meta[key] for key in ("task", "temperature", "tag")}
        rec = {"ep": k, **job, "ok": r.ok, "score": r.score, "success": e.success, "partial": e.partial,
               "steps": r.steps, "error": r.error[:300], "reason": e.reason[:200], "seconds": r.seconds}
        with lock:
            log.write(json.dumps(rec) + "\n")
            log.flush()

    # traj.json / screenshots are deleted (keep_logs=False): the calls files have what training needs
    pool.run([Job(j["task"], j["temperature"], demo=demo, record=args.record, meta={"ep": k, **j})
              for k, j in enumerate(jobs)], servers, "batch", "train", post)


if __name__ == "__main__":
    main()
