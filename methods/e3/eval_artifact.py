"""Evaluate one E3 arm's final artifact on other tasks, UI variants and perturbation (S4 generalisation, S3 robustness
without adaptation).

Artifact (exactly one): --weights HIST:ITER (the path of an eval record of a d6 / discovery history.jsonl), --demo
FILE (P1b demo text, used as is for every task: a single-task demo is all P1b has), --skill FILE (skill.json; hybrid
executor with the skill text rewritten per goal, plus pure replay if --replay-reps > 0), or --base (unchanged model).
Cells: every task in --tasks x every UI variant in --ui (none, font, density, dark), --reps greedy episodes each, under
--perturb with perturbation seeds 10000 + rep (the same seeds as the training-time evaluations). Not counted as
rollouts. Writes results.json (per cell: success, steps of successes, recovery, LLM seconds per call, prompt tokens per
episode) and episodes/.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "workers")]
from mwt.es_client import EsServer  # noqa: E402
from mwt.pool import Job  # noqa: E402

from methods.e3.harness import E3Pool, summary  # noqa: E402
from methods.e3.skill import Skill  # noqa: E402

EVAL_PSEED = 10000


def main() -> None:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--weights")
    g.add_argument("--es-history", help="plain ES history.jsonl (replays all gen records)")
    g.add_argument("--demo")
    g.add_argument("--skill")
    g.add_argument("--base", action="store_true")
    p.add_argument("--tasks", required=True)
    p.add_argument("--ui", default="none")
    p.add_argument("--reps", type=int, default=8)
    p.add_argument("--replay-reps", type=int, default=0)
    p.add_argument("--perturb", type=float, default=0.0)
    p.add_argument("--scope", default="fura_s_paper")
    p.add_argument("--servers", required=True)
    p.add_argument("--envs", required=True)
    p.add_argument("--max-step", type=int, default=30)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    urls = a.servers.split(",")
    S = len(urls)
    envs = a.envs.split(",")
    G = len(envs) // S
    pool = E3Pool(envs[:S * G], out / "episodes", a.max_step)
    groups = [pool.envs[i * G:(i + 1) * G] for i in range(S)]
    if a.weights:
        hist, k = a.weights.rsplit(":", 1)
        path = next(d for d in map(json.loads, open(hist)) if d["kind"] == "eval" and d["gen"] == int(k))["path"]
        for u in urls:
            s = EsServer(u)
            s.init(a.scope)
            for seeds, cs in path:
                s.update(seeds, cs)
    elif a.es_history:
        gens = [d for d in map(json.loads, open(a.es_history)) if d.get("kind") == "gen"]
        for u in urls:
            s = EsServer(u)
            s.init(a.scope)
            for r in gens:
                s.update(r["seeds"], r["coeffs"])
    demo = Path(a.demo).read_text() if a.demo else None
    skill = Skill.load(a.skill) if a.skill else None
    goals = {t: pool.envs[0].get_task_goal(task_type=t) for t in a.tasks.split(",")}
    cells = [(t, u) for t in a.tasks.split(",") for u in a.ui.split(",")]
    results = json.load(open(out / "results.json")) if (out / "results.json").exists() else {}

    def jobs_for(t, u, fallback=True, n=a.reps):
        m = {"perturb": a.perturb, "ui": None if u == "none" else u}
        if skill is not None:
            m.update(skill=skill, skill_fallback=fallback)
        text = demo if demo else (skill.text(goals[t]) if skill is not None and fallback else None)
        return [Job(t, 0.0, demo=text, meta={**m, "pseed": EVAL_PSEED + k}) for k in range(n)]

    for t, u in cells:
        key = f"{t}|{u}"
        if key in results:
            continue
        jobs = jobs_for(t, u)
        if skill is not None and a.replay_reps:
            jobs += jobs_for(t, u, False, a.replay_reps)
        parts = [jobs[i::S] for i in range(S)]
        with ThreadPoolExecutor(S) as ex:
            eps = [e for es in ex.map(lambda i: pool.run(parts[i], urls[i], f"{t}_{u}/s{i}", "eval", envs=groups[i]),
                                      range(S)) for e in es]
        hyb = [e for e in eps if e.job.meta.get("skill_fallback", True)]
        rep = [e for e in eps if not e.job.meta.get("skill_fallback", True)]
        results[key] = {"model": summary(hyb), **({"replay": summary(rep)} if rep else {})}
        json.dump(results, open(out / "results.json", "w"), indent=1)
        r = results[key]
        print(f"{key}: success {r['model']['success']:.3f} steps {r['model']['steps_success']} "
              f"llm {r['model']['llm_s_per_call']} tokens {r['model']['prompt_tokens_per_ep']}" +
              (f" | replay {r['replay']['success']:.3f}" if rep else ""), flush=True)


if __name__ == "__main__":
    main()
