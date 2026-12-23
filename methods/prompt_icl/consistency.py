"""M-C: "Closing the Consistency Gap: Self-Evolving Agents That Learn to Stay on Course" (IBM, arXiv 2609.08832),
adapted to a MobileWorld GUI agent with NO external LLM: MAI-UI-2B is its own analyzer and guideline writer.
Weights fixed; only the agent's memory (in-context guidelines) changes.

Paper method (Sec. 3): a black-box Consistency Analyzer re-invokes the LLM on the agent's recorded prompts (N samples per
step, T <= 0.5), scores each step by the mean pairwise similarity of the sampled actions C(s) in [0, 1], and flags steps
with C < 0.85; a Guideline Generator turns the trajectory with its flagged steps into tagged guidelines ([strategy] /
[recovery] / [optimization]) stored in memory and injected into later runs of similar tasks.

Here, per round:
  1. every task runs ONE greedy episode with its current guidelines in the prompt (training rollouts, recorded);
  2. analyzer: every step prompt is re-sampled --samples times at --resample-temp (one request with n); actions are
     compared pairwise (different action type -> 0; click / long press: 1 if within --coord-tol of each other on
     MAI-UI's 0-1000 grid; type / answer: token Jaccard; swipe: same direction; other: same arguments);
     C(s) = mean pairwise similarity; flagged if C < --theta;
  3. if any step is flagged, MAI-UI-2B (text only, same server) writes at most 4 guidelines for that task from the
     goal, the outcome and checker message, the step list, and the flagged steps with their sampled alternatives;
  4. guidelines are added to the task's memory (near-duplicates dropped, at most --max-guidelines, newest kept) and
     injected into the agent's in-context slot (task identity = the paper's most-similar-task retrieval).
Greedy evaluation of every task (--eval-reps each) every --eval-every rounds and whenever --stop-after evaluations in
a row would end the run; stop after --stop-after consecutive evaluations with every task at 1.0, or at --budget.
Analyzer and writer LLM calls touch no environment and are logged separately (calls, tokens).
Outputs in --out: meta.json, history.jsonl (round / eval records), memory.json, memory/ (per round), episodes/.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "workers")]
from mwt.paths import SERVED_NAME  # noqa: E402
from mwt.pool import EpisodePool, Job  # noqa: E402

from methods.prompt_icl.traj_demo import goal_of, step_line  # noqa: E402

HEADER = "Guidelines for this task, learned from earlier attempts on this phone (follow them):\n"

WRITER = """You are reviewing one attempt of a phone-use agent (Android GUI) at this task:
{goal}
Outcome: {outcome}. Checker message: {reason}

The agent's steps (reasoning and action):
{steps}

The following steps are UNSTABLE: when the agent was asked again on the same screen, it chose different actions.
{flagged}

Write at most 4 short guidelines, one sentence each, that tell the agent exactly what to do at these unstable points so
that it acts the same correct way every time. Start each line with one tag:
[strategy] a correct pattern to keep doing;
[recovery] how to avoid or recover from a mistake;
[optimization] a step to skip or simplify.
Output only the guideline lines."""


def action_of(resp: str):
    m = re.search(r"<tool_call>(.*?)</tool_call>", resp or "", re.S)
    if not m:
        return None
    try:
        a = json.loads(m.group(1).strip())
        return a.get("arguments", a) if isinstance(a, dict) else None
    except ValueError:
        return None


def _tok(s) -> set:
    return set(re.findall(r"\w+", str(s).lower()))


def similarity(a, b, tol: float) -> float:
    if a is None or b is None:
        return 1.0 if a is b else 0.0
    ta, tb = a.get("action"), b.get("action")
    if ta != tb:
        return 0.0
    if "coordinate" in a or "coordinate" in b:
        ca, cb = a.get("coordinate"), b.get("coordinate")
        try:
            return float(abs(ca[0] - cb[0]) <= tol and abs(ca[1] - cb[1]) <= tol)
        except (TypeError, IndexError):
            return 0.0
    if "text" in a or "text" in b:
        x, y = _tok(a.get("text", "")), _tok(b.get("text", ""))
        return len(x & y) / len(x | y) if x | y else 1.0
    if "direction" in a or "direction" in b:
        return float(a.get("direction") == b.get("direction"))
    return float(a == b)


def short(a) -> str:
    return json.dumps(a, ensure_ascii=False) if a is not None else "(unparsable output)"


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, help="comma-separated tasks")
    p.add_argument("--samples", type=int, default=8, help="re-samples per step (paper: 30)")
    p.add_argument("--resample-temp", type=float, default=0.5)
    p.add_argument("--theta", type=float, default=0.85)
    p.add_argument("--coord-tol", type=float, default=50.0, help="click agreement radius on the 0-1000 grid")
    p.add_argument("--max-guidelines", type=int, default=8)
    p.add_argument("--budget", type=int, default=480)
    p.add_argument("--eval-every", type=int, default=3)
    p.add_argument("--eval-reps", type=int, default=8)
    p.add_argument("--stop-after", type=int, default=2)
    p.add_argument("--no-rollback", action="store_true",
                   help="disable reverting task memory when new guidelines drop greedy eval below best")
    p.add_argument("--servers", required=True)
    p.add_argument("--envs", required=True)
    p.add_argument("--max-step", type=int, default=30)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    args = parse()
    tasks = args.task.split(",")
    out = Path(args.out)
    (out / "memory").mkdir(parents=True, exist_ok=True)
    urls = args.servers.split(",")
    url = urls[0]
    pool = EpisodePool(args.envs.split(","), out / "episodes", args.max_step)
    json.dump({**vars(args), "method": "consistency_gap"}, open(out / "meta.json", "w"), indent=1)
    log = open(out / "history.jsonl", "a")
    memory = {t: [] for t in tasks}
    best_memory = {t: [] for t in tasks}
    best_score = {t: -1.0 for t in tasks}
    used, rnd, streak = 0, 0, 0
    llm = {"resample_calls": 0, "writer_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def chat(messages, n=1, temperature=0.0, max_tokens=1024):
        r = requests.post(f"{url}/v1/chat/completions", timeout=600, json={
            "model": SERVED_NAME, "messages": messages, "n": n, "temperature": temperature, "max_tokens": max_tokens})
        r.raise_for_status()
        d = r.json()
        u = d.get("usage", {})
        llm["prompt_tokens"] += u.get("prompt_tokens", 0)
        llm["completion_tokens"] += u.get("completion_tokens", 0)
        return [c["message"]["content"] or "" for c in d["choices"]]

    def text(t):
        return HEADER + "\n".join(memory[t]) if memory[t] else None

    def keep(e) -> dict:
        return {k: v for k, v in e.record().items() if k in ("task", "ok", "success", "partial", "steps", "error")}

    def evaluate() -> float:
        t0 = time.time()
        eps = pool.run([Job(t, 0.0, demo=text(t)) for t in tasks for _ in range(args.eval_reps)], urls,
                       f"eval_r{rnd}", "eval")
        ok = [keep(e) for e in eps if e.ok]
        succ = {t: float(np.mean([r["success"] for r in ok if r["task"] == t] or [0.0])) for t in tasks}
        rolled_back = []
        for t in tasks:
            if not args.no_rollback and succ[t] < best_score[t]:
                memory[t] = list(best_memory[t])
                rolled_back.append(t)
            elif succ[t] >= best_score[t]:
                best_score[t] = succ[t]
                best_memory[t] = list(memory[t])
        if rolled_back:
            json.dump(memory, open(out / "memory.json", "w"), indent=1)
            print(f"rollback memory on {rolled_back}: restored best_score {[best_score[t] for t in rolled_back]}",
                  flush=True)
        log.write(json.dumps({"kind": "eval", "gen": rnd, "rollouts": used, "success": succ,
                              "rolled_back": rolled_back,
                              "n": {t: sum(r["task"] == t for r in ok) for t in tasks},
                              "memory_size": {t: len(memory[t]) for t in tasks}, "llm": dict(llm), "episodes": ok,
                              "time": time.time() - t0, "budget": pool.budget()}) + "\n")
        log.flush()
        print(f"eval round {rnd} rollouts {used}: " + " ".join(f"{t} {succ[t]:.3f}" for t in tasks) +
              f" {time.time() - t0:.0f}s", flush=True)
        return min(succ.values())

    def analyze(e) -> dict:
        steps = [(m, r) for m, r in e.result.calls if isinstance(r, str) and r]

        def one(mr):
            outs = chat(mr[0], n=args.samples, temperature=args.resample_temp)
            acts = [action_of(o) for o in outs]
            pairs = list(itertools.combinations(range(len(acts)), 2))
            c = float(np.mean([similarity(acts[i], acts[j], args.coord_tol) for i, j in pairs])) if pairs else 1.0
            return c, acts

        with ThreadPoolExecutor(4) as ex:
            res = list(ex.map(one, steps))
        llm["resample_calls"] += len(steps)
        cs = [c for c, _ in res]
        flagged = [k for k, c in enumerate(cs) if c < args.theta]
        # Consistent-failure fallback: if the episode failed with C >= theta everywhere, flag the final steps so
        # recovery guidelines can still be produced instead of ignoring the task forever.
        if not flagged and e.success <= 0.5 and steps:
            flagged = list(range(max(0, len(steps) - 4), len(steps)))
        return {"steps": steps, "C": cs, "acts": [a for _, a in res], "flagged": flagged,
                "C_mean": float(np.mean(cs)) if cs else 1.0}

    def write_guidelines(e, an) -> tuple:
        steps = [r for _, r in an["steps"]]
        fl = []
        for k in an["flagged"]:
            alts = {}
            for a in an["acts"][k]:
                alts[short(a)] = alts.get(short(a), 0) + 1
            alt = "; ".join(f"{a} x{n}" for a, n in sorted(alts.items(), key=lambda x: -x[1])[:4])
            fl.append(f"Step {k + 1} (consistency {an['C'][k]:.2f}): took {short(action_of(steps[k]))}; "
                      f"sampled alternatives: {alt}")
        prompt = WRITER.format(goal=goal_of(e), outcome="SUCCESS" if e.success > 0.5 else "FAILURE",
                               reason=(e.reason or "")[:300],
                               steps="\n".join(step_line(k + 1, r) for k, r in enumerate(steps)),
                               flagged="\n".join(fl))
        raw = chat([{"role": "system", "content": "You are a careful assistant that writes short guidelines."},
                    {"role": "user", "content": prompt}], temperature=0.0, max_tokens=600)[0]
        llm["writer_calls"] += 1
        lines = [ln.strip(" -*\t") for ln in raw.splitlines()]
        gl = [ln for ln in lines if re.match(r"\[(strategy|recovery|optimization)\]", ln, re.I)][:4]
        return gl, raw

    def add(t, gl) -> int:
        n0 = len(memory[t])
        for g in gl:
            if all(len(_tok(g) & _tok(h)) / max(1, len(_tok(g) | _tok(h))) < 0.7 for h in memory[t]):
                memory[t].append(g)
        memory[t] = memory[t][-args.max_guidelines:]
        return len(memory[t]) - n0

    if not args.no_rollback:
        evaluate()

    while used < args.budget:
        rnd += 1
        t0 = time.time()
        eps = pool.run([Job(t, 0.0, demo=text(t), record=True) for t in tasks], urls, f"r{rnd}", "train")
        used += len(tasks)
        recs = []
        for e in eps:
            if not (e.ok and e.result.calls):
                recs.append({"task": e.job.task, "ok": False})
                continue
            an = analyze(e)
            gl, raw = write_guidelines(e, an) if an["flagged"] else ([], "")
            added = add(e.job.task, gl)
            recs.append({"task": e.job.task, "ok": True, "success": e.success, "steps": len(an["steps"]),
                         "C": an["C"], "C_mean": an["C_mean"], "flagged": an["flagged"], "guidelines": gl,
                         "added": added, "writer_raw": raw})
        json.dump(memory, open(out / "memory.json", "w"), indent=1)
        json.dump(memory, open(out / "memory" / f"round{rnd}.json", "w"), indent=1)
        log.write(json.dumps({"kind": "round", "gen": rnd, "rollouts": used, "analysis": recs,
                              "episodes": [keep(e) for e in eps], "memory_size": {t: len(memory[t]) for t in tasks},
                              "llm": dict(llm), "time": time.time() - t0, "budget": pool.budget()}) + "\n")
        log.flush()
        print(f"round {rnd}: " + " ".join(
            f"{r['task']} {'ok' if r.get('success') else 'fail'} C {r.get('C_mean', 0):.2f} "
            f"flag {len(r.get('flagged', []))} +{r.get('added', 0)}" for r in recs) +
              f"; rollouts {used}; {time.time() - t0:.0f}s", flush=True)
        if rnd % args.eval_every == 0 or streak > 0 or used >= args.budget:
            streak = streak + 1 if evaluate() >= 1.0 else 0
            if streak >= args.stop_after:
                print(f"stop: {streak} consecutive evaluations at 1.0", flush=True)
                break


if __name__ == "__main__":
    main()
