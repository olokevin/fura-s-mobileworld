"""Prompt-only test-time improvement baselines with an external LLM (weights fixed), on one MobileWorld task.

Shared loop (same as traj_demo.py): rounds of --round episodes at --temperature with the current memory text in the
agent's in-context slot (a user message right after the system prompt). The memory is updated from the round's
episodes; whenever it changes, the agent with the memory gets a greedy evaluation (--eval-reps episodes, not counted).
Stops after --stop-after consecutive evaluations at 1.0 or at --budget training rollouts.

--method awm  (Agent Workflow Memory, Wang et al., ICML 2025, online setting): every successful episode goes into the
    success set; after a round with a new success the inducer LLM rewrites the successes (latest --keep) into one
    reusable workflow, with instance values as {variables} (AWM's induction instruction), which replaces the memory.
--method tfgrpo  (Training-Free GRPO, Cai et al. 2025): a round is one group of G = --round rollouts. If the group has
    both successes and failures, the LLM compares them (semantic group advantage) and edits a numbered experience
    library (ADD / MODIFY / DELETE, at most --max-exp items) that is the memory. Groups with no reward variance give no
    update, as in GRPO. Deviation: the paper's per-rollout summarization call and its advantage call are merged into one
    call (groups are small and trajectories short).
Reflector: an OpenAI-compatible server (--reflect-url, --reflect-model), thinking off; its tokens are logged.
Outputs in --out: meta.json, history.jsonl (round / update / eval records), memory/ (every memory text), episodes/.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import requests

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "workers")]
from mwt.pool import EpisodePool, Job  # noqa: E402

from methods.prompt_icl.traj_demo import goal_of, step_line  # noqa: E402

AWM_INDUCE = """Given a list of successful runs of a mobile-phone (Android GUI) task, extract the common workflow.
Each run contains the natural-language instruction and the series of steps (reasoning and action) that solved it.
Write ONE workflow: a numbered list of steps that solves this task, each step saying what to look for on the screen and
which action to take. Represent non-fixed elements (input text, names, phone numbers, button labels that may change)
with descriptive variable names in curly braces, e.g. {contact_phone}, and say where their values come from (e.g.
"from the task instruction"). Do not copy screen coordinates. Keep it under 250 words.

Runs:
{runs}

Answer with the workflow only, starting with "Workflow:"."""

AWM_HEADER = "Below is a workflow for this task, learned from earlier successful runs. Follow it, checking each step " \
             "against the current screenshot.\n"

TFGRPO_UPDATE = """You are improving the experience library of a small GUI agent that operates an Android phone.
The agent's task: {goal}

The agent was run {n} times on this task with the experience library below in its prompt. Some runs succeeded and some
failed. Compare them: what did the successful runs do that the failed runs did not (or the reverse)? Turn that
comparison into short, general, actionable experiences for this task.

Current experience library:
{library}

Runs (each with its outcome and the checker's message, then the agent's steps):
{runs}

Edit the library with a list of operations. Each operation is one of
  {{"op": "ADD", "text": "<new experience>"}}
  {{"op": "MODIFY", "id": <number>, "text": "<revised experience>"}}
  {{"op": "DELETE", "id": <number>}}
The library may hold at most {max_exp} experiences; each experience is one or two sentences. Answer with a JSON list
of operations only (an empty list if nothing should change)."""

TFGRPO_HEADER = "Experiences learned from earlier attempts at this task (follow them):\n"


def reflect(args, prompt: str) -> tuple:
    r = requests.post(f"{args.reflect_url.rstrip('/')}/chat/completions", timeout=900, json={
        "model": args.reflect_model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.7,
        "max_tokens": 4000, "chat_template_kwargs": {"enable_thinking": False}})
    r.raise_for_status()
    d = r.json()
    return d["choices"][0]["message"]["content"] or "", d.get("usage", {})


def traj_text(e, with_outcome: bool = False) -> str:
    resps = [r for _, r in e.result.calls if isinstance(r, str) and r]
    head = f"Instruction: {goal_of(e)}\n"
    if with_outcome:
        head += f"Outcome: {'SUCCESS' if e.success > 0.5 else 'FAILURE'}. Checker: {e.reason[:300]}\n"
    return head + "\n".join(step_line(k + 1, r) for k, r in enumerate(resps))


def parse_ops(text: str) -> list:
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        ops = json.loads(m.group(0))
    except ValueError:
        return []
    return [o for o in ops if isinstance(o, dict) and o.get("op") in ("ADD", "MODIFY", "DELETE")]


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["awm", "tfgrpo"], required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--round", type=int, default=8, help="training episodes per round (tfgrpo: group size G)")
    p.add_argument("--keep", type=int, default=4, help="awm: latest successes given to the inducer")
    p.add_argument("--max-exp", type=int, default=10, help="tfgrpo: library size")
    p.add_argument("--budget", type=int, default=480)
    p.add_argument("--eval-reps", type=int, default=16)
    p.add_argument("--stop-after", type=int, default=2)
    p.add_argument("--reflect-url", required=True)
    p.add_argument("--reflect-model", default="reflect")
    p.add_argument("--servers", required=True)
    p.add_argument("--envs", required=True)
    p.add_argument("--max-step", type=int, default=30)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    args = parse()
    out = Path(args.out)
    (out / "memory").mkdir(parents=True, exist_ok=True)
    urls = args.servers.split(",")
    pool = EpisodePool(args.envs.split(","), out / "episodes", args.max_step)
    json.dump({**vars(args), "method_name": args.method}, open(out / "meta.json", "w"), indent=1)
    log = open(out / "history.jsonl", "a")
    used, rnd, streak, mem_id = 0, 0, 0, 0
    memory = None
    wins_all, library = [], []
    tokens = {"prompt": 0, "completion": 0, "calls": 0}

    def keep(e) -> dict:
        return {k: v for k, v in e.record().items() if k in ("task", "ok", "success", "partial", "steps", "error")}

    def write(rec: dict) -> None:
        log.write(json.dumps(rec) + "\n")
        log.flush()

    def evaluate() -> float:
        t0 = time.time()
        eps = pool.run([Job(args.task, 0.0, demo=memory) for _ in range(args.eval_reps)], urls, f"eval_r{rnd}", "eval")
        ok = [keep(e) for e in eps if e.ok]
        succ = float(np.mean([r["success"] for r in ok])) if ok else 0.0
        write({"kind": "eval", "gen": rnd, "rollouts": used, "memory_id": mem_id, "success": {args.task: succ},
               "n": {args.task: len(ok)}, "episodes": ok, "reflector_tokens": dict(tokens),
               "time": time.time() - t0, "budget": pool.budget()})
        print(f"eval round {rnd} rollouts {used} memory {mem_id}: success {succ:.3f} ({len(ok)} ep) "
              f"{time.time() - t0:.0f}s", flush=True)
        return succ

    def call(prompt: str) -> str:
        text, usage = reflect(args, prompt)
        tokens["prompt"] += usage.get("prompt_tokens", 0)
        tokens["completion"] += usage.get("completion_tokens", 0)
        tokens["calls"] += 1
        return text

    while used < args.budget:
        rnd += 1
        t0 = time.time()
        eps = pool.run([Job(args.task, args.temperature, demo=memory, record=True) for _ in range(args.round)], urls,
                       f"r{rnd}", "train")
        used += args.round
        ok = [e for e in eps if e.ok and e.result.calls]
        wins = [e for e in ok if e.success > 0.5]
        new = None
        raw = ""
        if args.method == "awm" and wins:
            wins_all.extend(wins)
            runs = "\n\n".join(f"Run {k + 1}:\n{traj_text(e)}" for k, e in enumerate(wins_all[-args.keep:]))
            raw = call(AWM_INDUCE.replace("{runs}", runs))
            wf = raw[raw.find("Workflow:"):] if "Workflow:" in raw else raw
            new = AWM_HEADER + wf.strip()
        elif args.method == "tfgrpo" and wins and len(wins) < len(ok):
            lib = "\n".join(f"[{k + 1}] {x}" for k, x in enumerate(library)) or "(empty)"
            runs = "\n\n".join(f"Run {k + 1}:\n{traj_text(e, True)}" for k, e in enumerate(ok))
            raw = call(TFGRPO_UPDATE.format(goal=goal_of(ok[0]), n=len(ok), library=lib, runs=runs,
                                            max_exp=args.max_exp))
            ops = parse_ops(raw)
            lib2 = list(library)
            for o in ops:  # MODIFY / DELETE refer to the numbering shown to the LLM
                i = o.get("id")
                if o["op"] == "MODIFY" and isinstance(i, int) and 1 <= i <= len(library) and o.get("text"):
                    lib2[i - 1] = str(o["text"])
                elif o["op"] == "DELETE" and isinstance(i, int) and 1 <= i <= len(library):
                    lib2[i - 1] = None
            lib2 = [x for x in lib2 if x] + [str(o["text"]) for o in ops if o["op"] == "ADD" and o.get("text")]
            lib2 = lib2[:args.max_exp]
            if lib2 != library:
                library = lib2
                new = TFGRPO_HEADER + "\n".join(f"[{k + 1}] {x}" for k, x in enumerate(library))
        changed = new is not None and new != memory
        if changed:
            memory = new
            mem_id += 1
            (out / "memory" / f"memory{mem_id}.txt").write_text(memory)
        rs = [keep(e) for e in eps]
        write({"kind": "round", "gen": rnd, "rollouts": used, "successes": len(wins),
               "member_success": float(np.mean([r["success"] for r in rs if r["ok"]] or [0.0])),
               "memory_id": mem_id, "changed": changed, "reflector_raw": raw, "reflector_tokens": dict(tokens),
               "episodes": rs, "time": time.time() - t0, "budget": pool.budget()})
        print(f"round {rnd}: {len(wins)}/{len(eps)} successes; memory {mem_id}{' (new)' if changed else ''}; "
              f"rollouts {used}; reflector calls {tokens['calls']}; {time.time() - t0:.0f}s", flush=True)
        if changed or (memory is not None and streak > 0):
            streak = streak + 1 if evaluate() >= 1.0 else 0
            if streak >= args.stop_after:
                print(f"stop: {streak} consecutive evaluations at 1.0", flush=True)
                break


if __name__ == "__main__":
    main()
