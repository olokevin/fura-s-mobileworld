"""GEPA (Agrawal et al. 2025, "GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning") on one
MobileWorld task: the weights stay fixed; an instruction text placed in the agent's context is evolved by reflection.

The optimized "module" is one instruction, put on every step as its own user message right after MAI-UI's system prompt
(the in-context slot of mwt.episode.run_episode). The seed candidate is the empty instruction (the base agent).

Instances. A task has one goal, so instances are episodes with fixed sampling streams: instance i = an episode at
--temperature with common-random-numbers seed i (same seed, same sampled tokens for the same prompt). D_pareto = seeds
0..P-1, D_feedback = seeds P..P+F-1. Metric = checker partial credit (= 1 on success).

Per iteration (GEPA Algorithm 1, one module):
  1. select a parent by GEPA's Pareto rule: candidates that are best on at least one D_pareto instance (dominated ones
     dropped), sampled with probability proportional to the number of instances they are best on;
  2. run the parent on a minibatch of --minibatch D_feedback instances, recording the agent's responses;
  3. the reflection LM reads the parent's instruction, the task goal, every step's thinking + action and the checker's
     feedback, and writes a new instruction (GEPA's reflection prompt);
  4. run the child on the same minibatch; if its total score is higher than the parent's, add it to the pool and score
     it on D_pareto.
The best candidate is the one with the highest mean D_pareto score. Every episode above counts toward the rollout
budget (--budget), as in GEPA; when a new best appears, it is evaluated on --eval-reps greedy episodes, outside the budget.

Outputs in --out: meta.json, history.jsonl (iter / candidate / eval records, each with the budget spent), candidates.json.
Needs: policy servers (vLLM, any worker), and an OpenAI-compatible reflection LM (--reflect-url, --reflect-model).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import requests

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / 'workers')]
from mwt.pool import Episode, EpisodePool, Job  # noqa: E402

# GEPA's reflection meta-prompt (paper, Appendix), with the inputs / outputs / feedback filled in per minibatch
REFLECT = """I provided an assistant with the following instructions to perform a task for me:
```
{instruction}
```

The following are examples of different task inputs provided to the assistant along with the assistant's response for \
each of them, and some feedback on how the assistant's response could be better:
```
{examples}
```

Your task is to write a new instruction for the assistant.

Read the inputs carefully and identify the input format and infer detailed task description about the task I wish to \
solve with the assistant.

Read all the assistant responses and the corresponding feedback. Identify all niche and domain specific factual \
information about the task and include it in the instruction, as a lot of it may not be available to the assistant in \
the future. The assistant may have utilized a generalizable strategy to solve the task, if so, include that in the \
instruction as well.

Provide the new instructions within ``` blocks."""

CONTEXT = """The assistant is a GUI agent operating an Android phone. On every step it sees the task goal and the \
current screenshot, writes its reasoning in <thinking>, and emits one action as a <tool_call> (click, long_press, \
type, swipe, open, system_button, wait, answer, ask_user, terminate, ...). Your instruction is shown to it on every \
step, before the task goal. Episodes end when it calls terminate or after {max_step} steps; a checker then scores the \
final phone state."""


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--servers", required=True, help="policy servers (round-robin over episodes)")
    p.add_argument("--envs", required=True)
    p.add_argument("--reflect-url", required=True, help="OpenAI-compatible base URL of the reflection LM")
    p.add_argument("--reflect-model", required=True)
    p.add_argument("--reflect-max-tokens", type=int, default=8000)
    p.add_argument("--reflect-temperature", type=float, default=0.7)
    p.add_argument("--reflect-thinking", action="store_true", help="let a hybrid-reasoning reflection LM think first")
    p.add_argument("--budget", type=int, default=480, help="rollouts (episodes) for optimization")
    p.add_argument("--minibatch", type=int, default=3)
    p.add_argument("--pareto", type=int, default=8, help="D_pareto size (instances = CRN seeds)")
    p.add_argument("--feedback", type=int, default=32, help="D_feedback size")
    p.add_argument("--temperature", type=float, default=0.7, help="rollout temperature (instances are CRN streams)")
    p.add_argument("--eval-reps", type=int, default=16, help="greedy episodes for each new best (outside the budget)")
    p.add_argument("--stop-at", type=float, default=None,
                   help="stop once the best candidate's D_pareto mean and greedy eval both reach this")
    p.add_argument("--step-chars", type=int, default=600, help="characters kept per step response in the reflection")
    p.add_argument("--max-step", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    return p.parse_args()


def task_goal(ep: Episode, instruction: str) -> str:
    """The MAI-UI task instruction: the first user text in the recorded prompt that is not our instruction."""
    if not ep.result.calls:
        return ""
    for m in ep.result.calls[0][0]:
        c = m.get("content")
        if m.get("role") == "user" and isinstance(c, list):
            for part in c:
                if part.get("type") == "text" and part.get("text") != instruction:
                    return part["text"]
    return ""


def trace(ep: Episode, k: int, step_chars: int) -> str:
    r = ep.result
    lines = [f"# Example {k + 1}", f"Outcome: {'SUCCESS' if ep.success else 'FAILURE'} (score {ep.partial:.2f}, "
             f"{r.steps} steps)" + (f"; episode error: {r.error[:200]}" if r.error else "")]
    for t, (_, resp) in enumerate(r.calls):
        txt = re.sub(r"\s+", " ", resp if isinstance(resp, str) else str(resp)).strip()
        if len(txt) > step_chars:  # keep the end: the action is the last part of the response
            txt = txt[: step_chars // 3] + " [...] " + txt[-(2 * step_chars) // 3:]
        lines.append(f"Step {t + 1}: {txt}")
    lines.append(f"Feedback from the checker: {ep.reason or '(no checker report)'}")
    if not ep.success:
        lines.append("The task was NOT completed: find the mistake in the steps above and how to avoid it.")
    return "\n".join(lines)


def reflect(args, instruction: str, goal: str, eps: list) -> tuple:
    examples = f"Task input (goal): {goal}\n\n" + "\n\n".join(trace(e, k, args.step_chars) for k, e in enumerate(eps))
    prompt = CONTEXT.format(max_step=args.max_step) + "\n\n" + REFLECT.format(
        instruction=instruction or "(no instructions)", examples=examples)
    t0 = time.time()
    for attempt in range(3):
        try:
            r = requests.post(f"{args.reflect_url.rstrip('/')}/chat/completions", timeout=1800, json={
                "model": args.reflect_model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": args.reflect_max_tokens, "temperature": args.reflect_temperature,
                "chat_template_kwargs": {"enable_thinking": args.reflect_thinking}})
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"] or ""
        except (requests.RequestException, KeyError, ValueError) as e:
            text = f"(reflection failed: {e})"
            time.sleep(10)
            continue
        text = text.split("</think>")[-1]
        blocks = re.findall(r"```(?:[a-zA-Z]*\n)?(.*?)```", text, re.S)
        if blocks and blocks[-1].strip():
            return blocks[-1].strip(), len(prompt), time.time() - t0
    return None, len(prompt), time.time() - t0


def pareto_select(scores: list, rng: random.Random) -> int:
    """GEPA's candidate selection. scores[k] = per-instance D_pareto scores of candidate k."""
    S = np.array(scores)
    best = S.max(0)
    fronts = [set(np.where(S[:, i] == best[i])[0].tolist()) for i in range(S.shape[1])]
    cand = set().union(*fronts)
    # drop candidates dominated by another front member (<= everywhere, < somewhere)
    keep = [k for k in cand if not any(np.all(S[j] >= S[k]) and np.any(S[j] > S[k]) for j in cand if j != k)]
    freq = [sum(k in f for f in fronts) for k in keep]
    return rng.choices(keep, weights=freq)[0]


def main() -> None:
    args = parse()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    servers = args.servers.split(",")
    pool = EpisodePool(args.envs.split(","), out / "episodes", args.max_step)
    rng = random.Random(args.seed)
    base = 1000 * args.seed
    pareto_seeds = [base + i for i in range(args.pareto)]
    feedback_seeds = [base + args.pareto + i for i in range(args.feedback)]
    json.dump(vars(args) | {"pareto_seeds": pareto_seeds, "feedback_seeds": feedback_seeds},
              open(out / "meta.json", "w"), indent=1)
    log = open(out / "history.jsonl", "a")

    def write(rec: dict) -> None:
        rec["budget"] = pool.budget()
        log.write(json.dumps(rec) + "\n")
        log.flush()

    def run(text: str, seeds: list, tag: str, record: bool = False, kind: str = "train", temperature=None) -> list:
        t = args.temperature if temperature is None else temperature
        jobs = [Job(args.task, t, crn=s if t > 0 else None, demo=text or None, record=record) for s in seeds]
        return pool.run(jobs, servers, tag, kind)

    def spent() -> int:
        return pool.budget().get("train_episodes", 0)

    cands = []  # {"id", "parent", "text", "pareto": [per instance], "mean", "iter", "budget"}
    best_id, best_eval = None, None

    def add(text: str, parent, it: int) -> dict:
        eps = run(text, pareto_seeds, f"c{len(cands)}_pareto")
        sc = [e.partial if e.ok else 0.0 for e in eps]
        c = {"id": len(cands), "parent": parent, "text": text, "pareto": sc, "mean": float(np.mean(sc)), "iter": it,
             "errors": sum(not e.ok for e in eps)}
        cands.append(c)
        write({"kind": "candidate", **c})
        json.dump(cands, open(out / "candidates.json", "w"), indent=1)
        print(f"candidate {c['id']} (parent {parent}, iter {it}): pareto mean {c['mean']:.3f} {sc} "
              f"budget {spent()}", flush=True)
        return c

    def evaluate_best(it: int) -> None:
        nonlocal best_id, best_eval
        b = max(cands, key=lambda c: (c["mean"], -c["id"]))
        if b["id"] == best_id:
            return
        best_id = b["id"]
        t0 = time.time()
        eps = run(b["text"], list(range(args.eval_reps)), f"eval_c{b['id']}", kind="eval", temperature=0.0)
        ok = [e for e in eps if e.ok]
        best_eval = float(np.mean([e.success for e in ok])) if ok else None
        write({"kind": "eval", "iter": it, "cand": b["id"], "pareto_mean": b["mean"], "temperature": 0.0,
               "success": best_eval, "n": len(ok), "train_rollouts": spent(), "time": time.time() - t0})
        print(f"eval best c{b['id']} greedy: {best_eval} ({len(ok)}) at {spent()} train rollouts", flush=True)

    add("", None, 0)
    evaluate_best(0)
    it = 0
    while spent() + 2 * args.minibatch <= args.budget:
        if args.stop_at is not None and best_eval is not None and best_eval >= args.stop_at and \
                max(c["mean"] for c in cands) >= args.stop_at:
            print(f"stop: best reached {args.stop_at}", flush=True)
            break
        it += 1
        t0 = time.time()
        k = pareto_select([c["pareto"] for c in cands], rng)
        parent = cands[k]
        mb = rng.sample(feedback_seeds, args.minibatch)
        eps = run(parent["text"], mb, f"it{it}_parent", record=True)
        s_parent = [e.partial if e.ok else 0.0 for e in eps]
        goal = next((g for g in (task_goal(e, parent["text"]) for e in eps) if g), "")
        rec = {"kind": "iter", "iter": it, "parent": k, "minibatch": mb, "parent_scores": s_parent}
        if all(s >= 1.0 for s in s_parent):  # nothing to learn from on this minibatch (GEPA skips perfect batches)
            write(rec | {"skipped": "parent perfect", "time": time.time() - t0})
            print(f"iter {it}: parent c{k} perfect on minibatch, skipped (budget {spent()})", flush=True)
            continue
        text, n_chars, t_ref = reflect(args, parent["text"], goal, eps)
        if text is None:
            write(rec | {"skipped": "no instruction parsed", "prompt_chars": n_chars, "t_reflect": t_ref})
            print(f"iter {it}: reflection gave no instruction", flush=True)
            continue
        child_eps = run(text, mb, f"it{it}_child")
        s_child = [e.partial if e.ok else 0.0 for e in child_eps]
        accepted = sum(s_child) > sum(s_parent)
        rec |= {"child_scores": s_child, "accepted": accepted, "child_text": text, "prompt_chars": n_chars,
                "t_reflect": t_ref}
        print(f"iter {it}: parent c{k} {s_parent} -> child {s_child} {'ACCEPT' if accepted else 'reject'} "
              f"(reflect {t_ref:.0f}s, budget {spent()})", flush=True)
        if accepted and spent() + args.pareto <= args.budget:
            c = add(text, k, it)
            rec["child_id"] = c["id"]
            evaluate_best(it)
        write(rec | {"time": time.time() - t0})
    b = max(cands, key=lambda c: (c["mean"], -c["id"]))
    write({"kind": "final", "best": b["id"], "best_text": b["text"], "pareto_mean": b["mean"], "greedy_eval": best_eval,
           "iterations": it, "candidates": len(cands)})
    print(f"done: best c{b['id']} pareto {b['mean']:.3f} greedy {best_eval} after {spent()} train rollouts", flush=True)


if __name__ == "__main__":
    main()
