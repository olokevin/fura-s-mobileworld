"""P1: the agent's own successful trajectory as an in-context demonstration (weights fixed).
Trajectory-as-exemplar prompting (Synapse, Zheng et al. 2024) / self-generated in-context examples, on one MobileWorld
task.

Per round: --round episodes at --temperature with the current demo (training rollouts, recorded). Every successful
episode is a candidate demo; the demo is the shortest success found so far (fewest steps), written as text, one line per
step with the model's Thought and its action JSON, and inserted as a user message right after the system prompt on every
step (mwt.episode.run_episode demo_text). Whenever the demo changes, the agent with the demo gets a greedy evaluation
(--eval-reps episodes, not counted). Stops after --stop-after consecutive evaluations at 1.0 or at --budget.
--variant b (P1b): the demo drops the final answer/terminate step and its header says that none of the steps has been
done yet (P1 on Reply: greedy answered "task finished" at step 1 in 32/32 eval episodes, copying the demo's last step).
--task may list several tasks (E2 M-P): each task keeps its own demo, the agent gets the demo of the task it runs, rounds
explore the tasks that did not score 1.0 in the last evaluation, and every evaluation covers all tasks (stop when all
are 1.0 in --stop-after consecutive evaluations).
Outputs in --out: meta.json, history.jsonl (round / eval records), demos/ (every demo text), demos.json (current demo
per task), episodes/.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "workers")]
from mwt.pool import Job  # noqa: E402

from methods.e3.harness import E3Pool, summary  # noqa: E402

EVAL_PSEED = 10000  # perturbation seeds of evaluation episodes, shared with the other E3 arms

HEADER = ("Below is a successful demonstration of this exact task, recorded earlier on this phone. Each line is one "
          "step: the reasoning and the action that was taken. The screen layout may differ slightly; use it as a guide "
          "and verify each step against the current screenshot.\n")


def step_line(k: int, resp: str) -> str:
    th = re.search(r"<thinking>(.*?)</thinking>", resp, re.S)
    tc = re.search(r"<tool_call>(.*?)</tool_call>", resp, re.S)
    thought = re.sub(r"^\s*Thought:\s*", "", th.group(1).strip()) if th else ""
    action = tc.group(1).strip() if tc else resp.strip()
    try:
        action = json.dumps(json.loads(action).get("arguments", action), ensure_ascii=False)
    except (ValueError, AttributeError):
        pass
    return f"Step {k}: {' '.join(thought.split())} Action: {action}"


HEADER_B = ("Below is a successful demonstration of this exact task from an earlier attempt on this phone. None of these "
            "steps has been done yet in the current attempt: you are starting from the beginning, so look at the current "
            "screenshot, find where you are in the demonstration, and do the next step. Each line is one step: the "
            "reasoning and the action that was taken. The demonstration stops before the final 'task finished' answer; "
            "answer only after the requested goal has actually been completed on the current screen.\n")


def is_final(resp: str) -> bool:
    return bool(re.search(r'"action"\s*:\s*"(answer|terminate)"', resp))


def demo_text(goal: str, responses: list, variant: str = "a") -> str:
    if variant == "b":
        responses = [r for r in responses if not is_final(r)]
    head = HEADER_B if variant == "b" else HEADER
    return head + f"Task: {goal}\n" + "\n".join(step_line(k + 1, r) for k, r in enumerate(responses))


def goal_of(e) -> str:
    """The task goal from the episode's MobileWorld traj.json (<root>/<task>/traj.json)."""
    try:
        t = json.load(open(Path(e.root) / e.job.task / "traj.json"))
        return next(iter(t.values()))["traj"][0]["task_goal"]
    except Exception:
        return ""


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--round", type=int, default=8, help="training episodes per round")
    p.add_argument("--budget", type=int, default=480)
    p.add_argument("--eval-reps", type=int, default=16)
    p.add_argument("--stop-after", type=int, default=2)
    p.add_argument("--variant", choices=["a", "b"], default="a",
                   help="b: drop the final answer/terminate step and say that no step has been done yet (P1b)")
    p.add_argument("--perturb", type=float, default=0.0, help="E3 S3 perturbation probability per step")
    p.add_argument("--ui", default=None, help="optional Android UI shift (e.g. font+density+dark)")
    p.add_argument("--eval-every", type=int, default=0, help="also evaluate every N rounds (0: only on demo change)")
    p.add_argument("--no-rollback", action="store_true",
                   help="disable reverting a newly adopted shorter demo when its greedy eval drops below the previous best")
    p.add_argument("--servers", required=True)
    p.add_argument("--envs", required=True)
    p.add_argument("--max-step", type=int, default=30)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    args = parse()
    tasks = args.task.split(",")  # several tasks (E2 M-P): one demo per task, retrieved by task identity
    out = Path(args.out)
    (out / "demos").mkdir(parents=True, exist_ok=True)
    urls = args.servers.split(",")
    pool = E3Pool(args.envs.split(","), out / "episodes", args.max_step)  # = EpisodePool when --perturb 0
    json.dump({**vars(args), "method": "traj_demo"}, open(out / "meta.json", "w"), indent=1)
    log = open(out / "history.jsonl", "a")
    used, rnd, streak, demo_id, pk = 0, 0, 0, 0, 0
    demo = {t: None for t in tasks}
    demo_steps = {t: None for t in tasks}
    best_demo = {t: None for t in tasks}
    best_steps = {t: None for t in tasks}
    best_score = {t: -1.0 for t in tasks}
    rejected_demos = {t: set() for t in tasks}
    last = {t: 0.0 for t in tasks}  # last greedy success per task

    def keep(e) -> dict:
        return {k: v for k, v in e.record().items() if k in ("task", "ok", "success", "partial", "steps", "error")}

    def evaluate(changed_tasks=()) -> float:
        t0 = time.time()
        eps = pool.run([Job(t, 0.0, demo=demo[t], meta={"perturb": args.perturb, "pseed": EVAL_PSEED + k, "ui": args.ui})
                        for t in tasks for k in range(args.eval_reps)], urls, f"eval_r{rnd}", "eval")
        ok = [keep(e) for e in eps if e.ok]
        sm = {t: summary([e for e in eps if e.job.task == t]) for t in tasks}
        succ = {t: float(np.mean([r["success"] for r in ok if r["task"] == t] or [0.0])) for t in tasks}
        rolled_back = []
        for t in tasks:
            if not args.no_rollback and t in changed_tasks and succ[t] < best_score[t]:
                if demo[t] is not None:
                    rejected_demos[t].add(demo[t])
                demo[t], demo_steps[t] = best_demo[t], best_steps[t]
                rolled_back.append(t)
            elif succ[t] >= best_score[t]:
                best_score[t] = succ[t]
                best_demo[t], best_steps[t] = demo[t], demo_steps[t]
        if rolled_back:
            json.dump({k: v for k, v in demo.items() if v}, open(out / "demos.json", "w"), indent=1)
            print(f"rollback demo on {rolled_back}: kept best_score {[best_score[t] for t in rolled_back]}", flush=True)
        last.update({t: best_score[t] if t in rolled_back else succ[t] for t in tasks})
        log.write(json.dumps({"kind": "eval", "gen": rnd, "rollouts": used, "demo_id": demo_id, "demo_steps": demo_steps,
                              "success": succ, "rolled_back": rolled_back,
                              "n": {t: sum(r["task"] == t for r in ok) for t in tasks},
                              "summary": sm, "episodes": ok, "time": time.time() - t0, "budget": pool.budget()}) + "\n")
        log.flush()
        print(f"eval round {rnd} rollouts {used} demos {demo_steps}: " +
              " ".join(f"{t} {succ[t]:.3f} steps {sm[t]['steps_success']} recovery {sm[t]['recovery']} "
                       f"llm {sm[t]['llm_s_per_call']}" for t in tasks) + f" ({len(ok)} ep) {time.time() - t0:.0f}s",
              flush=True)
        return min(succ.values())

    if not args.no_rollback:
        evaluate()

    while used < args.budget:
        rnd += 1
        t0 = time.time()
        todo = [t for t in tasks if last[t] < 1.0] or tasks  # explore the tasks not yet solved in the last evaluation
        jobs = [todo[k % len(todo)] for k in range(args.round)]
        pk += len(jobs)
        eps = pool.run([Job(t, args.temperature, demo=demo[t], record=True,
                            meta={"perturb": args.perturb, "pseed": 7919 * (pk - k), "ui": args.ui}) for k, t in enumerate(jobs)],
                       urls, f"r{rnd}", "train")
        used += args.round
        wins = [e for e in eps if e.ok and e.success > 0.5]
        changed_tasks = set()
        for e in wins:
            t = e.job.task
            resps = [r for _, r in e.result.calls if isinstance(r, str) and r]
            if resps and (demo_steps[t] is None or len(resps) < demo_steps[t]):
                cand = demo_text(goal_of(e), resps, args.variant)
                if cand in rejected_demos[t]:
                    continue
                demo_id += 1
                demo_steps[t] = len(resps)
                demo[t] = cand
                (out / "demos" / f"demo{demo_id}_{t}.txt").write_text(demo[t])
                json.dump({k: v for k, v in demo.items() if v}, open(out / "demos.json", "w"), indent=1)
                changed_tasks.add(t)
        changed = bool(changed_tasks)
        rs = [keep(e) for e in eps]
        log.write(json.dumps({"kind": "round", "gen": rnd, "rollouts": used, "successes": len(wins), "tasks": jobs,
                              "member_success": float(np.mean([r["success"] for r in rs if r["ok"]] or [0.0])),
                              "demo_id": demo_id, "demo_steps": demo_steps, "episodes": rs,
                              "time": time.time() - t0, "budget": pool.budget()}) + "\n")
        log.flush()
        print(f"round {rnd}: {len(wins)}/{len(eps)} successes on {sorted(set(jobs))}; demos {demo_steps}; "
              f"rollouts {used}; {time.time() - t0:.0f}s", flush=True)
        periodic = args.eval_every and rnd % args.eval_every == 0
        if any(demo.values()) and (changed or streak > 0 or periodic):
            streak = streak + 1 if evaluate(changed_tasks) >= 1.0 else 0
            if args.stop_after and streak >= args.stop_after:
                print(f"stop: {streak} consecutive evaluations at 1.0", flush=True)
                break


if __name__ == "__main__":
    main()
