"""SK: rule-distilled, execution-verified, element-anchored skill on one MobileWorld task; no LLM besides the policy
(E3 arm SK; skill construction in methods/e3/skill.py).

Per round: --round exploration episodes at --temperature, the model acting alone with the current skill text in its
prompt (none before the first skill). Each successful episode that is shorter than the current skill becomes a
candidate (waits and repeated clicks removed) and is verified by one greedy episode that executes it as a pure script
(fallback off), recording the accessibility anchor of every click. --verify-clean runs that verification without
perturbation (a privilege of this arm in S3, stated in the doc). A candidate whose verification succeeds becomes the
skill. Exploration and verification episodes are both counted rollouts (at most --max-verify verifications per round).
Evaluation (not counted), whenever the skill changes and every --eval-every rounds:
  hybrid - scripted execution with model fallback (skill text in the prompt), --eval-reps greedy episodes;
  replay - pure script, no model (does replay alone solve it?), --replay-reps episodes.
Outputs in --out: meta.json, history.jsonl, skills/ (every verified skill as json and text), skill.json (current).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "workers")]
from mwt.pool import Job  # noqa: E402

from methods.e3.harness import E3Pool, summary  # noqa: E402
from methods.e3.skill import CLICKS, Skill  # noqa: E402

EVAL_PSEED = 10000


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--round", type=int, default=8)
    p.add_argument("--budget", type=int, default=240)
    p.add_argument("--eval-reps", type=int, default=16)
    p.add_argument("--replay-reps", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=4, help="rounds between evaluations (besides skill changes)")
    p.add_argument("--max-verify", type=int, default=2)
    p.add_argument("--perturb", type=float, default=0.0)
    p.add_argument("--verify-clean", type=int, default=1)
    p.add_argument("--loop-removal", type=int, default=0, help="SK+: trace screen states, cut detours before verifying")
    p.add_argument("--servers", required=True)
    p.add_argument("--envs", required=True)
    p.add_argument("--max-step", type=int, default=30)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    args = parse()
    out = Path(args.out)
    (out / "skills").mkdir(parents=True, exist_ok=True)
    urls = args.servers.split(",")
    pool = E3Pool(args.envs.split(","), out / "episodes", args.max_step)
    json.dump({**vars(args), "method": "skill"}, open(out / "meta.json", "w"), indent=1)
    log = open(out / "history.jsonl", "a")
    used, rnd, sid, pk = 0, 0, 0, 0
    skill = None
    goal = None

    def keep(e) -> dict:
        r = {k: v for k, v in e.record().items() if k in ("task", "ok", "success", "partial", "steps", "error")}
        r.update(perturbations=len(e.extra.get("events", [])), script_steps=e.extra.get("script_steps", 0),
                 model_steps=e.extra.get("model_steps", 0))
        return r

    def evaluate() -> None:
        t0 = time.time()
        text = skill.text(goal)
        hyb = [Job(args.task, 0.0, demo=text, meta={"perturb": args.perturb, "pseed": EVAL_PSEED + k, "skill": skill})
               for k in range(args.eval_reps)]
        rep = [Job(args.task, 0.0, meta={"perturb": args.perturb, "pseed": EVAL_PSEED + k, "skill": skill,
                                         "skill_fallback": False}) for k in range(args.replay_reps)]
        eps = pool.run(hyb + rep, urls, f"eval_r{rnd}", "eval")
        sh, sr = summary(eps[:len(hyb)]), summary(eps[len(hyb):])
        log.write(json.dumps({"kind": "eval", "gen": rnd, "rollouts": used, "skill_id": sid, "skill_len": len(skill),
                              "summary": sh, "replay": sr, "success": {args.task: sh["success"]},
                              "episodes": [keep(e) for e in eps], "time": time.time() - t0,
                              "budget": pool.budget()}) + "\n")
        log.flush()
        print(f"eval round {rnd} rollouts {used} skill {sid} ({len(skill)} steps): hybrid {sh['success']:.3f} "
              f"steps {sh['steps_success']} recovery {sh['recovery']} | replay {sr['success']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    def try_verify(cand) -> bool:
        """One pure-script greedy episode with `cand` (recording anchors); on success it becomes the skill."""
        nonlocal skill, sid, pk, used, verified, changed
        verified += 1
        pk += 1
        v = pool.run([Job(args.task, 0.0, meta={"perturb": 0.0 if args.verify_clean else args.perturb,
                                                 "pseed": 7919 * pk, "skill": cand, "skill_fallback": False})],
                     urls, f"r{rnd}_verify{verified}", "train")[0]
        used += 1
        anchors = v.extra.get("anchors") or []
        ok = v.ok and v.success > 0.5 and all(a is not None or s["action"].get("action_type") not in CLICKS
                                                for a, s in zip(anchors, cand.steps))
        log.write(json.dumps({"kind": "verify", "gen": rnd, "rollouts": used, "cand_len": len(cand), "ok": ok,
                              "episode": keep(v), "source": cand.source}) + "\n")
        if ok:
            sid += 1
            skill = Skill(cand.goal, [{**s, "anchor": a} for s, a in zip(cand.steps, anchors)], cand.source, True)
            skill.dump(out / "skills" / f"skill{sid}.json")
            (out / "skills" / f"skill{sid}.txt").write_text(skill.text(goal))
            skill.dump(out / "skill.json")
            changed = True
        return ok

    verified = 0
    changed = False
    while used < args.budget:
        rnd += 1
        t0 = time.time()
        jobs = []
        for _ in range(args.round):
            pk += 1
            jobs.append(Job(args.task, args.temperature, demo=skill.text(goal) if skill else None,
                            meta={"perturb": args.perturb, "pseed": 7919 * pk, "ui_trace": bool(args.loop_removal)}))
        eps = pool.run(jobs, urls, f"r{rnd}", "train")
        used += len(jobs)
        wins = sorted([e for e in eps if e.ok and e.success > 0.5], key=lambda e: e.result.steps)
        changed, verified = False, 0
        for e in wins:
            if verified >= args.max_verify or used >= args.budget:
                break
            cands = [Skill.from_traj(e.root / args.task / "traj.json", source=str(e.root))]
            if args.loop_removal:
                cut = Skill.from_traj(e.root / args.task / "traj.json", source=str(e.root) + ":cut",
                                      states=e.extra.get("ui_states"))
                if len(cut) < len(cands[0]):
                    cands.insert(0, cut)
            goal = goal or cands[0].goal
            for cand in cands:
                if verified >= args.max_verify or used >= args.budget:
                    break
                if skill is not None and len(cand) >= len(skill):
                    continue
                if try_verify(cand):
                    break
        rs = [keep(e) for e in eps]
        log.write(json.dumps({"kind": "round", "gen": rnd, "rollouts": used, "successes": len(wins),
                              "win_steps": [e.result.steps for e in wins], "skill_id": sid,
                              "skill_len": len(skill) if skill else None, "episodes": rs, "time": time.time() - t0,
                              "budget": pool.budget()}) + "\n")
        log.flush()
        print(f"round {rnd}: {len(wins)}/{len(eps)} successes (steps {[e.result.steps for e in wins]}); skill {sid} "
              f"({len(skill) if skill else '-'} steps); rollouts {used}; {time.time() - t0:.0f}s", flush=True)
        if skill is not None and (changed or rnd % args.eval_every == 0):
            evaluate()


if __name__ == "__main__":
    main()
