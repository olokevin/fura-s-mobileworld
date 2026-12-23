"""ZO-PG: ES whose member fitness is a teacher-forced policy-gradient surrogate instead of episode success.

Per generation:
  1. Roll out --episodes episodes of the task with the CENTER policy (exact prompts recorded). Their success rate is
     the generation's on-policy evaluation.
  2. Step advantages A_t: anchor-state groups over screenshots, return = discounted partial credit (mwt/rewards.py).
  3. Member fitness F(theta +- sigma eps_i) = mean_t A_t log pi(a_t | s_t) over the steps with A_t != 0, by
     teacher forcing on the recorded prompts (no environment).
  4. Same ES update as es_single.py: antithetic pairs, z-scored fitness, theta += (alpha/N) sum (z+ - z-) eps.

Task family: --task may list several tasks (comma-separated); each generation then draws --tasks-per-gen of them and
splits the --episodes center rollouts evenly over them. Anchor groups never span two tasks (same screen, different goal).

Optional --demo-file keeps an in-context demonstration in every rollout prompt; --eval-no-demo-every adds a no-demo
evaluation every k generations to measure whether the skill is internalized.

--score-without-demo (context distillation): rollouts keep the demo, but members are scored on the same steps with the
demo message removed from the prompt, F = mean_t A_t log pi(a_t | s_t without demo). Steps whose thinking mentions the
demo (e.g. its user "rainbow123") are left out of scoring, since without the demo in context they make no sense. Each
generation also logs the demo gap at the center, mean over A_t > 0 steps of log pi(a|demo) - log pi(a|no demo).

--baseline-window K (for small --episodes, e.g. 1): anchor groups need two episodes of the same generation, so instead
A_t = gamma^(T-1-t) (R - b), with b the mean return of the previous K center episodes (no update until one exists).
--guard-window K measures the guard's malformed rate over the steps of the last K center episodes, against
--guard-base if given.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / 'workers')]
from mwt.es_client import EsServer  # noqa: E402
from mwt.logprob import prompt_len as _prompt_len, resp_logp as _resp_logp  # noqa: E402
from mwt.pool import EpisodePool, Job  # noqa: E402
from mwt.rewards import anchor_advantages, anchor_groups, dhash_image, last_screenshot, malformed  # noqa: E402
from mwt.rewards import partial_credit  # noqa: E402


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, help="one task, or a comma-separated family of train tasks")
    p.add_argument("--tasks-per-gen", type=int, default=1, help="tasks drawn per generation when --task is a family")
    p.add_argument("--scope", default="fura_s_paper")
    p.add_argument("--sigma", type=float, default=0.03)
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--episodes", type=int, default=16, help="center rollouts per generation")
    p.add_argument("--generations", type=int, default=15)
    p.add_argument("--servers", required=True)
    p.add_argument("--envs", required=True)
    p.add_argument("--max-step", type=int, default=30)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--hash-thr", type=int, default=10)
    p.add_argument("--concurrency", type=int, default=3, help="logprob requests in flight per server")
    p.add_argument("--demo-file", default=None)
    p.add_argument("--eval-no-demo-every", type=int, default=0)
    p.add_argument("--score-without-demo", action="store_true", help="context distillation: score members without demo")
    p.add_argument("--demo-ref", default=r"rainbow123|demonstrat|reference|\bdemo\b|\bexample\b",
                   help="regex: thinking that mentions the demo; such steps are not scored without the demo")
    p.add_argument("--model", default="", help="served base model path (recorded in meta.json only)")
    p.add_argument("--eval-episodes", type=int, default=16)
    p.add_argument("--replay-gens", type=int, default=0,
                   help="also score the A_t > 0 steps of successful episodes from the last k generations")
    p.add_argument("--guard", action="store_true",
                   help="format guard: if the center's malformed-response rate exceeds max(2x gen-1 rate, +0.02), "
                        "revert the last update and halve kappa")
    p.add_argument("--baseline-window", type=int, default=0,
                   help="episode-level baseline over the last K center episodes instead of anchor groups (0 = off)")
    p.add_argument("--guard-window", type=int, default=0,
                   help="guard rate over the steps of the last K center episodes (0 = this generation only)")
    p.add_argument("--guard-base", type=float, default=None, help="guard reference rate (default: first generation's)")
    p.add_argument("--strict-reply", action="store_true",
                   help="return 0 for episodes whose checker reports reply_target=0 (a post that is not a reply to the "
                        "target toot), instead of the checker's partial credit")
    p.add_argument("--resume", action="store_true", help="replay history.jsonl onto fresh servers and continue")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    args = parse()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    servers = [EsServer(u) for u in args.servers.split(",")]
    S = len(servers)
    demo = open(args.demo_file).read() if args.demo_file else None
    distill = args.score_without_demo and demo is not None
    demo_ref = re.compile(args.demo_ref, re.I)

    def strip_demo(m):  # mw_episode inserts the demo as its own user message right after the system prompt
        return [x for x in m if x.get("content") != [{"type": "text", "text": demo}]]
    pool = EpisodePool(args.envs.split(","), out / "episodes", args.max_step)
    infos = [s.init(args.scope) for s in servers]
    kappa = args.kappa
    N = 2 * args.pairs
    rng = random.Random(args.seed + 1)
    tasks = args.task.split(",")
    task_rng = random.Random(args.seed + 2)  # separate stream, so the seeds' rng (checked on resume) is unchanged

    def draw_tasks() -> list:
        return task_rng.sample(tasks, args.tasks_per_gen) if len(tasks) > 1 else tasks
    start, base_bad, last = 1, args.guard_base, None  # last = (seeds, coeffs) of the most recent applied update
    past_R = deque(maxlen=args.baseline_window or 1)  # returns of previous center episodes (--baseline-window)
    past_bad = deque(maxlen=args.guard_window or 1)  # (malformed, steps) per center episode (--guard-window)
    hist = out / "history.jsonl"
    if args.resume and hist.exists():
        for r in map(json.loads, open(hist)):
            if r["kind"] != "gen":
                continue
            draw_tasks()
            for s in servers:
                s.update(r["seeds"], r["coeffs"])
            if r.get("revert"):
                last = None
                past_bad.clear()
            else:
                past_R.extend(r.get("ep_partial", []))
                past_bad.extend(r.get("ep_bad", []))
                assert r["seeds"] == [rng.randrange(1 << 31) for _ in range(args.pairs)], "rng replay mismatch"
                last = (r["seeds"], r["coeffs"])
            kappa = r.get("kappa_next", kappa)
            if "budget" in r:  # rollouts spent before the resume (runs logged by this version)
                pool.used = Counter(r["budget"])
            if base_bad is None and r.get("malformed_rate") is not None:
                base_bad = r["malformed_rate"]
            start = r["gen"] + 1
        print(f"resumed: replayed history up to gen {start - 1}, kappa {kappa}, {servers[0].stats()}", flush=True)
    meta = out / ("meta.json" if start == 1 else f"meta_resume_g{start}.json")
    json.dump({**vars(args), "alpha": args.kappa * args.sigma, "dim": infos[0]["dim"]}, open(meta, "w"), indent=1)
    log = open(hist, "a")
    buffer = []  # per generation: list of (messages, response, prompt_len, A) from successful episodes, A > 0

    def rollouts(n: int, tag: str, with_demo: bool, record: bool, task_list: list, kind: str = "train"):
        jobs = [Job(task_list[k % len(task_list)], args.temperature, demo=demo if with_demo else None, record=record)
                for k in range(n)]
        # the prompts (with images) are kept in memory by record=True; the pool drops the PNGs
        return [(e.result, e.reason) for e in pool.run(jobs, [s.url for s in servers], tag, kind)]

    for gen in range(start, args.generations + 1):
        t0 = time.time()
        alpha = kappa * args.sigma
        gen_tasks = draw_tasks()
        # 1. center rollouts (= this generation's evaluation of the current center)
        res = rollouts(args.episodes, f"g{gen}", with_demo=demo is not None, record=True, task_list=gen_tasks)
        ok = [(r, why) for r, why in res if r.ok and r.calls]
        ep_task = [r.task for r, _ in ok]
        success = float(np.mean([r.score > 0.99 for r, _ in ok])) if ok else 0.0
        R = np.array([0.0 if args.strict_reply and "reply_target=0" in (why or "") else partial_credit(why, r.score)
                      for r, why in ok])
        steps, ep, tt = [], [], []
        for e, (r, _) in enumerate(ok):
            for k, (m, resp) in enumerate(r.calls):
                if isinstance(resp, str) and resp:
                    steps.append((m, resp))
                    ep.append(e)
                    tt.append(k)
        ep, tt = np.array(ep), np.array(tt)
        T = np.array([max(1, len(r.calls)) for r, _ in ok])
        hashes = []
        for m, _ in steps:
            im = last_screenshot(m)
            hashes.append(dhash_image(im) if im is not None else None)
        groups = anchor_groups(hashes, args.hash_thr)
        if len(gen_tasks) > 1:  # split every anchor group by task
            keys = {}
            groups = np.array([-1 if g < 0 else keys.setdefault((ep_task[e], g), len(keys))
                               for g, e in zip(groups, ep)], dtype=int)
        if args.baseline_window:
            A = (args.gamma ** (T[ep] - 1 - tt) * (R[ep] - np.mean(past_R))) if past_R and len(ep) else np.zeros(len(ep))
        else:
            A = anchor_advantages(ep, tt, T, R, groups, args.gamma)
        keep = np.where(np.abs(A) > 1e-9)[0]
        n_ref = 0
        if distill:
            refs = np.array([bool(demo_ref.search(steps[i][1].split("</thinking>")[0])) for i in keep], dtype=bool)
            n_ref = int(refs.sum())
            keep = keep[~refs]
        t_roll = time.time() - t0
        mal = np.array([malformed(resp) for _, resp in steps], dtype=bool)
        ep_bad = [[int(mal[ep == e].sum()), int((ep == e).sum())] for e in range(len(ok))]
        bad = float(mal.mean()) if steps else 0.0
        if args.guard_window:
            past_bad.extend(ep_bad)
            bad = sum(b for b, _ in past_bad) / max(1, sum(n for _, n in past_bad))
        if base_bad is None:
            base_bad = bad
        if args.guard and last is not None and bad > max(2 * base_bad, base_bad + 0.02):
            # the last update broke the output format: undo it exactly (updates are linear), halve the step, re-roll
            neg = [-c for c in last[1]]
            for s in servers:
                s.update(last[0], neg)
            kappa /= 2
            rec = {"kind": "gen", "gen": gen, "tasks": gen_tasks, "revert": True, "seeds": last[0], "coeffs": neg, "kappa_next": kappa,
                   "success": success, "n": len(ok), "malformed_rate": bad, "budget": pool.budget(),
                   "time": time.time() - t0}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"gen {gen}: GUARD malformed {bad:.3f} > base {base_bad:.3f}; reverted, kappa -> {kappa}", flush=True)
            last, buffer = None, []
            past_bad.clear()
            continue

        # 2. member fitness by teacher forcing on the steps that carry advantage
        seeds = [rng.randrange(1 << 31) for _ in range(args.pairs)]
        fitness = np.zeros(N)
        gap = None
        if len(keep) and (args.baseline_window or R.std() > 0):
            sel = [(strip_demo(steps[i][0]) if distill else steps[i][0], steps[i][1]) for i in keep]
            if distill:
                assert all(len(m) == len(steps[i][0]) - 1 for (m, _), i in zip(sel, keep)), "demo message not found"
            a_sel = A[keep]
            with ThreadPoolExecutor(args.concurrency * S) as ex:
                starts = list(ex.map(lambda k: _prompt_len(servers[k % S].url, sel[k][0]), range(len(sel))))
            n_fresh = len(sel)
            if args.replay_gens and not distill:
                cur = [(steps[i][0], steps[i][1], starts[k], float(A[i])) for k, i in enumerate(keep)
                       if A[i] > 0 and ok[ep[i]][0].score > 0.99]
                old = [x for g in buffer for x in g]
                sel = sel + [(m, resp) for m, resp, _, _ in old]
                starts = starts + [st for _, _, st, _ in old]
                a_sel = np.concatenate([A[keep], np.array([a for *_, a in old])]) if old else A[keep]
                buffer = (buffer + [cur])[-args.replay_gens:]
            if distill:  # demo gap at the (unperturbed) center on the positively-weighted steps
                pos = np.where(a_sel > 0)[0]
                full = [steps[i] for i in keep[pos]]
                with ThreadPoolExecutor(args.concurrency * S) as ex:
                    st_full = list(ex.map(lambda k: _prompt_len(servers[k % S].url, full[k][0]), range(len(full))))
                    lp_demo = list(ex.map(lambda k: _resp_logp(servers[k % S].url, full[k][0], full[k][1], st_full[k]),
                                          range(len(full))))
                    lp_none = list(ex.map(lambda k: _resp_logp(servers[k % S].url, sel[pos[k]][0], sel[pos[k]][1],
                                                               starts[pos[k]]), range(len(full))))
                gap = float(np.mean(np.array(lp_demo) - np.array(lp_none))) if len(full) else None

            def member_J(si: int, sd: int, sign: float) -> float:
                srv = servers[si]
                srv.perturb(sd, sign * args.sigma)
                try:
                    with ThreadPoolExecutor(args.concurrency) as ex:
                        lp = np.array(list(ex.map(lambda k: _resp_logp(srv.url, sel[k][0], sel[k][1], starts[k]),
                                                  range(len(sel)))))
                finally:
                    srv.restore()
                return float(np.mean(a_sel * lp))

            jobs = [(i, sd, sign) for i, sd in enumerate(seeds) for sign in (1.0, -1.0)]
            q = list(range(len(jobs)))
            lock = threading.Lock()

            def worker(si):
                while True:
                    with lock:
                        if not q:
                            return
                        j = q.pop(0)
                    i, sd, sign = jobs[j]
                    fitness[2 * i + (0 if sign > 0 else 1)] = member_J(si, sd, sign)

            with ThreadPoolExecutor(S) as ex:
                list(ex.map(worker, range(S)))
            z = (fitness - fitness.mean()) / (fitness.std() + 1e-12)
            coeffs = [float(alpha / N * (z[2 * i] - z[2 * i + 1])) for i in range(args.pairs)]
        else:  # no advantage signal this generation (e.g. all episodes equal): zero update
            coeffs = [0.0] * args.pairs
        for s in servers:
            s.update(seeds, coeffs)
        last = (seeds, coeffs)
        rec_baseline = float(np.mean(past_R)) if args.baseline_window and past_R else None
        past_R.extend(R.tolist())

        rec = {"kind": "gen", "gen": gen, "tasks": gen_tasks, "ep_tasks": ep_task, "success": success, "n": len(ok), "errors": len(res) - len(ok),
               "malformed_rate": bad, "kappa": kappa, "kappa_next": kappa,
               "replayed_steps": int(len(a_sel) - n_fresh) if len(keep) and (args.baseline_window or R.std() > 0) else 0,
               "baseline": rec_baseline, "ep_bad": ep_bad,
               "partial_mean": float(R.mean()) if len(R) else None, "steps": len(steps), "scored_steps": int(len(keep)),
               "demo_ref_dropped": n_ref, "demo_gap": gap,
               "anchor_groups": int(groups.max() + 1) if len(groups) else 0, "seeds": seeds, "coeffs": coeffs,
               "fitness": fitness.tolist(), "pair_diff_abs": float(np.mean(np.abs(fitness[0::2] - fitness[1::2]))),
               "ep_scores": [r.score for r, _ in ok], "ep_partial": R.tolist(), "ep_steps": [r.steps for r, _ in ok],
               "t_rollout": t_roll, "budget": pool.budget(), "time": time.time() - t0}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"gen {gen}: center success {success} ({len(ok)} eps) partial {rec['partial_mean']} "
              f"scored {len(keep)}/{len(steps)} steps |pairdiff| {rec['pair_diff_abs']:.4f} gap {gap} "
              f"rollout {t_roll:.0f}s total {rec['time']:.0f}s", flush=True)

        if demo is not None and args.eval_no_demo_every and gen % args.eval_no_demo_every == 0:
            t1 = time.time()
            ev = rollouts(args.eval_episodes, f"eval_nodemo_g{gen}", with_demo=False, record=False, task_list=tasks,
                          kind="eval")
            okv = [(r, w) for r, w in ev if r.ok]
            rec_e = {"kind": "eval_no_demo", "gen": gen,
                     "success": float(np.mean([r.score > 0.99 for r, _ in okv])) if okv else None,
                     "partial_mean": float(np.mean([partial_credit(w, r.score) for r, w in okv])) if okv else None,
                     "n": len(okv), "errors": len(ev) - len(okv), "time": time.time() - t1}
            log.write(json.dumps(rec_e) + "\n")
            log.flush()
            print(f"eval no-demo gen {gen}: success {rec_e['success']} over {rec_e['n']}", flush=True)

    # generation k's rollouts measure the center BEFORE update k: evaluate the final center once more
    for with_demo in ([True, False] if demo is not None else [False]):
        ev = rollouts(args.eval_episodes, f"final_{'demo' if with_demo else 'nodemo'}", with_demo=with_demo, record=False,
                      task_list=tasks, kind="eval")
        okv = [(r, w) for r, w in ev if r.ok]
        rec_f = {"kind": "final_eval", "with_demo": with_demo,
                 "success": float(np.mean([r.score > 0.99 for r, _ in okv])) if okv else None,
                 "partial_mean": float(np.mean([partial_credit(w, r.score) for r, w in okv])) if okv else None,
                 "n": len(okv), "errors": len(ev) - len(okv), "budget": pool.budget()}
        log.write(json.dumps(rec_f) + "\n")
        log.flush()
        print(f"final eval (demo={with_demo}): success {rec_f['success']} over {rec_f['n']}", flush=True)


if __name__ == "__main__":
    main()
