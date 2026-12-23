"""GRPO on MobileWorld = methods/bp.py + the KL penalty of standard GRPO (DeepSeekMath).

Changes vs bp.py (everything else identical): loss += beta * mean_tokens k3-KL(pi || pi_ref), pi_ref = the base
model (FuRA-S t = 0, computed in the same forward code with the delta switched off); --kl-beta (default 0.04);
per-step "kl" in history.jsonl. One on-policy update per batch, so the PPO ratio is 1 and clipping is inactive.
Only --param fura is supported. KL is applied on the samples that enter the loss (episodes with A != 0).

Original bp.py docstring:
Policy-gradient BP baseline on a MobileWorld task family: full language model or FuRA-S singular values.

Per step: --rollouts episodes of the current policy at --temperature (rollout_batch.py on vLLM servers), drawn as
--tasks-per-step train instances x (rollouts / tasks-per-step) episodes each. Reward = checker partial credit (= 1 on
success), the ES fitness of es_family.py. GRPO advantage per instance group, A = (r - mean) / (std + 1e-6), the same
for every step of an episode; groups with no reward variance give no signal. One optimizer step on
loss = -mean_samples A * mean_tokens log pi(response | prompt) over all LLM calls of the episodes with A != 0 (on-policy,
so no ratio / clipping). Then the new weights are written to /dev/shm and loaded by every server (bp_load_weights).

--param full: every parameter of the language-model layers (vision tower, embeddings, lm_head frozen), fp32 master
weights + AdamW, bf16 autocast. --param fura: FuRA-S with the paper's layout (as workers/fura_worker: q/k/v/gate/up/down
blocked by closest_factor_pair(in), o_proj per head), W = W0 + sum_blocks U diag(|S0| t) Vh with only t trained (t0 = 0),
Adam on t, i.e. a relative change of each block singular value, the coordinates ES perturbs.

Evaluation (step 0 unless --skip-eval0, every --eval-every, last): --eval-reps episodes per test instance and
--train-eval-reps per train instance at each of --eval-temperature (comma list, e.g. "0.7,0"). With --param fura the
trained residual c = |S0| t of every projection (HF module name -> (n_blk, r)) is saved to <out>/c_s<step>.pt at each
evaluation (workers/merge_worker.pes_merge_load reads it). Runs in the fura venv (torch + transformers); rollouts run in
the MobileWorld venv (rollout_batch.py). The FuRA-S layout is mwt.fura's, the same as the vLLM worker's.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "methods"  # rollout_batch.py lives there
sys.path[:0] = [str(REPO), str(REPO / "workers")]
from mwt.fura import TARGETS, block_delta, block_layout, block_svd  # noqa: E402
from mwt.paths import MW_PY  # noqa: E402


class FuraLinear(torch.nn.Module):
    """W = W0 + sum_blocks U diag(|S0| t) Vh over input blocks (n_blk, b); only t is trained."""

    def __init__(self, lin: torch.nn.Linear, n_blk: int, b: int):
        super().__init__()
        w = lin.weight.data
        out_f, in_f = w.shape
        assert n_blk * b == in_f
        u, s, vh = block_svd(w, n_blk, b)
        self.register_buffer("w0", w.clone(), persistent=False)
        self.register_buffer("u", u, persistent=False)
        self.register_buffer("vh", vh, persistent=False)
        self.register_buffer("scale", s.abs(), persistent=False)
        self.t = torch.nn.Parameter(torch.zeros_like(s))
        self.bias = lin.bias
        self.shape = (out_f, in_f)

    def delta(self) -> torch.Tensor:
        return block_delta(self.u, self.scale * self.t, self.vh)  # c = |S0| t, (n_blk, r)

    def weight_now(self) -> torch.Tensor:
        return (self.w0.float() + self.delta()).to(self.w0.dtype)

    ref_mode = False  # class-wide switch: True -> base weights W0 (reference policy for the KL term)

    def forward(self, x):
        if FuraLinear.ref_mode:
            return F.linear(x, self.w0, self.bias)
        return F.linear(x, (self.w0.float() + self.delta()).to(x.dtype), self.bias)


def install_fura(model) -> list:
    lm = model.model.language_model
    head_dim = model.config.text_config.head_dim
    mods = []
    for layer in lm.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name in TARGETS:
                lin = getattr(parent, name, None)
                if not isinstance(lin, torch.nn.Linear):
                    continue
                in_f = lin.in_features
                n_blk, b = block_layout(name, in_f, head_dim)
                fl = FuraLinear(lin, n_blk, b)
                setattr(parent, name, fl)
                mods.append((parent, name, fl))
    return mods


def grad_diag(gr: dict) -> dict:
    """gr: (task, positive A) -> gradient of that group's share of the step loss. Returns norms and cosines."""
    def cos(a, b):
        return float(a @ b / (a.norm() * b.norm() + 1e-30))
    tasks = sorted({t for t, _ in gr})
    zero = next(iter(gr.values())) * 0
    per = {t: gr.get((t, True), zero) + gr.get((t, False), zero) for t in tasks}
    tot = sum(per.values())
    return {"tasks": tasks,
            "norm": {t: float(per[t].norm()) for t in tasks},
            "norm_pos": {t: float(gr.get((t, True), zero).norm()) for t in tasks},
            "norm_neg": {t: float(gr.get((t, False), zero).norm()) for t in tasks},
            "cos_pos_neg": {t: cos(gr[(t, True)], gr[(t, False)]) if (t, True) in gr and (t, False) in gr else None
                            for t in tasks},
            "cos_total": {t: cos(per[t], tot) for t in tasks},
            "cos": [[cos(per[a], per[b]) for b in tasks] for a in tasks],
            "norm_total": float(tot.norm())}


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--param", choices=["full", "fura"], required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--steps", type=int, default=15)
    p.add_argument("--rollouts", type=int, default=32)
    p.add_argument("--tasks-per-step", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--train-tasks", required=True)
    p.add_argument("--test-tasks", required=True)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-reps", type=int, default=2)
    p.add_argument("--train-eval-reps", type=int, default=1)
    p.add_argument("--eval-temperature", default="0.7", help="comma list; one evaluation per temperature")
    p.add_argument("--skip-eval0", action="store_true")
    p.add_argument("--servers", required=True)
    p.add_argument("--envs", required=True)
    p.add_argument("--max-step", type=int, default=30)
    p.add_argument("--demo-file", default=None)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--abort-if-base-success", type=float, default=None,
                   help="stop after the step-0 eval if test success at the first --eval-temperature is >= this")
    p.add_argument("--save-every", type=int, default=0, help="also save c_s<step>.pt every this many steps (fura)")
    p.add_argument("--stop-success", type=float, default=None,
                   help="stop after an eval whose test success at the first --eval-temperature is >= this")
    p.add_argument("--stop-eval-train", type=float, default=None,
                   help="also evaluate after any step whose training success is >= this (to check --stop-success)")
    p.add_argument("--abort-no-signal", type=int, default=0,
                   help="stop after this many steps if none of them had a sample with nonzero advantage (0 = off)")
    p.add_argument("--kl-beta", type=float, default=0.04, help="GRPO KL(pi || base) coefficient (k3 estimator)")
    p.add_argument("--kl-clip", type=float, default=10.0,
                   help="per-token upper cap on k3 KL (0 = off; avoids single-token exp spikes)")
    p.add_argument("--adv-norm", choices=["std", "none"], default="std",
                   help="std: A = (r - mean) / std (GRPO); none: A = r - mean (Dr. GRPO)")
    p.add_argument("--loss-norm", choices=["call", "episode"], default="episode",
                   help="episode (default): mean over calls within an episode, then over episodes (removes the "
                        "3-5x negative length bias of 30-step failures vs short successes); call: legacy bp.py")
    p.add_argument("--grad-diag", action="store_true",
                   help="log per-task (and per advantage sign) gradients of the step loss: norms, cosines (no effect "
                        "on the update)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> None:
    args = parse()
    assert args.param == "fura", "the reference policy (KL) is implemented for --param fura"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train, test = args.train_tasks.split(","), args.test_tasks.split(",")
    servers = args.servers.split(",")
    rng = random.Random(args.seed + 1)
    dev = torch.device("cuda")
    log = open(out / "history.jsonl", "a")

    processor = AutoProcessor.from_pretrained(args.model)
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16,
                                                            attn_implementation="sdpa").to(dev)
    model.requires_grad_(False)
    model.config.use_cache = False
    if args.param == "full":
        trainable = [(n, p) for n, p in model.named_parameters() if ".language_model.layers." in n]
        masters = []
        for n, p in trainable:  # fp32 master weights; the bf16 copy in the model is refreshed after every step
            p.data = p.data.float()
            p.requires_grad_(True)
            masters.append(p)
        opt = torch.optim.AdamW(masters, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999))
        n_train = sum(p.numel() for p in masters)
    else:
        fmods = install_fura(model)
        params = [fl.t for _, _, fl in fmods]
        for t in params:
            t.requires_grad_(True)
        opt = torch.optim.Adam(params, lr=args.lr, betas=(0.9, 0.999))
        n_train = sum(t.numel() for t in params)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    torch.cuda.empty_cache()
    json.dump({**vars(args), "trainable_params": n_train}, open(out / "meta.json", "w"), indent=1)
    print(f"{args.param}: {n_train:,} trainable parameters", flush=True)
    tok = processor.tokenizer
    im_start, im_end = tok.convert_tokens_to_ids("<|im_start|>"), tok.convert_tokens_to_ids("<|im_end|>")
    asst = tok.encode("assistant\n", add_special_tokens=False)

    def rollouts(jobs: list, tag: str, record: bool) -> Path:
        d = out / "rollouts" / tag
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        json.dump(jobs, open(d / "jobs.json", "w"))
        cmd = [MW_PY, str(HERE / "rollout_batch.py"), "--jobs", str(d / "jobs.json"), "--servers", args.servers,
               "--envs", args.envs, "--max-step", str(args.max_step), "--out", str(d)]
        if args.demo_file:
            cmd += ["--demo-file", args.demo_file]
        if record:
            cmd.append("--record")
        with open(d / "rollout.log", "w") as f:
            subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)
        return d

    used = {}  # rollout budget, as mwt.pool counts it

    def results(d: Path, kind: str) -> list:
        res = sorted((json.loads(l) for l in open(d / "results.jsonl")), key=lambda r: r["ep"])
        for k, v in (("episodes", len(res)), ("steps", sum(r["steps"] for r in res)),
                     ("errors", sum(not r["ok"] for r in res))):
            used[f"{kind}_{k}"] = used.get(f"{kind}_{k}", 0) + v
        return res

    def save_c(step: int) -> None:
        if args.param == "fura":
            torch.save({f"{pn}.{name}": (fl.scale * fl.t).detach().cpu() for pn, name, fl in fura_names},
                       out / f"c_s{step}.pt")

    def evaluate(step: int) -> list:
        save_c(step)
        return [evaluate_at(step, temp) for temp in map(float, args.eval_temperature.split(","))]

    def abort(reason: str, **kw) -> None:
        log.write(json.dumps({"kind": "abort", "reason": reason, **kw, "budget": dict(used)}) + "\n")
        log.flush()
        print(f"abort: {reason} {kw}", flush=True)

    def evaluate_at(step: int, temp: float) -> dict:
        t0 = time.time()
        jobs = [{"task": t, "temperature": temp, "tag": "test"} for t in test for _ in range(args.eval_reps)]
        jobs += [{"task": t, "temperature": temp, "tag": "train"}
                 for t in train for _ in range(args.train_eval_reps)]
        d = rollouts(jobs, f"eval_s{step}_t{temp:g}", record=False)
        res = results(d, "eval")
        rec = {"kind": "eval", "step": step, "temperature": temp, "time": time.time() - t0, "episodes": res,
               "budget": dict(used)}
        for split in ("test", "train"):
            rs = [r for r in res if r["tag"] == split and r["ok"]]
            rec[f"{split}_success"] = float(np.mean([r["success"] for r in rs])) if rs else None
            rec[f"{split}_partial"] = float(np.mean([r["partial"] for r in rs])) if rs else None
            rec[f"{split}_n"] = len(rs)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"eval step {step} T={temp:g}: test {rec['test_success']} ({rec['test_n']}) train {rec['train_success']} "
              f"({rec['train_n']}) {rec['time']:.0f}s", flush=True)
        return rec

    def build(messages: list, response: str, img_dir: Path):
        msgs = []
        for m in messages:
            c = m["content"]
            if isinstance(c, str):
                c = [{"type": "text", "text": c}]
            parts = []
            for part in c:
                if part.get("type") == "image_ref":
                    parts.append({"type": "image", "image": Image.open(img_dir / part["file"]).convert("RGB")})
                elif part.get("type") == "text":
                    parts.append({"type": "text", "text": part["text"]})
            msgs.append({"role": m["role"], "content": parts})
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": response}]})
        enc = processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False, return_dict=True,
                                            return_tensors="pt")
        ids = enc["input_ids"][0].tolist()
        # the response = tokens after the last "<|im_start|>assistant\n", up to and including its <|im_end|>
        start = max(i for i in range(len(ids) - len(asst)) if ids[i] == im_start and ids[i + 1:i + 1 + len(asst)] == asst)
        start += 1 + len(asst)
        end = ids.index(im_end, start) + 1
        return enc, start, end

    if args.param == "fura":  # module paths of the FuRA-S layers, for the weight sync
        names = {id(v): k for k, v in model.named_modules()}
        fura_names = [(names[id(parent)], name, fl) for parent, name, fl in fmods]

    def push_weights() -> float:
        """Write the current language-model weights (HF names, bf16) to /dev/shm and load them on every server."""
        t0 = time.time()
        with torch.no_grad():
            if args.param == "full":
                sd = {n: p.detach().to(torch.bfloat16).cpu() for n, p in trainable}
            else:
                sd = {f"{pn}.{name}.weight": fl.weight_now().cpu() for pn, name, fl in fura_names}
        path = f"/dev/shm/bp_{os.getpid()}.safetensors"
        save_file(sd, path)
        try:
            for u in servers:
                r = requests.post(f"{u}/collective_rpc", json={"method": "bp_load_weights", "args": [path]},
                                  timeout=600)
                r.raise_for_status()
        finally:
            os.remove(path)
        return time.time() - t0

    if not args.skip_eval0:
        base = evaluate(0)[0]["test_success"]
        if args.abort_if_base_success is not None and base is not None and base >= args.abort_if_base_success:
            return abort("base_solves", test_success=base)
    per = args.rollouts // args.tasks_per_step
    signal_steps = 0
    for step in range(1, args.steps + 1):
        t0 = time.time()
        tasks = rng.sample(train, args.tasks_per_step)
        jobs = [{"task": t, "temperature": args.temperature, "tag": "train"} for t in tasks for _ in range(per)]
        d = rollouts(jobs, f"s{step}", record=True)
        res = results(d, "train")
        t_roll = time.time() - t0
        adv = {}
        for t in tasks:
            g = [r for r in res if r["task"] == t and r["ok"]]
            rew = np.array([r["partial"] for r in g])
            scale = (rew.std() + 1e-6) if args.adv_norm == "std" else 1.0
            for r, a in zip(g, (rew - rew.mean()) / scale if len(g) > 1 and rew.std() > 0 else [0.0] * len(g)):
                adv[r["ep"]] = float(a)
        samples = []
        for ep, a in adv.items():
            if abs(a) < 1e-9 or not (d / "calls" / f"ep{ep}.json").exists():
                continue
            for c in json.load(open(d / "calls" / f"ep{ep}.json")):
                if isinstance(c["response"], str) and c["response"]:
                    samples.append((ep, a, c))
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_sum, n_tok, kl_sum = 0.0, 0, 0.0
        random.Random(step).shuffle(samples)
        task_of = {r["ep"]: r["task"] for r in res}
        n_calls = {}
        for ep, _, _ in samples:
            n_calls[ep] = n_calls.get(ep, 0) + 1
        if args.loss_norm == "call":
            weight = {ep: 1.0 / len(samples) for ep in n_calls}
        else:
            weight = {ep: 1.0 / (n_calls[ep] * len(n_calls)) for ep in n_calls}
        if args.grad_diag:  # group the backward passes by (task, sign of A); the summed gradient is unchanged
            samples.sort(key=lambda x: (task_of[x[0]], x[1] > 0))
        diag_grads, diag_prev, diag_key = {}, None, None

        def diag_snapshot(key) -> None:
            nonlocal diag_prev
            g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().flatten().float()
                           for p in params])
            if key is not None:
                diag_grads[key] = g - diag_prev if diag_prev is not None else g.clone()
            diag_prev = g
        for ep, a, c in samples:
            if args.grad_diag and (task_of[ep], a > 0) != diag_key:
                if diag_key is not None:
                    diag_snapshot(diag_key)
                diag_key = (task_of[ep], a > 0)
            enc, s0, s1 = build(c["messages"], c["response"], d / "calls" / f"ep{ep}")
            L = enc["input_ids"].shape[1]
            keep = L - s0 + 1  # logits at positions s0-1 .. L-1 predict tokens s0 .. L
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outp = model(**{k: v.to(dev) for k, v in enc.items()}, logits_to_keep=keep)
            logits = outp.logits[0, : s1 - s0].float()  # predictions for tokens s0 .. s1-1
            tgt = enc["input_ids"][0, s0:s1].to(dev)
            lp = torch.log_softmax(logits, -1).gather(1, tgt[:, None]).squeeze(1)
            loss = -a * lp.mean() * weight[ep]
            if args.kl_beta > 0:
                FuraLinear.ref_mode = True
                try:
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        ref = model(**{k: v.to(dev) for k, v in enc.items()}, logits_to_keep=keep).logits
                finally:
                    FuraLinear.ref_mode = False
                ref_lp = torch.log_softmax(ref[0, : s1 - s0].float(), -1).gather(1, tgt[:, None]).squeeze(1)
                dlp = (ref_lp - lp).clamp(-20.0, 20.0)  # not `d`: that is the rollout directory; clamp prevents exp overflow
                kl_tok = torch.exp(dlp) - dlp - 1  # k3 estimator of KL(pi || pi_ref), >= 0
                if args.kl_clip > 0:
                    kl_tok = kl_tok.clamp(max=args.kl_clip)
                kl = kl_tok.mean()
                loss = loss + args.kl_beta * kl * weight[ep]
                kl_sum += float(kl.detach())
            loss.backward()
            loss_sum += float(loss.detach()) * len(samples)
            n_tok += s1 - s0
        diag = None
        if args.grad_diag and diag_key is not None:
            diag_snapshot(diag_key)
            diag = grad_diag(diag_grads)
        gnorm = None
        if samples:
            ps = masters if args.param == "full" else params
            gnorm = float(torch.nn.utils.clip_grad_norm_(ps, args.max_grad_norm))
            opt.step()
        opt.zero_grad(set_to_none=True)
        model.eval()
        t_push = push_weights() if samples else 0.0
        if args.param == "full":
            drift = None
        else:
            with torch.no_grad():
                drift = float(torch.sqrt(sum((fl.scale * fl.t).pow(2).sum() for _, _, fl in fmods)
                                         / sum(fl.scale.pow(2).sum() for _, _, fl in fmods)))
        ok = [r for r in res if r["ok"]]
        rec = {"kind": "step", "step": step, "tasks": tasks, "success": float(np.mean([r["success"] for r in ok])),
               "partial": float(np.mean([r["partial"] for r in ok])), "n": len(ok), "errors": len(res) - len(ok),
               "samples": len(samples), "tokens": n_tok, "loss": loss_sum / max(1, len(samples)), "kl": kl_sum / max(1, len(samples)), "grad_norm": gnorm,
               "rel_drift_S": drift, "grad_diag": diag, "adv_norm": args.adv_norm, "loss_norm": args.loss_norm, "t_rollout": t_roll, "t_push": t_push, "budget": dict(used),
               "time": time.time() - t0,
               "episodes": [{k: r[k] for k in ("ep", "task", "success", "partial", "steps")} for r in res]}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"step {step} {tasks}: success {rec['success']:.3f} partial {rec['partial']:.3f} samples {len(samples)} "
              f"loss {rec['loss']:.4f} kl {rec['kl']:.5f} gnorm {gnorm} drift {drift} {rec['time']:.0f}s", flush=True)
        shutil.rmtree(d / "calls", ignore_errors=True)
        signal_steps += bool(samples)
        if args.abort_no_signal and step == args.abort_no_signal and signal_steps == 0:
            return abort("no_signal", steps=step)
        due = step % args.eval_every == 0 or step == args.steps or (
            args.stop_eval_train is not None and rec["success"] >= args.stop_eval_train)
        if not due:
            if args.save_every and step % args.save_every == 0:
                save_c(step)
            continue
        ev = evaluate(step)[0]["test_success"]
        if args.stop_success is not None and ev is not None and ev >= args.stop_success:
            return abort("solved", step=step, test_success=ev)


if __name__ == "__main__":
    main()
