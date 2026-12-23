"""Evaluate a saved FuRA-S GRPO checkpoint (c_s<step>.pt) on MobileWorld tasks (64 greedy episodes/task).

Uses the exact FuraLinear weight reconstruction from methods/grpo/grpo.py and pushes weights to running
vLLM ES servers via bp_load_weights, then runs MobileWorld eval.py at T=0.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import requests
import torch
from safetensors.torch import save_file
from transformers import Qwen3VLForConditionalGeneration

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "workers")]
from mwt.fura import TARGETS, block_delta, block_layout, block_svd  # noqa: E402
from mwt.paths import MODEL, MW_PY  # noqa: E402


def build_and_push(model_path: str, ckpt_path: str, servers: list[str], tmp_path: str) -> None:
    print(f"Loading base model {model_path} on CPU/CUDA to reconstruct {ckpt_path}...", flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cuda")
    c_dict = torch.load(ckpt_path, map_location="cuda", weights_only=True)
    lm = model.model.language_model
    head_dim = model.config.text_config.head_dim
    sd = {}
    matched = 0
    for li, layer in enumerate(lm.layers):
        for blk_name, parent in (("self_attn", layer.self_attn), ("mlp", layer.mlp)):
            for name in TARGETS:
                lin = getattr(parent, name, None)
                if not isinstance(lin, torch.nn.Linear):
                    continue
                hf_key = f"model.language_model.layers.{li}.{blk_name}.{name}"
                w0 = lin.weight.data
                if hf_key in c_dict:
                    n_blk, b = block_layout(name, lin.in_features, head_dim)
                    u, _, vh = block_svd(w0, n_blk, b)
                    c = c_dict[hf_key].float().to(w0.device)
                    w_new = (w0.float() + block_delta(u, c, vh)).to(w0.dtype)
                    sd[f"{hf_key}.weight"] = w_new.cpu()
                    matched += 1
    assert matched > 0, f"No keys matched! Sample ckpt keys: {list(c_dict.keys())[:5]}"
    print(f"Reconstructed {matched}/{len(c_dict)} adapted projections; saving to {tmp_path}", flush=True)
    save_file(sd, tmp_path)
    del model, c_dict, sd
    torch.cuda.empty_cache()

    for url in servers:
        r = requests.post(f"{url.rstrip('/')}/collective_rpc", json={"method": "bp_load_weights", "args": [tmp_path]}, timeout=300)
        r.raise_for_status()
        print(f"Pushed weights to {url}: {r.json()}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--reps", type=int, default=64)
    ap.add_argument("--servers", required=True)
    ap.add_argument("--envs", required=True)
    ap.add_argument("--max-step", type=int, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    servers = args.servers.split(",")
    tmp_path = f"/dev/shm/grpo_eval_{os.getpid()}.safetensors"
    try:
        build_and_push(args.model, args.ckpt, servers, tmp_path)
        jobs = [f"{t.replace('Task', '')}={t}:-:{args.reps}" for t in args.tasks.split(",")]
        cmd = [
            MW_PY, "-u", str(REPO / "methods" / "eval.py"),
            "--servers", args.servers, "--envs", args.envs,
            "--temperature", "0", "--max-step", str(args.max_step),
            "--out", str(out),
        ]
        for j in jobs:
            cmd += ["--job", j]
        subprocess.run(cmd, check=True)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


if __name__ == "__main__":
    main()
