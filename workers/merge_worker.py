"""fura_worker plus data-free merging of several FuRA-S ES runs that share the base model.

Each run is given as its logged (seeds, coeffs) list. Its FuRA-S residual is theta_i = sum_k c_ik D z_k, with z_k the
per-seed noise of param_es_worker, so the task vector of every weight is Delta W_i = sum_blk U diag(theta_i) Vh.

  pes_merge_prepare(runs)                 replays every run into its own theta (server must be pes_init-ed, fura_s_paper)
  pes_merge_load(paths)                   instead reads each run's theta from a BP checkpoint (methods/bp.py c_s<step>.pt)
  pes_merge_apply(method, opts, lo, hi)   merges weights lo..hi-1 and writes them into the model
  pes_merge_analyze(lo, hi)               Gram matrices and the spectral share of each Delta W (ISO's spectral inheritance)
  pes_merge_reset()                       back to the base weights (theta = 0)

Methods (the math is mwt.merge_tensor's; theta-space ones keep FuRA-S's frozen frames, iso_dense works on the reconstructed
matrices):
  ta        theta = sum_i lam_i theta_i                       opts: lam (list, one per run)
  ties      TIES-Merging on theta, per weight tensor         opts: density (top-k kept per run), lam (scalar)
  iso_dense ISO-Merger (ISO paper, App. E) on W0 + Delta W_i: base spectrum kept, sign-aligned frame displacements
            projected to the Stiefel tangent space, trailing modes masked, unit-retention coefficients, polar retraction.
            Per projection (q, k, v, gate, up separately; o_proj and down_proj whole).  opts: keep (0.9), cmax (1.5)
Apply calls are chunked by weight index so that no single collective_rpc runs long.
"""
from __future__ import annotations

import re
from typing import Dict, Sequence

import torch

import fura_worker as fw
from mwt.fura import HF_FUSED
from mwt.merge_tensor import iso_matrix, ta_tensor, ties_tensor


class WorkerExtension(fw.WorkerExtension):
    @torch.no_grad()
    def pes_merge_prepare(self, runs: Sequence[Sequence[Sequence]]) -> dict:
        """runs: one [seeds, coeffs] per run (flattened over generations)."""
        self._mth = [{w.name: {k: torch.zeros_like(v) for k, v in w.theta.items()} for w in self._pes} for _ in runs]
        seeds = sorted({int(s) for sd, _ in runs for s in sd})
        coef = [dict() for _ in runs]
        for i, (sd, cf) in enumerate(runs):
            for s, c in zip(sd, cf):
                coef[i][int(s)] = coef[i].get(int(s), 0.0) + float(c)
        for w in self._pes:
            for s in seeds:
                cs = [cd.get(s, 0.0) for cd in coef]
                if not any(cs):
                    continue
                eps = w.noise(s)
                for i, c in enumerate(cs):
                    if c:
                        for k, e in eps.items():
                            self._mth[i][w.name][k].add_(e, alpha=c)
        torch.cuda.empty_cache()
        return {"runs": len(runs), "seeds": len(seeds), "weights": len(self._pes)}

    def pes_merge_count(self) -> int:
        return len(self._pes)

    @torch.no_grad()
    def pes_merge_load(self, paths: Sequence[str]) -> dict:
        """paths: one methods/bp.py checkpoint per run, {HF module name: c (n_blk, r)}; c is the residual on the same
        block singular values (same blocks, SVD of the same bf16 weights), so it is used as theta directly."""
        self._mth = []
        for path in paths:
            ck = torch.load(path, map_location="cpu")
            by = {}
            for k, v in ck.items():
                m = re.search(r"layers\.(\d+)\.(self_attn|mlp)\.(\w+)$", k)
                by[(int(m.group(1)), m.group(3))] = v
            th = {}
            for w in self._pes:
                m = re.search(r"layers\.(\d+)\.(self_attn|mlp)\.(\w+)\.weight$", w.name)
                layer, fused = int(m.group(1)), m.group(3)
                th[w.name] = {}
                for (r0, r1, n_blk, b, u, vh, key), hf in zip(w.segs, HF_FUSED[fused]):
                    c = by.pop((layer, hf)).to(w.theta[key].device, w.theta[key].dtype)
                    assert c.shape == w.theta[key].shape, (w.name, hf, c.shape, w.theta[key].shape)
                    th[w.name][key] = c
            assert not by, f"unmatched modules in {path}: {list(by)[:4]}"
            self._mth.append(th)
        return {"runs": len(self._mth), "weights": len(self._pes)}

    @torch.no_grad()
    def pes_merge_peek(self, idx: int) -> dict:
        """Name and per-segment (sum, sum of squares) of the current weight idx (layout checks)."""
        w = self._pes[idx]
        x = w.p.data.float()
        return {"name": w.name, "segs": [[float(x[r0:r1].sum()), float(x[r0:r1].pow(2).sum())] for r0, r1, *_ in w.segs]}

    @torch.no_grad()
    def pes_merge_reset(self) -> None:
        for w in self._pes:
            for k in w.theta:
                w.theta[k].zero_()
        self.pes_restore()

    def _dws(self, w, r0, r1):
        return [w.phi(th[w.name])[r0:r1] for th in self._mth]

    @torch.no_grad()
    def pes_merge_apply(self, method: str, opts: dict, lo: int = 0, hi: int = 10 ** 9) -> dict:
        out: Dict[str, list] = {"coef": [], "dw2": [], "n": len(self._pes[lo:hi])}
        for w in self._pes[lo:hi]:
            ths = [th[w.name] for th in self._mth]
            if method == "ta":
                w.theta = {k: ta_tensor(torch.stack([t[k] for t in ths]), opts["lam"]) for k in w.theta}
                w.render(w.theta)
            elif method == "ties":
                w.theta = {k: ties_tensor(torch.stack([x[k] for x in ths]), opts["density"], opts.get("lam", 1.0))
                           for k in w.theta}
                w.render(w.theta)
            elif method == "iso_dense":
                w0 = w.w0.float()
                new = w0.clone()
                dt = torch.float64 if opts.get("fp64", True) else torch.float32
                use = opts.get("runs", list(range(len(self._mth))))
                for r0, r1, *_ in w.segs:
                    dws = [d.to(dt) for i, d in enumerate(self._dws(w, r0, r1)) if i in use]
                    wm, c, dw2 = iso_matrix(w0[r0:r1].to(dt), dws, opts.get("keep", 0.9), opts.get("cmax", 1.5))
                    new[r0:r1] = wm.float()
                    out["coef"].append(c.tolist())
                    out["dw2"].append(dw2)
                    # distance to the task-arithmetic sum W0 + sum_i Delta W_i, and that sum's own size
                    ta = sum(dws)
                    out.setdefault("err2", []).append(float((wm - w0[r0:r1].to(dt) - ta).pow(2).sum()))
                    out.setdefault("ta2", []).append(float(ta.pow(2).sum()))
                w.p.data.copy_(new.to(w.p.dtype))
            else:
                raise ValueError(method)
        torch.cuda.empty_cache()
        return out

    @torch.no_grad()
    def pes_merge_analyze(self, lo: int = 0, hi: int = 10 ** 9) -> dict:
        """Per run: Frobenius^2 of Delta W, the part on the base singular pairs (sum_k (u_k^T dW v_k)^2), and the theta
        Gram matrix (equal to the Delta W Gram: the frames of each block are orthonormal)."""
        n = len(self._mth)
        gram = torch.zeros(n, n, dtype=torch.float64)
        fro2 = [0.0] * n
        spec2 = [0.0] * n
        for w in self._pes[lo:hi]:
            ths = [torch.cat([th[w.name][k].flatten() for k in sorted(th[w.name])]).double() for th in self._mth]
            m = torch.stack(ths)
            gram += (m @ m.T).cpu()
            w0 = w.w0.float()
            for r0, r1, *_ in w.segs:
                u0, _, v0h = torch.linalg.svd(w0[r0:r1].double(), full_matrices=False)
                for i, dw in enumerate(self._dws(w, r0, r1)):
                    dw = dw.double()
                    fro2[i] += float(dw.pow(2).sum())
                    spec2[i] += float(((u0.T @ dw) * v0h).sum(1).pow(2).sum())
        torch.cuda.empty_cache()
        return {"gram": gram.tolist(), "fro2": fro2, "spec2": spec2}
