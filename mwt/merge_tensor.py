"""Data-free merges of FuRA-S task vectors that share a base model (torch; used inside the vLLM merge worker).

theta = one run's FuRA-S residual c for one weight segment, stacked over runs on dim 0:
  ta_tensor     task arithmetic, sum_i lam_i theta_i
  ties_tensor   TIES-Merging (Yadav et al. 2023), per tensor: keep each run's top-``density`` entries by magnitude,
                elect the sign of the summed kept values, average the kept values that agree with it (disjoint mean)
  iso_matrix    ISO-Merger (ISO paper, App. E) on reconstructed matrices W0 + Delta W_i: base spectrum kept,
                sign-aligned frame displacements projected to the Stiefel tangent space, trailing modes masked,
                unit-retention coefficients, polar retraction
The torch-free merges (whole-run coefficients, shared-seed ES coefficient vectors) are in mwt.merge.
"""
from __future__ import annotations

from typing import List, Sequence  # noqa: F401

import torch


def ta_tensor(t: torch.Tensor, lam: Sequence[float]) -> torch.Tensor:
    return sum(l * x for l, x in zip(lam, t))


def ties_tensor(t: torch.Tensor, density: float, lam: float = 1.0) -> torch.Tensor:
    """t: (n_runs, ...) stacked task vectors of one tensor."""
    flat = t.abs().flatten(1)
    kk = max(1, int(round(density * flat.shape[1])))
    thr = flat.kthvalue(flat.shape[1] - kk + 1, dim=1).values.view(-1, *[1] * (t.ndim - 1))
    t = torch.where(t.abs() >= thr, t, torch.zeros_like(t))
    sign = torch.sign(t.sum(0))
    agree = (torch.sign(t) == sign) & (t != 0)
    n = agree.sum(0).clamp(min=1)
    return lam * (t * agree).sum(0) / n


def polar(x: torch.Tensor) -> torch.Tensor:
    p, _, qh = torch.linalg.svd(x, full_matrices=False)
    return p @ qh


def tangent(u0: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Projection of d onto the tangent space of the Stiefel manifold at u0."""
    s = u0.T @ d
    return d - u0 @ (0.5 * (s + s.T))


def iso_matrix(w0: torch.Tensor, dws: List[torch.Tensor], keep: float = 0.9, cmax: float = 1.5):
    """ISO-Merger for one matrix; returns (W*, coefficients, ||W* - W0||_F^2)."""
    u0, s0, v0h = torch.linalg.svd(w0, full_matrices=False)
    v0 = v0h.T
    q = s0.numel()
    k = int(round(keep * q))
    xu, xv, g = [], [], []
    for dw in dws:
        ui, _, vih = torch.linalg.svd(w0 + dw, full_matrices=False)
        vi = vih.T
        sg = torch.sign((u0 * ui).sum(0))
        sg[sg == 0] = 1
        ui, vi = ui * sg, vi * sg
        eu, ev = tangent(u0, ui - u0), tangent(v0, vi - v0)
        eu[:, k:] = 0
        ev[:, k:] = 0
        xu.append(eu)
        xv.append(ev)
        g.append((eu * s0) @ v0.T + (u0 * s0) @ ev.T)
    gm = torch.stack([x.flatten() for x in g])
    gram = gm @ gm.T
    nz = torch.diagonal(gram) > 0
    c = torch.zeros(len(dws), dtype=w0.dtype, device=w0.device)
    if nz.any():
        sub = gram[nz][:, nz]
        c[nz] = torch.linalg.solve(sub + 1e-12 * torch.eye(int(nz.sum()), dtype=w0.dtype, device=w0.device),
                                   torch.diagonal(sub)).clamp(0, cmax)
    eu = tangent(u0, sum(ci * x for ci, x in zip(c, xu)))
    ev = tangent(v0, sum(ci * x for ci, x in zip(c, xv)))
    w = (polar(u0 + eu) * s0) @ polar(v0 + ev).T
    return w, c, float((w - w0).pow(2).sum())
