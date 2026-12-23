"""Torch-free merges, used by the merge driver (methods/merge.py, MobileWorld venv); the tensor merges are in
mwt.merge_tensor.

  unit_retention  the coefficients c solving (Gram + eps I) c = diag(Gram), clipped to [0, cmax] (ISO's retention
                  rule applied to whole task vectors; ``iso_c``)
  seed_ties / seed_drop  for ES runs that share their seed sequence, so that each run is a vector of per-seed
                  coefficients: sign election per seed with disjoint mean (or sum), or dropping seeds whose runs
                  disagree in sign
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np


def unit_retention(gram, cmax: float = 1.5) -> List[float]:
    """c with (Gram + 1e-12 I) c = diag(Gram), clipped to [0, cmax]; runs with a zero diagonal get c = 0."""
    g = np.asarray(gram, dtype=np.float64)
    c = np.zeros(g.shape[0])
    nz = np.diagonal(g) > 0
    if nz.any():
        sub = g[np.ix_(nz, nz)]
        c[nz] = np.linalg.solve(sub + 1e-12 * np.eye(int(nz.sum())), np.diagonal(sub))
    return np.clip(c, 0, cmax).tolist()


def seed_ties(cols: Sequence[Sequence[float]], lam: float = 1.0, mean: bool = True) -> List[float]:
    """cols[k] = the runs' coefficients of seed k. Elect the sign of the summed coefficient, keep the agreeing runs,
    and take their mean (or sum)."""
    co = []
    for col in cols:
        tot = sum(col)
        keep = [c for c in col if c != 0 and (c > 0) == (tot > 0)]
        co.append(lam * (sum(keep) / len(keep) if keep and mean else sum(keep)))
    return co


def seed_drop(cols: Sequence[Sequence[float]]) -> List[float]:
    """Sum the runs' coefficients of each seed, except seeds on which the runs disagree in sign (dropped)."""
    return [sum(col) if not (any(c > 0 for c in col) and any(c < 0 for c in col)) else 0.0 for col in cols]
