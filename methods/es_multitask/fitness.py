"""Model-level fitness aggregation for multi-task ES.

R is a (members x tasks) matrix of per-task mean rewards. Every aggregator returns one scalar fitness per member;
the ES update then z-scores these over the population.

- mean:         mean raw reward over tasks (what plain multi-task ES / SEAgent "General RL" optimises).
- ztask_mean:   z-score each task over the population first, then average (balances task scales).
- ztask_min:    z-score each task, then take the worst task per member (worst-case, relative to the population).
- ztask_softmin: smooth version of ztask_min, -tau * log mean exp(-z / tau).

Tasks whose rewards have no variance over the population carry no information and are dropped from the z-based
aggregators (otherwise their all-zero column caps every member's min at 0).
"""
from __future__ import annotations

import numpy as np

AGGREGATORS = ("mean", "ztask_mean", "ztask_min", "ztask_softmin")


def task_z(R: np.ndarray) -> np.ndarray:
    """Per-task z-scores over members; columns with zero variance are removed."""
    R = np.asarray(R, dtype=float)
    sd = R.std(axis=0)
    keep = sd > 0
    return (R[:, keep] - R[:, keep].mean(axis=0)) / sd[keep]


def aggregate(R, how: str = "mean", tau: float = 1.0) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    if how == "mean":
        return R.mean(axis=1)
    Z = task_z(R)
    if Z.shape[1] == 0:  # no task has variance: no signal
        return np.zeros(R.shape[0])
    if how == "ztask_mean":
        return Z.mean(axis=1)
    if how == "ztask_min":
        return Z.min(axis=1)
    if how == "ztask_softmin":
        m = (-Z / tau).max(axis=1, keepdims=True)
        return -tau * (m[:, 0] + np.log(np.exp(-Z / tau - m).mean(axis=1)))
    raise ValueError(f"unknown aggregator {how!r}; choose from {AGGREGATORS}")


def es_coeffs(f, alpha: float) -> list:
    """Antithetic ES coefficients from fitness ordered (+eps_0, -eps_0, +eps_1, -eps_1, ...)."""
    f = np.asarray(f, dtype=float)
    N = len(f)
    if f.std() == 0:
        return [0.0] * (N // 2)
    z = (f - f.mean()) / (f.std() + 1e-8)
    return [float(alpha / N * (z[2 * i] - z[2 * i + 1])) for i in range(N // 2)]
