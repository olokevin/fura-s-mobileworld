"""Rewards and step advantages for GUI-agent episodes.

partial_credit: the checker's partial credit (= 1 on success). malformed / action_bucket: MAI-UI response checks.
Step advantages: GiGPO-style anchor-state groups over screenshots.

Steps whose screenshots are near-identical (dHash Hamming distance <= thr of 256 bits) form an anchor group across
episodes. A_t = G_t - mean_group(G), G_t = gamma^(T-1-t) R_ep (discounted return-to-go of a terminal reward, e.g. the
checker's partial credit). Anchors seen in only one episode get A_t = 0: nothing to compare against.
"""
from __future__ import annotations

import base64
import io
import json
import re
from typing import List, Optional, Sequence

import numpy as np
from PIL import Image


def dhash_image(im: Image.Image, size: int = 16) -> np.ndarray:
    a = np.asarray(im.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def last_screenshot(messages: list) -> Optional[Image.Image]:
    """The current screenshot of an MAI-UI prompt: the last image_url in the messages."""
    for m in reversed(messages):
        c = m.get("content")
        if isinstance(c, list):
            for part in reversed(c):
                if part.get("type") == "image_url":
                    url = part["image_url"]["url"]
                    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    return None


def partial_credit(reason: str, score: float) -> float:
    m = re.search(r"partial=([0-9.]+)", reason or "")
    return float(m.group(1)) if m else float(score > 0.99)


def malformed(resp: str) -> bool:
    """An MAI-UI response whose <tool_call> is missing, not JSON, or lacks name/arguments (the agent can't execute it)."""
    m = re.search(r"<tool_call>(.*?)</tool_call>", resp or "", re.S)
    if not m:
        return True
    try:
        call = json.loads(m.group(1).strip())
    except json.JSONDecodeError:
        return True
    return not (isinstance(call, dict) and "name" in call and isinstance(call.get("arguments"), dict))


def action_bucket(a: dict, bin_px: int) -> str:
    """Coarse action identity: type plus click cell (bin_px pixels), scroll direction, or text / app / key."""
    t = a.get("action_type", "?")
    if "x" in a and "y" in a and t not in ("scroll", "swipe"):
        return f"{t}@{int(a['x']) // bin_px},{int(a['y']) // bin_px}"
    if t in ("scroll", "swipe"):
        return f"{t}:{a.get('direction')}"
    for k in ("text", "app_name", "keycode"):
        if a.get(k) is not None:
            return f"{t}:{str(a[k]).strip().lower()}"
    return t


def anchor_groups(hashes: Sequence[Optional[np.ndarray]], thr: int = 10) -> np.ndarray:
    groups = -np.ones(len(hashes), dtype=int)
    reps: List[np.ndarray] = []
    for i, h in enumerate(hashes):
        if h is None:
            continue
        for g, r in enumerate(reps):
            if np.count_nonzero(h != r) <= thr:
                groups[i] = g
                break
        else:
            groups[i] = len(reps)
            reps.append(h)
    return groups


def anchor_advantages(ep: np.ndarray, t: np.ndarray, T: np.ndarray, R: np.ndarray, groups: np.ndarray,
                      gamma: float = 0.95) -> np.ndarray:
    """ep, t, groups: per step; T, R: per episode (length, terminal reward)."""
    G = np.array([gamma ** (T[e] - 1 - k) * R[e] for e, k in zip(ep, t)])
    A = np.zeros(len(ep))
    for g in set(groups[groups >= 0].tolist()):
        idx = np.where(groups == g)[0]
        if len(set(ep[idx].tolist())) < 2:
            continue
        A[idx] = G[idx] - G[idx].mean()
    return A
