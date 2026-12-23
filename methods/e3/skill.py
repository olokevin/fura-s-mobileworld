"""Skill distilled from the agent's own successes, without any LLM (E3 arm SK).

Related methods that need an LLM to induce skills: AWM (workflow induction), ASI / SkillWeaver (programmatic skills
verified by execution), AppAgentX (shortcuts from repeated action chains), AutoDroid / MobileGPT (UI-element memory).
Here every ingredient is rule-based or comes from execution:

1. distil: the executed actions of a successful episode (traj.json) minus no-op waits and repeated identical clicks;
2. anchor: before each click / long-press, the accessibility node under the point (text, content-desc, resource-id,
   class, bounds, relative offset) is recorded, so the skill refers to UI elements, not pixels;
3. verify: a candidate becomes the skill only if an episode executed with it succeeds (the verification episode is a
   counted rollout and records the anchors);
4. parameterise: for another goal of the same template, the word-level diff of the two goals maps old spans to new
   spans (author, topic, quoted text); typed text and goal-derived anchors are rewritten through that map.

Execution (SkillExecutor, patched into the MAI-UI agent's predict): the next skill step runs as a scripted action when
its anchor resolves on the current screen (or, for non-click steps, when the previous step was scripted); a click whose
anchor is missing first retries the previous scripted click if that one is still on screen (dropped action), otherwise
control goes to the model (greedy, with the skill text in its prompt) until a later click anchor resolves again
(look-ahead of 3 steps). Scripted steps are written into the agent's history in its own output format, so the model
sees a coherent history when it takes over. fallback=False: pure replay, the episode ends when the script is stuck.
"""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Optional

from mobile_world.runtime.utils.models import JSONAction

from methods.e3.harness import TERMINAL, ui_nodes

CLICKS = {"click", "long_press", "double_tap"}
STOP = {"the", "a", "an", "of", "to", "and", "about", "user", "should", "be", "with", "is", "on", "in", "for", "reply",
        "content", "toot"}
W, H = 1080, 2400


def toks(s: str) -> set:
    return {t for t in re.findall(r"[a-z0-9]+", (s or "").lower()) if t not in STOP and len(t) > 1}


def goal_map(old: str, new: str) -> list:
    """[(old span, new span)] from a word-level diff of two goals of the same template (quoted text kept whole)."""
    if not new or old == new:
        return []
    pairs = []
    qo, qn = re.findall(r"'([^']*)'", old), re.findall(r"'([^']*)'", new)
    for a, b in zip(qo, qn):
        if a != b:
            pairs.append((a, b))
    o = re.sub(r"'[^']*'", "QUOTED", old).split()
    n = re.sub(r"'[^']*'", "QUOTED", new).split()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=o, b=n, autojunk=False).get_opcodes():
        if tag == "replace":
            a, b = " ".join(o[i1:i2]).strip(".,"), " ".join(n[j1:j2]).strip(".,")
            if "QUOTED" not in a and a != b:
                pairs.append((a, b))
    return pairs


def node_at(nodes: list, x: int, y: int) -> Optional[dict]:
    inside = [n for n in nodes if n["bounds"][0] <= x <= n["bounds"][2] and n["bounds"][1] <= y <= n["bounds"][3]]
    if not inside:
        return None
    area = lambda n: (n["bounds"][2] - n["bounds"][0]) * (n["bounds"][3] - n["bounds"][1])  # noqa: E731
    named = [n for n in inside if n["text"] or n["desc"]]
    ided = [n for n in inside if n["rid"]]
    best = min(named, key=area) if named else (min(ided, key=area) if ided else min(inside, key=area))
    x0, y0, x1, y1 = best["bounds"]
    return {**best, "rel": ((x - x0) / max(1, x1 - x0), (y - y0) / max(1, y1 - y0))}


@dataclass
class Skill:
    goal: str
    steps: list  # {"action": dict, "prediction": str, "anchor": dict | None}
    source: str = ""
    verified: bool = False
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.steps)

    def dump(self, path) -> None:
        json.dump(asdict(self), open(path, "w"), indent=1, ensure_ascii=False)

    @staticmethod
    def load(path) -> "Skill":
        return Skill(**json.load(open(path)))

    @staticmethod
    def from_traj(traj_json, source: str = "", states: Optional[list] = None) -> "Skill":
        """Distil the executed actions of a successful episode (MobileWorld traj.json). With `states` (screen
        signature before each executed action, harness ui_trace), detours are removed first: whenever the screen
        before step j equals the screen before an earlier step i, steps i..j-1 returned to where they started (a
        pop-up dismissed, a dropped action re-issued, a wrong page left again) and are cut (SK+)."""
        t = json.load(open(traj_json))
        steps = next(iter(t.values()))["traj"]
        goal = steps[0]["task_goal"]
        if states and len(states) >= len(steps) - 1:
            keep, i = [], 0
            n = min(len(states), len(steps))
            while i < len(steps):
                j = max((k for k in range(i + 1, n) if states[k] == states[i]), default=None) if i < n else None
                if j is None:
                    keep.append(steps[i])
                    i += 1
                else:
                    i = j
            steps = keep
        out = []
        for s in steps:
            a = s.get("action") or {}
            at = a.get("action_type")
            if not at or at == "wait":
                continue
            if out and at in CLICKS and out[-1]["action"] == a:  # repeated identical click
                continue
            out.append({"action": a, "prediction": s.get("prediction") or "", "anchor": None})
        return Skill(goal, out, source)

    def text(self, goal: Optional[str] = None) -> str:
        """The skill as an element-level instruction list (no coordinates), rewritten for `goal`."""
        mp = goal_map(self.goal, goal or self.goal)
        lines = []
        for k, s in enumerate(self.steps):
            a, an = s["action"], s["anchor"]
            at = a.get("action_type")
            if at in CLICKS:
                name = (an or {}).get("text") or (an or {}).get("desc") or (an or {}).get("rid", "").split("/")[-1]
                what = f"tap the element '{sub(name, mp)}'" if name else "tap the element shown in the screenshot"
            elif at in ("input_text", "type"):
                what = f"type '{sub(a.get('text', ''), mp)}'"
            elif at in ("scroll", "swipe"):
                what = f"scroll {a.get('direction', '')}".strip()
            elif at == "navigate_back":
                what = "press back"
            elif at == "navigate_home":
                what = "go to the home screen"
            elif at == "open_app":
                what = f"open the app {a.get('app_name', '')}"
            elif at in TERMINAL:
                what = "finish once the goal is visibly done"
            else:
                what = at
            lines.append(f"{k + 1}. {what}")
        return ("Skill for this kind of task, distilled from an earlier successful run on this phone and verified by "
                "executing it. None of the steps has been done yet; follow it step by step, check every step against "
                "the current screenshot, and adapt if the screen differs.\n" f"Task: {goal or self.goal}\n" +
                "\n".join(lines))

    def executor(self, agent, penv, goal: str, fallback: bool = True, record: bool = None) -> "SkillExecutor":
        return SkillExecutor(self, agent, penv, goal, fallback, record)


def sub(s: str, mp: list) -> str:
    """Rewrite s through the goal map: exact spans first; else, if s consists only of words of an old span (e.g. a
    search keyword taken from the topic), the content words of the new span."""
    t = s
    for a, b in mp:
        if a and a in t:
            t = t.replace(a, b)
    if t != s or not toks(s):
        return t
    for a, b in mp:
        if toks(s) <= toks(a):
            return " ".join(w for w in b.split() if w.lower() not in STOP)
    return s


class SkillExecutor:
    def __init__(self, skill: Skill, agent, penv, goal: str, fallback: bool = True, record: Optional[bool] = None):
        self.skill, self.agent, self.penv, self.fallback = skill, agent, penv, fallback
        self.mp = goal_map(skill.goal, goal)
        self.record = (not skill.verified) if record is None else record
        self.k = 0
        self.prev_scripted = True  # the episode starts at the skill's start state
        self.retries = 0
        self.script_steps = self.model_steps = 0
        self.log: list = []
        self.anchors: list = [s["anchor"] for s in skill.steps]
        self._predict = agent.predict
        agent.predict = self.predict

    # ---------------------------------------------------------------- resolution
    def _param(self, an: dict) -> Optional[set]:
        """New-goal tokens to look for if the anchor's label comes from a goal span that changed."""
        lab = toks(an.get("text", "") + " " + an.get("desc", ""))
        for a, b in self.mp:
            if toks(a) & lab:
                return toks(b)
        return None

    def resolve(self, an: Optional[dict], nodes: list) -> Optional[tuple]:
        if not an:
            return None
        cands = []
        want = self._param(an)
        if want:
            for n in nodes:
                ov = len(want & toks(n["text"] + " " + n["desc"]))
                if ov:
                    cands.append((-ov, n))
        else:
            for n in nodes:
                if (an["text"] and n["text"] == an["text"]) or (an["desc"] and n["desc"] == an["desc"]) or \
                        (not an["text"] and not an["desc"] and an["rid"] and n["rid"] == an["rid"] and
                         n["cls"] == an["cls"]):
                    cands.append((0, n))
        if not cands:
            return None
        cx0 = (an["bounds"][0] + an["bounds"][2]) / 2
        cy0 = (an["bounds"][1] + an["bounds"][3]) / 2

        def key(c):
            b = c[1]["bounds"]
            return c[0], abs((b[0] + b[2]) / 2 - cx0) + abs((b[1] + b[3]) / 2 - cy0)

        n = min(cands, key=key)[1]
        x0, y0, x1, y1 = n["bounds"]
        rx, ry = an.get("rel", (0.5, 0.5))
        return int(x0 + rx * (x1 - x0)), int(y0 + ry * (y1 - y0))

    # ---------------------------------------------------------------- scripted step
    def _emit(self, k: int, obs: dict, xy: Optional[tuple]) -> tuple:
        s = self.skill.steps[k]
        a = dict(s["action"])
        pred = s["prediction"] or ""
        if xy is not None:
            a["x"], a["y"] = xy
            pred = re.sub(r'"coordinate"\s*:\s*\[[^\]]*\]', f'"coordinate":[{round(xy[0] / W * 1000)},'
                                                           f'{round(xy[1] / H * 1000)}]', pred)
        if a.get("text"):
            new = sub(a["text"], self.mp)
            pred = pred.replace(a["text"], new)
            a["text"] = new
        ag = self.agent
        ag.history_images.append((obs["screenshot"], obs.get("tool_call"), obs.get("ask_user_response")))
        ag.history_responses.append({"role": "assistant", "content": pred})
        self.script_steps += 1
        self.prev_scripted = True
        self.log.append({"k": k, "mode": "script", "xy": xy})
        self.k = k + 1
        return pred, JSONAction(**{f: v for f, v in a.items() if f in JSONAction.model_fields})

    def _ahead(self, nodes: list, start: int) -> Optional[tuple]:
        """First click step in [start, start + 3) whose anchor is on screen: (j, xy)."""
        for j in range(start, min(start + 3, len(self.skill.steps))):
            if self.skill.steps[j]["action"].get("action_type") in CLICKS:
                xy = self.resolve(self.anchors[j], nodes)
                if xy is not None:
                    return j, xy
        return None

    def predict(self, obs: dict):
        steps = self.skill.steps
        if self.k < len(steps):
            k = self.k
            a = steps[k]["action"]
            if a.get("action_type") not in CLICKS and self.prev_scripted:
                return self._emit(k, obs, None)
            nodes = ui_nodes(self.penv.container)
            if a.get("action_type") in CLICKS:
                if self.record and self.anchors[k] is None and self.prev_scripted:
                    self.anchors[k] = node_at(nodes, a.get("x", 0), a.get("y", 0))
                    return self._emit(k, obs, (a.get("x"), a.get("y")))
                xy = self.resolve(self.anchors[k], nodes)
                if xy is not None:
                    self.retries = 0
                    return self._emit(k, obs, xy)
                prev = steps[k - 1]["action"].get("action_type") if k > 0 else None
                if self.prev_scripted and self.retries < 2 and prev in CLICKS:
                    xy = self.resolve(self.anchors[k - 1], nodes)
                    if xy is not None:  # the previous click had no effect (dropped / too early): retry it
                        self.retries += 1
                        self.log.append({"k": k - 1, "mode": "retry"})
                        return self._emit(k - 1, obs, xy)
            if not self.prev_scripted:  # the model is in control: resume at a later click that is on screen
                hit = self._ahead(nodes, k + (a.get("action_type") in CLICKS))
                if hit is not None:
                    self.log.append({"k": hit[0], "mode": "resume", "from": k})
                    return self._emit(hit[0], obs, hit[1])
        if not self.fallback:
            if self.k >= len(steps):
                return "skill finished", JSONAction(action_type="finished")
            self.log.append({"k": self.k, "mode": "stuck"})
            return "skill stuck", JSONAction(action_type="finished")
        # model step; afterwards look ahead for a click whose anchor is on screen again
        self.prev_scripted = False
        self.model_steps += 1
        out = self._predict(obs)
        self.log.append({"k": self.k, "mode": "model"})
        return out

    def finalize(self, success: bool) -> Optional[Skill]:
        """After a successful recording episode: the skill with its anchors, marked verified."""
        if not success or any(a is None and s["action"].get("action_type") in CLICKS
                              for a, s in zip(self.anchors, self.skill.steps)):
            return None
        steps = [{**s, "anchor": a} for s, a in zip(self.skill.steps, self.anchors)]
        return Skill(self.skill.goal, steps, self.skill.source, True, {"verified_by": "episode"})
