"""E3 episode harness: perturbed execution (S3), UI variants (S4), a scripted
skill executor hook, and per-call latency / token logging. Upstream MobileWorld is not modified at runtime: the
environment is wrapped by a proxy and the agent's methods are patched per episode.

* PerturbedEnv(env, p, seed): after (or instead of) each agent action, with probability p one perturbation drawn
  uniformly from PERTURBATIONS:
    popup   - the action runs, then Android Settings opens on top (adb am start), screenshot taken after it;
    shade   - the action runs, then the notification shade is pulled down;
    drop    - the action is not executed (a no-op wait runs instead): a silent tool failure;
    delay   - the action runs and the screenshot is taken after 0.3 s instead of the usual wait.
  Terminal actions (answer / finished) are never perturbed. Every perturbation is logged (step, kind).
* ui variant: applied by adb right after task initialisation and reset at tear-down (font scale 1.3, density 360,
  dark mode).
* run_episode_e3: mwt.episode.run_episode plus the proxy, the optional skill executor (methods/e3/skill.py), the
  wall time of every LLM call and the agent's token usage.
* E3Pool: mwt.pool.EpisodePool whose jobs carry E3 options in Job.meta: {"perturb": p, "pseed": int, "ui": name,
  "skill": Skill}. Episode.extra gets {"events", "llm_times", "tokens", "script_steps", "model_steps"}.
Runs in the MobileWorld venv (containers named <MW_CONTAINER_PREFIX>_<port - BACKEND_BASE>).
"""
from __future__ import annotations

import hashlib
import json
import queue
import random
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Union

import sys

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "workers")]
from loguru import logger  # noqa: E402
from mobile_world.agents.registry import create_agent  # noqa: E402
from mobile_world.core.runner import _execute_single_task  # noqa: E402
from mobile_world.runtime.utils.models import JSONAction  # noqa: E402
from mobile_world.runtime.utils.trajectory_logger import TrajLogger  # noqa: E402
from mwt.episode import EpisodeResult, _crn  # noqa: E402
from mwt.paths import BACKEND_BASE, CONTAINER_PREFIX, SERVED_NAME, UNLOGGED  # noqa: E402
from mwt.pool import Episode, EpisodePool, Job, read_reason  # noqa: E402

DEVICE = "emulator-5554"
PERTURBATIONS = ("popup", "shade", "drop", "delay")
TERMINAL = {"answer", "finished", "status", "terminate", "env_fail", "unknown"}
UI_VARIANTS = {
    "font": (["settings", "put", "system", "font_scale", "1.3"], ["settings", "put", "system", "font_scale", "1.0"]),
    "density": (["wm", "density", "360"], ["wm", "density", "reset"]),
    "dark": (["cmd", "uimode", "night", "yes"], ["cmd", "uimode", "night", "no"]),
}


def container_of(env_url: str) -> str:
    port = int(re.search(r":(\d+)", env_url.split("//", 1)[-1]).group(1))
    return f"{CONTAINER_PREFIX}_{port - BACKEND_BASE}"


def adb(container: str, args: list, timeout: float = 30) -> str:
    r = subprocess.run(["docker", "exec", container, "adb", "-s", DEVICE, "shell", *args], capture_output=True,
                       text=True, timeout=timeout)
    return r.stdout


def ui_nodes(container: str) -> list:
    """The current screen's accessibility nodes: dicts with text, desc, rid, cls, clickable, bounds (x0, y0, x1, y1)."""
    try:
        r = subprocess.run(["docker", "exec", container, "adb", "-s", DEVICE, "exec-out", "uiautomator", "dump",
                            "/dev/tty"], capture_output=True, text=True, timeout=30)
        xml = r.stdout[r.stdout.find("<?xml"):r.stdout.rfind("</hierarchy>") + len("</hierarchy>")]
        root = ET.fromstring(xml)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"ui dump failed on {container}: {e}")
        return []
    out = []
    for n in root.iter("node"):
        b = [int(v) for v in re.findall(r"\d+", n.get("bounds", ""))]
        if len(b) != 4:
            continue
        out.append({"text": n.get("text", ""), "desc": n.get("content-desc", ""), "rid": n.get("resource-id", ""),
                    "cls": n.get("class", ""), "clickable": n.get("clickable") == "true", "bounds": tuple(b),
                    "pkg": n.get("package", "")})
    return out


def ui_sig(nodes: list) -> str:
    """Screen-state signature for loop detection: foreground package + the (resource-id, class, text) set of clickable
    or identified nodes; texts with digits (times, counters) are masked."""
    pkg = nodes[0]["pkg"] if nodes else ""
    items = sorted({(n["rid"], n["cls"].split(".")[-1], "#" if re.search(r"\d", n["text"]) else n["text"])
                    for n in nodes if n["clickable"] or n["rid"]})
    return hashlib.md5(json.dumps([pkg, items]).encode()).hexdigest()[:12]


class PerturbedEnv:
    """Proxy around an AndroidEnvClient: perturbation (p > 0) and UI variant; everything else is delegated."""

    def __init__(self, env, p: float = 0.0, seed: int = 0, ui: Optional[str] = None, trace: bool = False):
        self._env = env
        self._trace = trace
        self.states: list = []  # trace: screen signature before each executed action
        self._p = p
        self._rng = random.Random(seed)
        self._ui = ui
        self.container = container_of(env.base_url)
        self.events: list = []
        self._step = 0

    def __getattr__(self, name):
        return getattr(self._env, name)

    def initialize_task(self, task_name: str):
        obs = self._env.initialize_task(task_name)
        self._step = 0
        self.events = []
        self.states = []
        if self._ui:
            for u in self._ui.split("+"):
                if u and u != "none":
                    adb(self.container, UI_VARIANTS[u][0])
            time.sleep(3)
            obs.screenshot = self._env.get_screenshot(wait_to_stabilize=True)
        return obs

    def tear_down_task(self, task_type: str):
        if self._ui:
            for u in reversed(self._ui.split("+")):
                if u and u != "none":
                    try:
                        adb(self.container, UI_VARIANTS[u][1])
                    except Exception:  # noqa: BLE001
                        pass
        return self._env.tear_down_task(task_type)

    def execute_action(self, action: JSONAction):
        self._step += 1
        if self._trace:
            self.states.append(ui_sig(ui_nodes(self.container)))
        kind = None
        if self._p > 0 and (action.action_type or "") not in TERMINAL and self._rng.random() < self._p:
            kind = self._rng.choice(PERTURBATIONS)
        if kind is None:
            return self._env.execute_action(action)
        self.events.append({"step": self._step, "kind": kind, "action": action.action_type})
        if kind == "drop":
            return self._env.execute_action(JSONAction(action_type="wait"))
        if kind == "delay":
            w = self._env.step_wait_time
            self._env.step_wait_time = 0.3
            try:
                return self._env.execute_action(action)
            finally:
                self._env.step_wait_time = w
        obs = self._env.execute_action(action)
        if kind == "popup":
            adb(self.container, ["am", "start", "-a", "android.settings.SETTINGS"])
        else:
            adb(self.container, ["cmd", "statusbar", "expand-notifications"])
        obs.screenshot = self._env.get_screenshot(wait_to_stabilize=True)
        return obs


def run_episode_e3(env, llm_url: str, task: str, max_step: int, temperature: float, log_root: Optional[str] = None,
                   record: bool = False, retries: int = 2, crn_seed: Optional[int] = None,
                   demo_text: Optional[str] = None, perturb: float = 0.0, pseed: int = 0, ui: Optional[str] = None,
                   skill=None, skill_fallback: bool = True, ui_trace: bool = False,
                   model_name: str = SERVED_NAME, agent_type: str = "mai_ui_agent", max_tokens: Optional[int] = None,
                   es_slot: Optional[int] = None):
    """mwt.episode.run_episode with the E3 proxy / skill executor; returns (EpisodeResult, extra dict)."""
    res = EpisodeResult(task=task, env_url=env.base_url, llm_url=llm_url)
    penv = PerturbedEnv(env, perturb, pseed, ui, ui_trace)
    extra: dict = {}
    log_root = log_root or UNLOGGED
    t0 = time.time()
    for attempt in range(retries + 1):
        rc = {"temperature": temperature}
        if max_tokens:
            rc["max_tokens"] = max_tokens
        agent = create_agent(agent_type, model_name, f"{llm_url.rstrip('/')}/v1", "empty", env=penv,
                             runtime_conf=rc)
        inner = agent.openai_chat_completions_create
        step = [0]
        times: list = []

        def call(model, messages, **kw):
            if crn_seed is not None:
                kw["seed"] = _crn(crn_seed, step[0])
            if es_slot is not None:  # per-request steering slot of the E4 spec worker
                kw["extra_body"] = {"vllm_xargs": {"es_slot": int(es_slot)}}
            step[0] += 1
            t = time.time()
            out = inner(model=model, messages=messages, **kw)
            times.append(round(time.time() - t, 3))
            if record:
                res.calls.append((messages, out))
            return out

        agent.openai_chat_completions_create = call
        if demo_text:
            build = agent._build_messages

            def build_with_demo(*a, **kw):
                msgs = build(*a, **kw)
                msgs.insert(1, {"role": "user", "content": [{"type": "text", "text": demo_text}]})
                return msgs

            agent._build_messages = build_with_demo
        executor = (skill.executor(agent, penv, env.get_task_goal(task_type=task), fallback=skill_fallback)
                    if skill is not None else None)
        traj = TrajLogger(log_root, task)
        res.calls.clear()
        try:
            res.steps, res.score = _execute_single_task(penv, agent, task, max_step, traj_logger=traj)
            res.error = ""
            extra = {"events": list(penv.events), "llm_times": times, "tokens": agent.get_total_token_usage(),
                     "script_steps": executor.script_steps if executor else 0,
                     "model_steps": executor.model_steps if executor else len(times),
                     "skill_log": executor.log if executor else [],
                     "anchors": executor.anchors if executor else None, "ui_states": list(penv.states)}
            break
        except Exception as e:  # noqa: BLE001
            res.error = f"{type(e).__name__}: {e}"[:500]
            logger.warning(f"episode {task} on {env.base_url} failed (attempt {attempt + 1}): {res.error}")
            try:
                penv.tear_down_task(task_type=task)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(10)
    res.seconds = time.time() - t0
    return res, extra


class E3Pool(EpisodePool):
    """EpisodePool running run_episode_e3; E3 options come from Job.meta (perturb, pseed, ui, skill)."""

    def run(self, jobs: Sequence[Job], llm: Union[str, Sequence[str]], tag: str, kind: str = "train",
            post: Optional[Callable[[Episode], None]] = None, envs: Optional[Sequence] = None) -> List[Episode]:
        llms = [llm] if isinstance(llm, str) else list(llm)
        free: queue.Queue = queue.Queue()
        for e in (envs if envs is not None else self.envs):
            free.put(e)
        n_par = free.qsize()

        def one(k: int) -> Episode:
            job = jobs[k]
            m = job.meta
            root = self.out_root / tag / f"ep{k}"
            env = free.get()
            try:
                r, extra = run_episode_e3(env, llms[k % len(llms)], job.task, self.max_step, job.temperature,
                                          log_root=str(root), record=job.record, crn_seed=job.crn,
                                          demo_text=job.demo, perturb=m.get("perturb", 0.0),
                                          pseed=m.get("pseed", k), ui=m.get("ui"), skill=m.get("skill"),
                                          skill_fallback=m.get("skill_fallback", True),
                                          ui_trace=m.get("ui_trace", False),
                                          agent_type=m.get("agent", "mai_ui_agent"),
                                          max_tokens=m.get("max_tokens"), es_slot=m.get("es_slot"))
            finally:
                free.put(env)
            ep = Episode(job, r, read_reason(root, job.task), root, extra=extra)
            try:
                (root / "e3.json").write_text(json.dumps({**extra, "meta": {a: b for a, b in m.items() if a != "skill"}}))
            except Exception:  # noqa: BLE001
                pass
            if post is not None:
                post(ep)
            if not self.keep_logs:
                shutil.rmtree(root, ignore_errors=True)
            elif not self.keep_screens:
                for d in root.glob("*/*screenshots"):
                    shutil.rmtree(d, ignore_errors=True)
            with self._lock:
                self.used[f"{kind}_episodes"] += 1
                self.used[f"{kind}_steps"] += r.steps
                if not r.ok:
                    self.used[f"{kind}_errors"] += 1
            return ep

        if not jobs:
            return []
        with ThreadPoolExecutor(min(n_par, len(jobs))) as ex:
            return list(ex.map(one, range(len(jobs))))


def summary(eps: list) -> dict:
    """Success, steps of successes, perturbation and latency statistics of a list of Episodes."""
    ok = [e for e in eps if e.ok]
    succ = [e for e in ok if e.success > 0.5]
    lt = [t for e in ok for t in e.extra.get("llm_times", [])]
    tok = [e.extra.get("tokens", {}) for e in ok]
    pert = [e for e in ok if e.extra.get("events")]
    return {"n": len(ok), "success": len(succ) / len(ok) if ok else 0.0,
            "steps_success": sum(e.result.steps for e in succ) / len(succ) if succ else None,
            "llm_s_per_call": sum(lt) / len(lt) if lt else None,
            "prompt_tokens_per_ep": (sum(t.get("prompt_tokens", 0) for t in tok if isinstance(t, dict)) / len(tok))
            if tok else None,
            "perturbed_eps": len(pert),
            "recovery": (sum(e.success > 0.5 for e in pert) / len(pert)) if pert else None}
