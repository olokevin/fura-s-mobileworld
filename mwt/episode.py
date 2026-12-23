"""One MobileWorld episode with a registered MobileWorld agent (MAI-UI by default), driven against a given container and model server.

Runs in the MobileWorld venv (``$MW_PY``). The episode loop is MobileWorld's own
``_execute_single_task``, so scoring, tear-down and trajectory logging match ``mw eval``.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Optional

from loguru import logger

from mobile_world.agents.registry import create_agent
from mobile_world.core.runner import _execute_single_task
from mobile_world.runtime.client import AndroidEnvClient
from mobile_world.runtime.utils.trajectory_logger import TrajLogger

from mwt.paths import SERVED_NAME, UNLOGGED


@dataclass
class EpisodeResult:
    task: str
    env_url: str
    llm_url: str
    score: float = 0.0
    steps: int = 0
    seconds: float = 0.0
    error: str = ""
    calls: list = field(default_factory=list)  # (messages, response) per LLM call, if record=True

    @property
    def ok(self) -> bool:
        return not self.error


def _crn(seed: int, step: int) -> int:
    return int.from_bytes(hashlib.blake2b(f"{seed}:{step}".encode(), digest_size=4).digest(), "little") & 0x7FFFFFFF


def make_env(env_url: str, step_wait_time: float = 3.0, reset_emulator: bool = False) -> AndroidEnvClient:
    env = AndroidEnvClient(env_url, "emulator-5554", step_wait_time=step_wait_time)
    if reset_emulator:  # restarts the emulator (~1-2 min); mw eval does this once per container
        env.switch_suite_family("mobile_world")
    return env


def run_episode(env: AndroidEnvClient, llm_url: str, task: str, max_step: int, temperature: float,
                log_root: Optional[str] = None, record: bool = False, retries: int = 2,
                crn_seed: Optional[int] = None, demo_text: Optional[str] = None, agent_type: str = "mai_ui_agent",
                model_name: str = SERVED_NAME) -> EpisodeResult:
    """Run ``task`` once. ``log_root`` keeps MobileWorld's traj.json / screenshots under log_root/<task>/.

    ``crn_seed``: common random numbers -- the LLM call at step t is sampled with vLLM seed hash(crn_seed, t), so two
    policies run with the same crn_seed differ only through their weights (and the environment's own nondeterminism).
    ``demo_text``: an in-context demonstration of a related task, inserted as its own user message right after the
    system prompt on every step (the agent only drops old images, so the text stays in context for the whole episode).
    """
    res = EpisodeResult(task=task, env_url=env.base_url, llm_url=llm_url)
    agent = create_agent(agent_type, model_name, f"{llm_url.rstrip('/')}/v1", "empty", env=env,
                         runtime_conf={"temperature": temperature})
    inner = agent.openai_chat_completions_create
    step = [0]

    def call(model, messages, **kw):
        if crn_seed is not None:
            kw["seed"] = _crn(crn_seed, step[0])
        step[0] += 1
        out = inner(model=model, messages=messages, **kw)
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
    log_root = log_root or UNLOGGED
    t0 = time.time()
    for attempt in range(retries + 1):
        traj = TrajLogger(log_root, task)
        res.calls.clear()
        step[0] = 0
        try:
            res.steps, res.score = _execute_single_task(env, agent, task, max_step, traj_logger=traj)
            res.error = ""
            break
        except Exception as e:  # device / server hiccups: retry the whole episode from task init
            res.error = f"{type(e).__name__}: {e}"[:500]
            logger.warning(f"episode {task} on {env.base_url} failed (attempt {attempt + 1}): {res.error}")
            try:
                env.tear_down_task(task_type=task)
            except Exception:
                pass
            time.sleep(10)
    res.seconds = time.time() - t0
    return res
