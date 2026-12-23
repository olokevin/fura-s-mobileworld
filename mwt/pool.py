"""A pool of MobileWorld containers that runs batches of episodes, one episode per container at a time.

Every driver (ES, step ES, ZO-PG, BP rollouts, evaluation, prompt optimization) runs its episodes through
``EpisodePool.run``, so episode handling and rollout accounting are the same for every method:

  * an episode's MobileWorld log goes to <out_root>/<tag>/ep<k>/<task>/; the checker's reason is read from its
    result.txt, screenshots are deleted afterwards unless keep_screens (``post`` runs before that, for drivers that
    read the trajectory);
  * ``used`` counts episodes and agent steps (LLM calls) per ``kind`` ("train", "eval", ...), so methods can be
    compared at equal rollout budgets (``budget()``).

Runs in the MobileWorld venv.
"""
from __future__ import annotations

import queue
import shutil
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Union

from mwt.episode import EpisodeResult, make_env, run_episode
from mwt.rewards import partial_credit


@dataclass
class Job:
    task: str
    temperature: float
    crn: Optional[int] = None  # common-random-numbers seed (mwt.episode.run_episode)
    demo: Optional[str] = None  # in-context text inserted after the system prompt
    record: bool = False  # keep every (messages, response) LLM call in Episode.result.calls
    meta: dict = field(default_factory=dict)  # free per-job labels, copied to Episode.meta


@dataclass
class Episode:
    job: Job
    result: EpisodeResult
    reason: str  # the checker's reason ("" if the episode did not finish)
    root: Path  # MobileWorld log root of this episode (<root>/<task>/traj.json, result.txt)
    extra: dict = field(default_factory=dict)  # filled by the ``post`` hook

    @property
    def ok(self) -> bool:
        return self.result.ok

    @property
    def success(self) -> float:
        return float(self.result.score > 0.99)

    @property
    def partial(self) -> float:
        return partial_credit(self.reason, self.result.score)

    @property
    def meta(self) -> dict:
        return self.job.meta

    def record(self) -> dict:
        """The per-episode summary every driver logs."""
        r = self.result
        return {"task": r.task, "ok": r.ok, "success": self.success, "partial": self.partial, "steps": r.steps,
                "seconds": round(r.seconds, 1), "reason": self.reason[:200], "error": r.error[:200]}


def read_reason(root: Path, task: str) -> str:
    res = root / task / "result.txt"
    return res.read_text().split("reason:", 1)[-1].strip() if res.exists() else ""


class EpisodePool:
    def __init__(self, env_urls: Sequence[str], out_root: Union[str, Path], max_step: int = 30,
                 keep_screens: bool = False, keep_logs: bool = True):
        self.envs = [make_env(u) for u in env_urls]
        self.out_root = Path(out_root)
        self.max_step = max_step
        self.keep_screens = keep_screens
        self.keep_logs = keep_logs  # False: delete each episode's MobileWorld log dir once it has been read
        self.used: Counter = Counter()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.envs)

    def budget(self) -> dict:
        with self._lock:
            return dict(self.used)

    def run(self, jobs: Sequence[Job], llm: Union[str, Sequence[str]], tag: str, kind: str = "train",
            post: Optional[Callable[[Episode], None]] = None, envs: Optional[Sequence] = None) -> List[Episode]:
        """Run ``jobs`` (in order of the returned list). ``llm``: one server URL, or a list used round-robin by job
        index. ``envs``: a subset of this pool's environments (e.g. one server's container group)."""
        llms = [llm] if isinstance(llm, str) else list(llm)
        free: queue.Queue = queue.Queue()
        for e in (envs if envs is not None else self.envs):
            free.put(e)
        n_par = free.qsize()

        def one(k: int) -> Episode:
            job = jobs[k]
            root = self.out_root / tag / f"ep{k}"
            env = free.get()
            try:
                r = run_episode(env, llms[k % len(llms)], job.task, self.max_step, job.temperature,
                                log_root=str(root), record=job.record, crn_seed=job.crn, demo_text=job.demo)
            finally:
                free.put(env)
            ep = Episode(job, r, read_reason(root, job.task), root)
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
