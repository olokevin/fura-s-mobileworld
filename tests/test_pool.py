"""mwt.pool with a fake environment and episode runner (MobileWorld venv: mwt.episode imports mobile_world)."""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import _paths  # noqa: F401

try:
    import mwt.pool as pool_mod
    from mwt.episode import EpisodeResult
except ImportError as e:  # not the MobileWorld venv
    pool_mod = None
    SKIP = str(e)


def fake_run_episode(env, llm_url, task, max_step, temperature, log_root=None, record=False, crn_seed=None,
                     demo_text=None, **kw):
    """Writes MobileWorld's result.txt and a screenshot dir; succeeds iff temperature == 0."""
    d = Path(log_root) / task
    (d / "screenshots").mkdir(parents=True, exist_ok=True)
    (d / "screenshots" / "s0.png").write_bytes(b"x")
    score = 1.0 if temperature == 0 else 0.0
    (d / "result.txt").write_text(f"score: {score}\nreason: partial={0.25 if score == 0 else 1.0} done")
    r = EpisodeResult(task=task, env_url=env, llm_url=llm_url, score=score, steps=3)
    if task == "Broken":
        r.error = "RuntimeError: boom"
    return r


@unittest.skipIf(pool_mod is None, "needs the MobileWorld venv")
class PoolTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        p1 = mock.patch.object(pool_mod, "make_env", side_effect=lambda u: u)
        p2 = mock.patch.object(pool_mod, "run_episode", side_effect=fake_run_episode)
        p1.start(), p2.start()
        self.addCleanup(p1.stop)
        self.addCleanup(p2.stop)
        self.addCleanup(self.tmp.cleanup)
        self.pool = pool_mod.EpisodePool(["e0", "e1"], self.tmp.name, max_step=5)

    def test_results_in_job_order_with_reason_and_partial(self):
        jobs = [pool_mod.Job("T", 0.0), pool_mod.Job("T", 0.7), pool_mod.Job("T", 0.0)]
        eps = self.pool.run(jobs, ["s0", "s1"], "g1")
        self.assertEqual([e.success for e in eps], [1.0, 0.0, 1.0])
        self.assertEqual([e.partial for e in eps], [1.0, 0.25, 1.0])
        self.assertEqual([e.result.llm_url for e in eps], ["s0", "s1", "s0"])  # round-robin by job index
        self.assertEqual(eps[1].reason, "partial=0.25 done")

    def test_budget_counts_episodes_steps_and_errors_by_kind(self):
        self.pool.run([pool_mod.Job("T", 0.0)] * 3, "s", "a", kind="train")
        self.pool.run([pool_mod.Job("Broken", 0.0)], "s", "b", kind="eval")
        self.assertEqual(self.pool.budget(), {"train_episodes": 3, "train_steps": 9, "eval_episodes": 1,
                                              "eval_steps": 3, "eval_errors": 1})

    def test_screenshots_deleted_after_post_hook(self):
        seen = []
        self.pool.run([pool_mod.Job("T", 0.0)], "s", "g", post=lambda e: seen.append(
            (e.root / "T" / "screenshots").exists()))
        self.assertEqual(seen, [True])
        root = Path(self.tmp.name) / "g" / "ep0" / "T"
        self.assertTrue((root / "result.txt").exists())
        self.assertFalse((root / "screenshots").exists())

    def test_keep_logs_false_removes_episode_dir(self):
        pool = pool_mod.EpisodePool(["e0"], self.tmp.name, keep_logs=False)
        pool.run([pool_mod.Job("T", 0.0)], "s", "g")
        self.assertFalse((Path(self.tmp.name) / "g" / "ep0").exists())

    def test_one_episode_per_env_at_a_time(self):
        busy, peak, lock = set(), [0], threading.Lock()

        def run(env, *a, **kw):
            with lock:
                assert env not in busy
                busy.add(env)
                peak[0] = max(peak[0], len(busy))
            try:
                return fake_run_episode(env, *a, **kw)
            finally:
                with lock:
                    busy.discard(env)

        with mock.patch.object(pool_mod, "run_episode", side_effect=run):
            self.pool.run([pool_mod.Job("T", 0.0)] * 8, "s", "g")
        self.assertLessEqual(peak[0], 2)

    def test_env_subset(self):
        eps = self.pool.run([pool_mod.Job("T", 0.0)] * 3, "s", "g", envs=["e1"])
        self.assertEqual({e.result.env_url for e in eps}, {"e1"})


if __name__ == "__main__":
    unittest.main()
