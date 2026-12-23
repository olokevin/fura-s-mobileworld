"""methods/gepa.py pieces: Pareto selection, reflection parsing, traces (MobileWorld venv)."""
import importlib.util
import random
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

import _paths

try:
    spec = importlib.util.spec_from_file_location("gepa", _paths.MWT_DIR / "methods" / "gepa.py")
    gepa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gepa)
    from mwt.episode import EpisodeResult
    from mwt.pool import Episode, Job
except ImportError:  # not the MobileWorld venv
    gepa = None


@unittest.skipIf(gepa is None, "needs the MobileWorld venv")
class ParetoTest(unittest.TestCase):
    def test_only_front_members_and_frequency_weighting(self):
        scores = [[0, 0, 0, 0],   # dominated everywhere
                  [1, 1, 0, 0],   # best on instances 0, 1
                  [0, 1, 1, 1],   # best on 1, 2, 3
                  [0, 1, 0, 0]]   # on the front of instance 1 but dominated by 1 and 2
        rng = random.Random(0)
        picks = [gepa.pareto_select(scores, rng) for _ in range(4000)]
        self.assertEqual(set(picks), {1, 2})
        self.assertAlmostEqual(picks.count(2) / len(picks), 3 / 5, delta=0.03)

    def test_single_candidate(self):
        self.assertEqual(gepa.pareto_select([[0.0, 0.0]], random.Random(0)), 0)


def episode(success: bool, calls, reason="partial=0.5"):
    r = EpisodeResult(task="T", env_url="e", llm_url="s", score=1.0 if success else 0.0, steps=len(calls))
    r.calls = calls
    return Episode(Job("T", 0.7), r, reason, Path("/nonexistent"))


@unittest.skipIf(gepa is None, "needs the MobileWorld venv")
class ReflectTest(unittest.TestCase):
    def setUp(self):
        self.args = Namespace(reflect_url="http://x/v1", reflect_model="m", reflect_max_tokens=10,
                              reflect_temperature=0.0, reflect_thinking=False, step_chars=600,
                              max_step=30)
        msgs = [{"role": "system", "content": "sys"},
                {"role": "user", "content": [{"type": "text", "text": "OLD INSTR"}]},
                {"role": "user", "content": [{"type": "text", "text": "Book a carpool to the airport"}]}]
        self.eps = [episode(False, [(msgs, "<thinking>open app</thinking><tool_call>{}</tool_call>")])]

    def test_goal_skips_the_instruction(self):
        self.assertEqual(gepa.task_goal(self.eps[0], "OLD INSTR"), "Book a carpool to the airport")

    def test_trace_has_outcome_steps_and_feedback(self):
        t = gepa.trace(self.eps[0], 0, 600)
        self.assertIn("FAILURE", t)
        self.assertIn("Step 1: <thinking>open app</thinking>", t)
        self.assertIn("partial=0.5", t)

    def test_parses_last_code_block_after_thinking(self):
        resp = mock.Mock()
        resp.json.return_value = {"choices": [{"message": {
            "content": "<think>```draft```</think>Here:\n```\nAlways tap Book first.\n```"}}]}
        with mock.patch.object(gepa.requests, "post", return_value=resp) as post:
            text, n, _ = gepa.reflect(self.args, "OLD INSTR", "goal", self.eps)
        self.assertEqual(text, "Always tap Book first.")
        sent = post.call_args.kwargs["json"]["messages"][0]["content"]
        self.assertIn("OLD INSTR", sent)
        self.assertIn("Task input (goal): goal", sent)


if __name__ == "__main__":
    unittest.main()
