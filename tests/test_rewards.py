"""mwt.rewards: partial credit, response checks, anchor groups and step advantages (numpy + PIL)."""
import unittest

import _paths  # noqa: F401
import numpy as np

from mwt.rewards import action_bucket, anchor_advantages, anchor_groups, malformed, partial_credit


class PartialCreditTest(unittest.TestCase):
    def test_reads_the_checker_report(self):
        self.assertEqual(partial_credit("reply_target=1 partial=0.5 text_ok=0", 0.0), 0.5)

    def test_falls_back_to_success(self):
        self.assertEqual(partial_credit("task completed", 1.0), 1.0)
        self.assertEqual(partial_credit("", 0.0), 0.0)
        self.assertEqual(partial_credit(None, 0.3), 0.0)


class MalformedTest(unittest.TestCase):
    def test_valid_call(self):
        ok = '<thinking>x</thinking><tool_call>{"name": "mobile_use", "arguments": {"action": "click"}}</tool_call>'
        self.assertFalse(malformed(ok))

    def test_invalid_calls(self):
        for resp in ("no call", "<tool_call>{not json}</tool_call>", '<tool_call>"just a string"</tool_call>',
                     '<tool_call>{"name": "x"}</tool_call>', '<tool_call>{"name": "x", "arguments": "a"}</tool_call>',
                     None):
            self.assertTrue(malformed(resp), resp)


class ActionBucketTest(unittest.TestCase):
    def test_buckets(self):
        self.assertEqual(action_bucket({"action_type": "click", "x": 250, "y": 99}, 108), "click@2,0")
        self.assertEqual(action_bucket({"action_type": "scroll", "direction": "down", "x": 5, "y": 5}, 108),
                         "scroll:down")
        self.assertEqual(action_bucket({"action_type": "type", "text": " Hi "}, 108), "type:hi")
        self.assertEqual(action_bucket({}, 108), "?")


class AnchorTest(unittest.TestCase):
    def test_groups_by_hamming_distance(self):
        a = np.zeros(256, dtype=bool)
        b = a.copy()
        b[:5] = True  # 5 bits away from a
        c = ~a
        g = anchor_groups([a, b, None, c], thr=10)
        self.assertEqual(g[0], g[1])
        self.assertEqual(g[2], -1)
        self.assertNotEqual(g[3], g[0])

    def test_advantages_need_two_episodes_per_group(self):
        ep = np.array([0, 0, 1])
        t = np.array([0, 1, 0])
        T = np.array([2, 1])
        R = np.array([1.0, 0.0])
        groups = np.array([0, 1, 0])  # group 0 seen in both episodes, group 1 only in episode 0
        A = anchor_advantages(ep, t, T, R, groups, gamma=0.5)
        # group 0: G = (0.5 * 1, 0) -> mean 0.25 -> A = (0.25, -0.25); group 1: single episode -> 0
        self.assertTrue(np.allclose(A, [0.25, 0.0, -0.25]))


if __name__ == "__main__":
    unittest.main()
