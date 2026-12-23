import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from methods.es_multitask.fitness import aggregate, es_coeffs, task_z  # noqa: E402


class FitnessTest(unittest.TestCase):
    def test_mean(self):
        self.assertTrue(np.allclose(aggregate([[1, 0], [0, 0]], "mean"), [0.5, 0.0]))

    def test_zero_variance_task_dropped(self):
        R = [[1, 0], [0, 0], [1, 0], [0, 0]]
        self.assertEqual(task_z(R).shape, (4, 1))
        # without dropping, min would be capped at 0 for good members
        self.assertTrue((aggregate(R, "ztask_min") > 0).sum() == 2)

    def test_min_prefers_balanced_member(self):
        # member 0 great on task A, bad on B; member 1 moderate on both
        R = [[1.0, 0.0], [0.6, 0.6], [0.2, 0.2], [0.0, 1.0]]
        f_mean = aggregate(R, "mean")
        f_min = aggregate(R, "ztask_min")
        self.assertAlmostEqual(f_mean[0], f_mean[1] - 0.1)
        self.assertEqual(int(np.argmax(f_min)), 1)

    def test_softmin_between_min_and_mean(self):
        R = np.random.default_rng(0).random((8, 3))
        lo, hi = aggregate(R, "ztask_min"), aggregate(R, "ztask_mean")
        s = aggregate(R, "ztask_softmin", tau=1.0)
        self.assertTrue(np.all(s >= lo - 1e-9) and np.all(s <= hi + 1e-9))

    def test_no_signal(self):
        self.assertEqual(es_coeffs(aggregate([[0, 0]] * 4, "ztask_min"), 0.03), [0.0, 0.0])

    def test_coeffs_sign(self):
        c = es_coeffs([1.0, 0.0, 0.0, 1.0], 0.03)
        self.assertGreater(c[0], 0)
        self.assertLess(c[1], 0)


if __name__ == "__main__":
    unittest.main()
