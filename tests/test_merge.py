"""mwt.merge_tensor (torch, CPU) and mwt.merge (coefficient merges)."""
import unittest

import _paths  # noqa: F401
import torch

from mwt.merge import seed_drop, seed_ties, unit_retention
from mwt.merge_tensor import iso_matrix, ta_tensor, ties_tensor


class TaskArithmeticTest(unittest.TestCase):
    def test_one_hot_weights_return_that_run(self):
        t = torch.randn(4, 3, 5)
        for i in range(4):
            lam = [1.0 if k == i else 0.0 for k in range(4)]
            self.assertTrue(torch.equal(ta_tensor(t, lam), t[i]))

    def test_matches_the_inline_sum(self):  # merge_worker's former expression, kept bit-exact
        t = torch.randn(3, 7)
        lam = [0.3, 1.2, -0.5]
        self.assertTrue(torch.equal(ta_tensor(t, lam), sum(l * x for l, x in zip(lam, t))))


class TiesTest(unittest.TestCase):
    def test_trim_elect_disjoint_mean(self):
        t = torch.tensor([[3.0, -1.0, 0.5, 2.0],
                          [1.0, 2.0, -4.0, 0.1]])
        # density 0.5 keeps 2 of 4 per run: run 0 {3, 2}, run 1 {2, -4}
        out = ties_tensor(t, 0.5)
        # coord 0: only run 0 (3); coord 1: only run 1 (2); coord 2: only run 1 (-4); coord 3: only run 0 (2)
        self.assertTrue(torch.allclose(out, torch.tensor([3.0, 2.0, -4.0, 2.0])))

    def test_agreeing_runs_are_averaged_not_summed(self):
        t = torch.tensor([[2.0, 1.0], [4.0, -0.5]])
        out = ties_tensor(t, 1.0)
        # coord 0: both positive -> mean 3; coord 1: sum 0.5 > 0 elects +, only run 0 agrees -> 1
        self.assertTrue(torch.allclose(out, torch.tensor([3.0, 1.0])))

    def test_lam_scales(self):
        t = torch.randn(3, 10)
        self.assertTrue(torch.allclose(ties_tensor(t, 0.3, 2.0), 2.0 * ties_tensor(t, 0.3, 1.0)))

    def test_keeps_tensor_shape(self):
        self.assertEqual(ties_tensor(torch.randn(4, 6, 9), 0.2).shape, (6, 9))


class UnitRetentionTest(unittest.TestCase):
    def test_orthogonal_runs_get_one(self):
        for c in unit_retention([[2.0, 0.0], [0.0, 5.0]]):  # 1 up to the 1e-12 ridge
            self.assertAlmostEqual(c, 1.0, places=9)

    def test_correlated_runs_are_shrunk_and_clipped(self):
        c = unit_retention([[1.0, 0.5], [0.5, 1.0]])
        self.assertAlmostEqual(c[0], 2 / 3, places=6)
        self.assertEqual(unit_retention([[1.0, -0.9], [-0.9, 1.0]], cmax=1.5), [1.5, 1.5])

    def test_zero_run_gets_zero(self):
        self.assertEqual(unit_retention([[0.0, 0.0], [0.0, 1.0]])[0], 0.0)


class IsoTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.w0 = torch.randn(12, 8, dtype=torch.float64)

    def test_zero_updates_give_the_base(self):
        w, c, dw2 = iso_matrix(self.w0, [torch.zeros_like(self.w0)] * 2)
        self.assertTrue(torch.allclose(w, self.w0, atol=1e-10))
        self.assertEqual(c.tolist(), [0.0, 0.0])

    def test_keeps_the_base_spectrum(self):
        dws = [1e-2 * torch.randn_like(self.w0) for _ in range(3)]
        w, _, _ = iso_matrix(self.w0, dws)
        s0 = torch.linalg.svdvals(self.w0)
        self.assertTrue(torch.allclose(torch.linalg.svdvals(w), s0, atol=1e-8))


class SeedMergeTest(unittest.TestCase):
    cols = [[0.2, 0.1, -0.05], [0.0, 0.0, 0.3], [0.1, -0.4, 0.0]]

    def test_seed_ties(self):
        out = seed_ties(self.cols)
        self.assertAlmostEqual(out[0], 0.15)  # sum > 0: mean of 0.2, 0.1
        self.assertAlmostEqual(out[1], 0.3)
        self.assertAlmostEqual(out[2], -0.4)  # sum < 0: only -0.4 agrees
        self.assertAlmostEqual(seed_ties(self.cols, mean=False)[0], 0.3)

    def test_seed_drop(self):
        self.assertEqual(seed_drop(self.cols), [0.0, 0.3, 0.0])


if __name__ == "__main__":
    unittest.main()
