"""mwt.fura: the FuRA-S block layout shared by the vLLM worker, the BP trainer and the merges (torch, CPU)."""
import unittest

import _paths  # noqa: F401
import torch

from mwt.fura import HF_FUSED, block_delta, block_layout, block_svd


class LayoutTest(unittest.TestCase):
    def test_o_proj_is_blocked_per_head(self):
        self.assertEqual(block_layout("o_proj", 2048, 128), (16, 128))

    def test_other_projections_use_closest_factor_pair(self):
        # MAI-UI-2B: hidden 2048, intermediate 6144
        self.assertEqual(block_layout("qkv_proj", 2048, 128), (32, 64))
        self.assertEqual(block_layout("down_proj", 6144, 128), (64, 96))
        for proj, n in (("q_proj", 2048), ("down_proj", 6144), ("gate_up_proj", 2048)):
            n_blk, b = block_layout(proj, n, 128)
            self.assertEqual(n_blk * b, n)

    def test_fused_row_order(self):  # vLLM's fused weights stack q, k, v and gate, up in this order
        self.assertEqual(HF_FUSED["qkv_proj"], ("q_proj", "k_proj", "v_proj"))
        self.assertEqual(HF_FUSED["gate_up_proj"], ("gate_proj", "up_proj"))


class BlockSvdTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.w = torch.randn(24, 6 * 4)

    def test_singular_values_rebuild_the_matrix(self):
        u, s, vh = block_svd(self.w, 6, 4)
        self.assertEqual(tuple(s.shape), (6, 4))
        self.assertTrue(torch.allclose(block_delta(u, s, vh), self.w, atol=1e-5))

    def test_zero_residual_is_zero(self):
        u, s, vh = block_svd(self.w, 6, 4)
        self.assertEqual(float(block_delta(u, torch.zeros_like(s), vh).abs().max()), 0.0)

    def test_residual_only_touches_its_block(self):
        u, s, vh = block_svd(self.w, 6, 4)
        c = torch.zeros_like(s)
        c[2, 0] = 1.0
        d = block_delta(u, c, vh)
        self.assertEqual(float(d[:, :8].abs().max()), 0.0)
        self.assertEqual(float(d[:, 12:].abs().max()), 0.0)
        self.assertGreater(float(d[:, 8:12].abs().max()), 0.0)


class BpLayerTest(unittest.TestCase):
    """methods/bp.FuraLinear (HF side) uses the same layout as workers/fura_worker (vLLM side)."""

    def test_fura_linear_starts_at_the_base_and_moves_singular_values(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("bp", _paths.MWT_DIR / "methods" / "bp.py")
        bp = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(bp)
        except ImportError as e:  # transformers missing: not the fura venv
            self.skipTest(str(e))
        lin = torch.nn.Linear(12, 8, bias=False)
        fl = bp.FuraLinear(lin, 3, 4)
        x = torch.randn(5, 12)
        self.assertTrue(torch.allclose(fl(x), lin(x), atol=1e-5))
        with torch.no_grad():
            fl.t[1, 2] = 0.5
        u, s, vh = block_svd(lin.weight.data, 3, 4)
        expect = lin.weight.data.float() + block_delta(u, s.abs() * fl.t.detach(), vh)
        self.assertTrue(torch.allclose(fl.weight_now().float(), expect, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
