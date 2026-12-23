"""Entropic weights, PUCT archive, and smoke runs of discovery_es (chain / puct) with fake servers and episodes."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mwt.archive import Archive  # noqa: E402
from mwt.entropic import _kl_uniform, entropic  # noqa: E402


class DiscoveryTest(unittest.TestCase):
    def test_entropic(self):
        r = np.array([0, 0, 0, 0.25, 0, 0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.25])
        q, beta, v = entropic(r)
        self.assertLess(abs(_kl_uniform(q) - math.log(2)), 1e-6)
        self.assertTrue(np.isclose(q.sum(), 1))
        self.assertTrue(q[5] > q[3] > q[0] and r.mean() < v < r.max())
        q2, _, v2 = entropic(3 * r + 1)  # affine invariance
        self.assertTrue(np.allclose(q, q2, atol=1e-6))
        self.assertLess(abs(v2 - (3 * v + 1)), 1e-6)
        q, beta, v = entropic(np.zeros(16))
        self.assertEqual(beta, 0)
        self.assertTrue(np.allclose(q, 1 / 16))
        q, beta, v = entropic(np.array([1.0] * 9 + [0.0] * 7))
        self.assertTrue(math.isinf(beta) and v == 1.0)

    def test_archive(self):
        a = Archive(0.0)
        self.assertEqual(a.select().sid, 0)
        a.backup(a.states[0], [0, 0, 0.25, 0])
        t = a.add([], 0.1, 0, "tilt")
        b = a.add([], 0.25, 0, "member")
        self.assertEqual(a.states[0].n, 1)
        self.assertEqual(a.T, 1)
        s = a.select()
        self.assertIn(s.sid, (t.sid, b.sid))
        a.backup(b, [0, 0, 0, 0])
        self.assertEqual(a.states[b.sid].Q(a.gamma), 0)
        self.assertEqual(a.states[0].n, 2)
        self.assertEqual(a.incumbent().sid, 0)

    def _run_smoke(self, select: str):
        import methods.discovery.discovery_es as M

        thetas, vecs = {}, {}
        target = np.array([1, -1, 0, 0, 1, 0, 0, 0.0])
        vec = lambda sd: vecs.setdefault(sd, np.random.default_rng(sd).normal(size=8))

        class FakeServer:
            def __init__(self, url):
                self.url = url
                thetas[url] = np.zeros(8)

            def init(self, scope):
                return {"dim": 8}

            def update(self, seeds, coeffs):
                for s, c in zip(seeds, coeffs):
                    thetas[self.url] += c * vec(s)

        class Ep:
            def __init__(self, r):
                self.r = r

            def record(self):
                return {"task": "T", "ok": True, "success": float(self.r > 0.6), "partial": self.r, "steps": 5, "error": ""}

        class FakePool:
            def __init__(self, envs, root, max_step):
                self.envs = envs

            def run(self, jobs, url, tag, kind, envs=None):
                return [Ep(float(1 / (1 + np.exp(-3 * thetas[url] @ target)))) for _ in jobs]

            def budget(self):
                return {}

        orig_srv, orig_pool, orig_argv = M.EsServer, M.EpisodePool, sys.argv
        try:
            M.EsServer, M.EpisodePool = FakeServer, FakePool
            with tempfile.TemporaryDirectory() as out:
                sys.argv = ["x", "--task", "T", "--select", select, "--sigma", "0.3", "--servers", "a,b",
                            "--envs", "e1,e2,e3,e4", "--budget", "640", "--out", out]
                M.main()
                for th in thetas.values():
                    self.assertTrue(np.allclose(th, 0), th)
                recs = [json.loads(l) for l in open(f"{out}/history.jsonl")]
                ev = [r for r in recs if r["kind"] == "eval"]
                self.assertGreater(ev[-1]["episodes"][0]["partial"], ev[0]["episodes"][0]["partial"])
        finally:
            M.EsServer, M.EpisodePool, sys.argv = orig_srv, orig_pool, orig_argv

    def test_discovery_chain(self):
        self._run_smoke("chain")

    def test_discovery_puct(self):
        self._run_smoke("puct")


if __name__ == "__main__":
    unittest.main()
