"""mwt.es_client history helpers with a fake server (no network)."""
import json
import tempfile
import unittest

import _paths  # noqa: F401

from mwt.es_client import flat_update, load_gens, replay, unreplay


class FakeServer:
    """Keeps theta as {seed: coefficient}, the linear state the real worker keeps per seed."""

    def __init__(self):
        self.theta = {}

    def update(self, seeds, coeffs):
        for s, c in zip(seeds, coeffs):
            self.theta[s] = self.theta.get(s, 0.0) + c


class HistoryTest(unittest.TestCase):
    def setUp(self):
        self.f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
        for r in ({"kind": "eval", "gen": 0}, {"kind": "gen", "gen": 1, "seeds": [1, 2], "coeffs": [0.1, -0.2]},
                  {"kind": "gen", "gen": 2, "seeds": [3, 1], "coeffs": [0.3, 0.05]}, {"kind": "eval", "gen": 2}):
            self.f.write(json.dumps(r) + "\n")
        self.f.close()

    def test_load_and_flatten(self):
        self.assertEqual([r["gen"] for r in load_gens(self.f.name)], [1, 2])
        self.assertEqual([r["gen"] for r in load_gens(self.f.name, upto=1)], [1])
        self.assertEqual(flat_update(load_gens(self.f.name)), ([1, 2, 3, 1], [0.1, -0.2, 0.3, 0.05]))

    def test_replay_then_unreplay_restores_the_base(self):
        s = FakeServer()
        gens = load_gens(self.f.name)
        replay([s], gens)
        self.assertAlmostEqual(s.theta[1], 0.15)
        unreplay([s], gens)
        self.assertTrue(all(abs(v) < 1e-12 for v in s.theta.values()))


if __name__ == "__main__":
    unittest.main()
