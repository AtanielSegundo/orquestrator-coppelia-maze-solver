#!/usr/bin/python3
"""
tools/simulated_real_based_model.py: the real-run-based simulator still runs
the real correction code end to end, legacy and fused, on two logged routes.

    cd maze_solver && python -m unittest discover -s tests -p "test_simulated_model.py"
"""
import io
import os
import sys
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
MAZE_SOLVER = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MAZE_SOLVER, "tools"))

with redirect_stdout(io.StringIO()):
    import simulated_real_based_model as S                      # noqa: E402


class TestSimulator(unittest.TestCase):
    def setUp(self):
        self.routes = S.ROUTES
        S.ROUTES = self.routes[:2]

    def tearDown(self):
        S.ROUTES = self.routes

    def test_log_is_parsed(self):
        self.assertGreaterEqual(len(self.routes), 10)
        t = S.log_targets()
        self.assertAlmostEqual(t["short_mean"], 0.83, delta=0.05)

    def test_legacy_and_fusion_run(self):
        m = S.Model.load()
        for cfg in (S.Config(), S.Config("f", fusion=True, cone=True, in_motion=True),
                    S.Config("m", fusion=True, memory=True)):
            st, _ = S.simulate(m, cfg, reps=1, seed=0)
            self.assertTrue(st["errors"])
            e = S.error_metrics(st)
            self.assertLess(e["lat_rms"], 30.0)


if __name__ == "__main__":
    unittest.main()
