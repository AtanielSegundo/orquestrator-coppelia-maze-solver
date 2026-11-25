#!/usr/bin/python3
"""
SONAR_CONE_MODEL (plan_todo.md step 4, runner/sonar_cone.py): a box corner
inside the cone is reported as that, not as a wrong wall; with the belief's
sigma the limits widen to drift the estimator expects.

    cd maze_solver && python -m unittest discover -s tests -p "test_sonar_cone.py"
"""
import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
MAZE_SOLVER = os.path.dirname(HERE)
REPO = os.path.dirname(MAZE_SOLVER)
sys.path.insert(0, REPO)
sys.path.insert(0, MAZE_SOLVER)

from runner.constants import SIDE_SONAR_OFFSET_M                 # noqa: E402
from runner.line_fit import neighbour_along, raytrace             # noqa: E402
from runner.side_sonar import judge_side, sonar_bias_m            # noqa: E402
from runner.sonar_cone import cone_range, wide_limit              # noqa: E402
from test_preplanned_line_fit import (A, B, CELL, FakeView, ROWS, COLS,  # noqa: E402
                                      beside, origin, pose_in)


def corner_view():
    """Left of A open, a wall two cells to A's left (what the axis ray sees),
    and a box left of B, whose corner the cone catches near A's front edge."""
    _x, _y, th = pose_in(A)
    far = neighbour_along(origin(), CELL, beside(A)[0], "left", th)
    return FakeView(ROWS, COLS, [far, beside(B)[0]])


class TestCone(unittest.TestCase):
    def test_corner_reading_is_a_corner_not_a_wrong_wall(self):
        view = corner_view()
        x, y, th = pose_in(A, back=-0.14)            # 14 cm into A, near B
        beam = th + math.pi / 2
        cone, _cell = cone_range(view, origin(), CELL, x, y, beam, 0.65, SIDE_SONAR_OFFSET_M)
        ray, _h = raytrace(view, origin(), CELL, (x, y, th), "left")
        self.assertLess(cone, ray - 0.05)
        measured = (cone + sonar_bias_m(CELL)) * 100.0
        plain = judge_side(view, origin(), CELL, x, y, th, "left", [measured])
        self.assertIn("parede errada", plain.reason)
        coned = judge_side(view, origin(), CELL, x, y, th, "left", [measured], cone=True)
        self.assertIn("quina", coned.reason)
        self.assertFalse(coned.usable)

    def test_cone_changes_nothing_on_a_plain_wall(self):
        view = FakeView(ROWS, COLS, beside(A))
        x, y, th = pose_in(A)
        ray, _h = raytrace(view, origin(), CELL, (x, y, th), "left")
        measured = (ray + sonar_bias_m(CELL)) * 100.0
        a = judge_side(view, origin(), CELL, x, y, th, "left", [measured])
        b = judge_side(view, origin(), CELL, x, y, th, "left", [measured], cone=True)
        self.assertEqual(a, b)


class TestWideGate(unittest.TestCase):
    def reading(self, sigma):
        view = FakeView(ROWS, COLS, beside(A))
        x, y, th = pose_in(A)
        ray, _h = raytrace(view, origin(), CELL, (x, y, th), "left")
        measured = (ray + sonar_bias_m(CELL) + 0.12) * 100.0     # 12 cm long
        bs = None if sigma is None else (lambda beam: sigma)
        return judge_side(view, origin(), CELL, x, y, th, "left", [measured],
                          belief_sigma=bs)

    def test_fixed_limits_without_the_estimator(self):
        r = self.reading(None)
        self.assertTrue(r.usable and r.big and not r.wide)      # pair only, as before

    def test_lost_belief_takes_the_reading_alone(self):
        r = self.reading(0.06)
        self.assertTrue(r.usable and r.wide and not r.big)

    def test_confident_belief_keeps_the_fixed_limit(self):
        r = self.reading(0.005)
        self.assertTrue(r.big and not r.wide)

    def test_hard_cap(self):
        self.assertEqual(wide_limit(lambda b: 1.0, 0.0, 0.08), 0.25)
        self.assertEqual(wide_limit(None, 0.0, 0.08), 0.08)


if __name__ == "__main__":
    unittest.main()
