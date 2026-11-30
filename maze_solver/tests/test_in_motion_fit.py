#!/usr/bin/python3
"""
IN_MOTION_SONAR_FIT (plan_todo.md step 3, runner/motion_fit.py): heading and
lateral from the side sonars recorded while a leg drives.

    cd maze_solver && python -m unittest discover -s tests -p "test_in_motion_fit.py"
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

import numpy as np                                                # noqa: E402

from runner.line_fit import FRONT, raytrace                       # noqa: E402
from runner.motion_fit import MotionFit, fit_leg, screen          # noqa: E402
from runner.side_sonar import sonar_bias_m                        # noqa: E402
from test_preplanned_line_fit import (A, B, CELL, FakeView, ROWS, COLS,  # noqa: E402
                                      origin, pose_in, view_with)


def leg_frames(view, err_deg=0.0, lateral=0.0, step=0.013, integer=True, turn=False):
    """Believed poses from A's centre to B's centre (no error in the belief)
    and the sonars read from the TRUE pose: heading off by err_deg, `lateral`
    to the left, rounded to whole cm like the kart's."""
    x0, y0, th = pose_in(A)
    err = math.radians(err_deg)
    bias = sonar_bias_m(CELL)
    frames = []
    if turn:   # a turn phase at the start: off-axis, must be dropped
        for k in range(5):
            frames.append(((x0, y0, th + math.radians(10 + 15 * k)), {"left": 40.0}))
    n = int(round(CELL / step))
    lx, ly = -math.sin(th), math.cos(th)
    for k in range(n + 1):
        d = k * step
        belief = (x0 + math.cos(th) * d, y0 + math.sin(th) * d, th)
        true = (x0 + math.cos(th + err) * d + lx * lateral,
                y0 + math.sin(th + err) * d + ly * lateral, th + err)
        vals = {}
        for tag in ("left", "right"):
            r, _h = raytrace(view, origin(), CELL, true, tag)
            if r is not None:
                cm = (r + bias) * 100.0
                vals[tag] = float(round(cm)) if integer else cm
        frames.append((belief, vals))
    return frames, th


class TestFit(unittest.TestCase):
    def test_heading_from_integer_cm_while_moving(self):
        view = view_with(A, B)
        frames, th = leg_frames(view, err_deg=1.5)
        fit = fit_leg(view, origin(), CELL, frames, [A, B], th)
        self.assertIsNotNone(fit.heading, fit.summary())
        self.assertAlmostEqual(math.degrees(fit.heading), 1.5, delta=0.5)
        self.assertLess(math.degrees(fit.heading_sigma), 1.5)

    def test_lateral_where_the_kart_stops(self):
        view = view_with(A, B)
        frames, th = leg_frames(view, lateral=0.02)
        fit = fit_leg(view, origin(), CELL, frames, [A, B], th)
        self.assertIsNotNone(fit.lateral, fit.summary())
        self.assertAlmostEqual(fit.lateral, 0.02, delta=0.008)
        rows = fit.rows()
        self.assertEqual([r.axis for r in rows], ["th", "lat"])

    def test_turn_frames_are_dropped(self):
        view = view_with(A, B)
        frames, th = leg_frames(view, err_deg=1.0, turn=True)
        fit = fit_leg(view, origin(), CELL, frames, [A, B], th)
        self.assertEqual(fit.frames, len(frames) - 5)
        self.assertIsNotNone(fit.heading)

    def test_open_sides_give_nothing(self):
        view = FakeView(ROWS, COLS, [])
        frames, th = leg_frames(view)
        fit = fit_leg(view, origin(), CELL, frames, [A, B], th)
        self.assertEqual(fit.rows(), [])

    def test_only_the_cell_with_walls_counts(self):
        view = view_with(B)                       # A is open on both sides
        frames, th = leg_frames(view, err_deg=-1.0)
        fit = fit_leg(view, origin(), CELL, frames, [A, B], th)
        self.assertEqual([c.cell for c in fit.cells if c.lines], [B])
        # Half a box of whole-cm readings: a poor heading, but an honest sigma.
        self.assertLess(abs(fit.heading - math.radians(-1.0)), 2.0 * fit.heading_sigma)
        self.assertGreater(math.degrees(fit.heading_sigma), 1.0)


class TestScreen(unittest.TestCase):
    """IN_MOTION_SINGLE_LINE_MAX_DEG (the 2026-11-28 -10.3 deg from one side)."""

    def fit(self, deg, lines):
        return MotionFit(heading=math.radians(deg), heading_sigma=math.radians(2.9),
                         lines_n=lines)

    def test_one_line_big_claim_is_suspect(self):
        f = screen(self.fit(-10.3, 1), 5.0)
        self.assertIsNone(f.heading)
        self.assertAlmostEqual(math.degrees(f.suspect), -10.3)
        self.assertEqual([r.axis for r in f.rows()], [])
        self.assertIn("implausivel", f.summary())

    def test_small_claim_or_two_lines_pass(self):
        self.assertIsNotNone(screen(self.fit(-3.0, 1), 5.0).heading)
        self.assertIsNotNone(screen(self.fit(-10.3, 2), 5.0).heading)
        self.assertIsNotNone(screen(self.fit(-10.3, 1), 0.0).heading)     # off

    def test_fit_leg_screens(self):
        view = view_with(B)                       # one cell, both sides: 2 lines
        frames, th = leg_frames(view, err_deg=1.0)
        fit = fit_leg(view, origin(), CELL, frames, [A, B], th)
        self.assertEqual(fit.lines_n, sum(len(c.lines) for c in fit.cells))


if __name__ == "__main__":
    unittest.main()
