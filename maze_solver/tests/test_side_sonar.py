#!/usr/bin/python3
"""
Unit tests for the side-sonar pose correction (runner/side_sonar.py).

Pinned: with walls on both sides the lateral offset is the HALF-DIFFERENCE of
the two residuals, so an error both sides share (mounting bias, a corridor a
bit narrower than the map) cancels instead of moving the belief; a pair that
disagrees about the corridor falls back to the far side; one side alone keeps
the old rule and sign.

The end-to-end cases keep the kart's TRUE pose apart from the BELIEVED one:
the sonars read from the truth, the fix only sees the belief, and the belief
plus the anchor shift must land on the truth.

    cd maze_solver && python -m unittest discover -s tests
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

import Coppelia.helpers as cop                                    # noqa: E402
from runner.constants import (                                    # noqa: E402
    SIDE_SONAR_OFFSET_M, SIDE_SONAR_PAIR_MAX_COMMON_M, SIDE_SONAR_SAMPLES,
    SIDE_SONAR_SETTLE_S,
)
from runner.range_fix import predict_range                        # noqa: E402
from runner.side_sonar import (                                   # noqa: E402
    SideReading, SideSonarFix, combine, sonar_bias_m,
)
from test_obstacle_confirm import Clock                           # noqa: E402
from test_range_fix import FakeView                               # noqa: E402

CELL = 0.30


def reading(tag, measured, expected):
    return SideReading(tag, +1 if tag == "left" else -1, measured, expected,
                       cell=(0, 0))


class TestCombine(unittest.TestCase):

    def test_pair_uses_the_half_difference(self):
        # Arrival #6 of the 2026-11-11 run: E 7.0 (map 10.1), D 11.0 (map 9.9).
        fix = combine([reading("left", 7.0, 10.1), reading("right", 11.0, 9.9)])
        self.assertEqual(fix.tag, "both")
        # r_left = -3.1, r_right = +1.1 -> 2.1 cm further left than believed,
        # with -1.0 cm both sides share.
        self.assertAlmostEqual(fix.offset_m, 0.021, places=6)
        self.assertAlmostEqual(fix.common_m, -0.010, places=6)

    def test_common_error_alone_moves_nothing(self):
        """Both sides 1 cm short: the kart is centred, the map is off."""
        fix = combine([reading("left", 9.0, 10.0), reading("right", 9.0, 10.0)])
        self.assertEqual(fix.tag, "both")
        self.assertAlmostEqual(fix.offset_m, 0.0, places=9)

    def test_single_sides_keep_the_old_sign(self):
        # Left reads 2 cm more than the map: the kart is 2 cm to the RIGHT.
        left = combine([reading("left", 12.0, 10.0),
                        SideReading("right", -1, 70.0, reason="alem do confiavel")])
        self.assertEqual(left.tag, "left")
        self.assertAlmostEqual(left.offset_m, -0.02, places=9)
        # Right reads 2 cm more than the map: the kart is 2 cm to the LEFT.
        right = combine([SideReading("left", +1, reason="sem leitura"),
                         reading("right", 12.0, 10.0)])
        self.assertEqual(right.tag, "right")
        self.assertAlmostEqual(right.offset_m, +0.02, places=9)

    def test_inconsistent_pair_falls_back_to_the_far_side(self):
        # Common part -5 cm: one side is not seeing the wall the map has.
        common = SIDE_SONAR_PAIR_MAX_COMMON_M + 0.01
        fix = combine([reading("left", 10.0 - 2 * common * 100, 10.0),
                       reading("right", 40.0, 40.0)])
        self.assertEqual(fix.tag, "right")       # measured more
        self.assertAlmostEqual(fix.offset_m, 0.0, places=9)
        self.assertIn("par inconsistente", fix.note)

    def test_nothing_usable(self):
        self.assertIsNone(combine([SideReading("left", +1, reason="x"),
                                   SideReading("right", -1, reason="y")]))


class SonarKart:
    """KartLink stand-in: side sonars read from the TRUE pose, with a common
    error added to both and the real sensor bias."""

    def __init__(self, view, origin, true_pose, common_cm=0.0, only=None):
        self.view, self.origin = view, origin
        self.x, self.y, self.th = true_pose
        self.common_cm = common_cm
        self.only = only
        self.ts = 0.0
        self.commands = []

    def _read(self, sign):
        expected, _ = predict_range(self.view, self.origin, CELL, self.x, self.y,
                                    self.th + sign * math.pi / 2, 1.0,
                                    sensor_offset_m=SIDE_SONAR_OFFSET_M)
        if expected is None:
            return 300.0
        return (expected + sonar_bias_m(CELL)) * 100.0 + self.common_cm

    def sonar_telemetry(self):
        self.ts += 0.066
        sonar = {}
        for tag, sign in (("left", +1), ("right", -1)):
            cm = self._read(sign) if self.only in (None, tag) else 300.0
            sonar[tag] = {"cm": cm, "healthy": True}
        return self.ts, sonar, True

    def turn(self, angle_deg, speed=1.0):
        self.commands.append(("turn", angle_deg))


def corridor():
    """3 x 5 grid: rows 0 and 2 walls, row 1 open -- a corridor along it."""
    walls = {(r, c) for r in (0, 2) for c in range(5)}
    view = FakeView(3, 5, walls)
    origin = cop.maze_origin(3, 5, (0.0, 0.0, 0.0), CELL)
    x0, y0, _ = cop.cell_to_world(origin, CELL, (1, 1))
    x1, y1, _ = cop.cell_to_world(origin, CELL, (1, 3))
    th = math.atan2(y1 - y0, x1 - x0)
    x, y, _ = cop.cell_to_world(origin, CELL, (1, 2))
    return view, origin, (x, y, th)


def run_fix(view, origin, kart, belief):
    clock = Clock()
    fix = SideSonarFix(view, origin, CELL, kart, *belief, turn_to=None,
                       clock=clock.monotonic)
    for _ in range(10 * SIDE_SONAR_SAMPLES):
        clock.now += SIDE_SONAR_SETTLE_S
        if fix.poll({"goal_active": False}, *belief) == "done":
            return fix
    raise AssertionError("side sonar fix never finished")


def lateral_error(truth, belief, shift):
    """Believed-minus-true, along the left of the heading, after the shift."""
    th = truth[2]
    ex = belief[0] + shift[0] - truth[0]
    ey = belief[1] + shift[1] - truth[1]
    return -math.sin(th) * ex + math.cos(th) * ey


class TestSideSonarFix(unittest.TestCase):

    def setUp(self):
        self.view, self.origin, centre = corridor()
        x, y, th = centre
        # Truth 3 cm to the left of the centre line; belief on it.
        self.truth = (x - 0.03 * math.sin(th), y + 0.03 * math.cos(th), th)
        self.belief = centre

    def test_pair_lands_on_the_truth_despite_a_common_error(self):
        kart = SonarKart(self.view, self.origin, self.truth, common_cm=-1.0)
        fix = run_fix(self.view, self.origin, kart, self.belief)
        self.assertTrue(fix.lateral_ok)
        self.assertEqual(fix.used[0][1].tag, "both")
        self.assertIsNotNone(fix.anchor_shift)
        err = lateral_error(self.truth, self.belief, fix.anchor_shift)
        self.assertAlmostEqual(err, 0.0, delta=0.001)
        self.assertIn("sonares E-D (comum -1.0 cm)", fix.summary())

    def test_one_side_still_absorbs_the_common_error(self):
        """What the pair fixes: alone, the right sonar folds the -1 cm the
        sides share into the pose."""
        kart = SonarKart(self.view, self.origin, self.truth, common_cm=-1.0,
                         only="right")
        fix = run_fix(self.view, self.origin, kart, self.belief)
        self.assertEqual(fix.used[0][1].tag, "right")
        err = lateral_error(self.truth, self.belief, fix.anchor_shift)
        self.assertAlmostEqual(abs(err), 0.010, delta=0.001)

    def test_single_side_without_bias_lands_on_the_truth(self):
        for side in ("left", "right"):
            with self.subTest(side=side):
                kart = SonarKart(self.view, self.origin, self.truth, only=side)
                fix = run_fix(self.view, self.origin, kart, self.belief)
                self.assertEqual(fix.used[0][1].tag, side)
                err = lateral_error(self.truth, self.belief, fix.anchor_shift)
                self.assertAlmostEqual(err, 0.0, delta=0.001)


if __name__ == "__main__":
    unittest.main()
