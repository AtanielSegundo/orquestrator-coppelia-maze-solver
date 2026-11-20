#!/usr/bin/python3
"""
Unit tests for TURNING_IS_UNSAFE (turn_clearance.turning_unsafe, Leg
straight=True, LiveMazeRunner._straight_leg).

Pinned: a side sonar at or under TURNING_IS_UNSAFE_SIDE_CM puts the kart in
the mode; there the leg is ONE drive_distance along the heading -- no turn,
no goto -- so the lateral offset is carried to the next cell, whose fresh
sonar reading decides: every side over the limit -> goto again; still close,
or nothing fresh to prove otherwise -> straight again.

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

from runner.constants import (TURNING_IS_UNSAFE_MAX_OFF_AXIS_DEG,   # noqa: E402
                              TURNING_IS_UNSAFE_SIDE_CM)
from runner.leg import Leg, run_heading                           # noqa: E402
from runner.live_maze_runner import LiveMazeRunner                # noqa: E402
from runner.turn_clearance import turning_unsafe                  # noqa: E402
from shadow import grid_heading_to_world_theta                    # noqa: E402
from test_leg import CELL, FakeKart, absolute_kw, center          # noqa: E402

LIMIT = TURNING_IS_UNSAFE_SIDE_CM
FRM, TO = (1, 1), (1, 2)
LEG_TH = grid_heading_to_world_theta(run_heading(FRM, TO))


class TestRule(unittest.TestCase):

    def test_at_the_limit_is_unsafe(self):
        self.assertEqual(turning_unsafe({"left": LIMIT, "right": 16.0}), ("left", LIMIT))

    def test_just_over_the_limit_is_safe(self):
        self.assertIsNone(turning_unsafe({"left": LIMIT + 0.1, "right": 16.0}))

    def test_closest_side_is_reported(self):
        self.assertEqual(turning_unsafe({"left": 3.5, "right": 2.0}), ("right", 2.0))

    def test_under_the_trusted_minimum_still_counts(self):
        self.assertEqual(turning_unsafe({"left": 1.0, "right": None}), ("left", 1.0))

    def test_no_echo_and_missing_are_not_close(self):
        self.assertIsNone(turning_unsafe({"left": 300.0, "right": None}))
        self.assertIsNone(turning_unsafe(None))


def drive(kart, leg, max_polls=200):
    for _ in range(max_polls):
        out = leg.poll(kart, kart.telemetry(), kart.x, kart.y)
        if out != "pending":
            return out
    raise AssertionError("leg never settled")


class TestStraightLeg(unittest.TestCase):

    def _kart(self, lateral=0.06, off_deg=0.0):
        x, y = center(FRM)
        left = LEG_TH + math.pi / 2
        return FakeKart(x + lateral * math.cos(left), y + lateral * math.sin(left),
                        LEG_TH + math.radians(off_deg))

    def test_one_drive_no_turn_no_goto(self):
        kart = self._kart()
        leg = Leg(FRM, TO, kart.theta, CELL, straight=True, **absolute_kw(TO, FRM))
        self.assertEqual(leg.phase, "straight")
        self.assertEqual(drive(kart, leg), "arrived")
        self.assertEqual([c[0] for c in kart.commands], ["drive_distance"])
        self.assertAlmostEqual(kart.commands[0][1], CELL, places=6)

    def test_lateral_offset_is_carried_not_turned_out(self):
        kart = self._kart(lateral=0.06)
        drive(kart, Leg(FRM, TO, kart.theta, CELL, straight=True, **absolute_kw(TO, FRM)))
        tx, ty = center(TO)
        left = LEG_TH + math.pi / 2
        lat = (kart.x - tx) * math.cos(left) + (kart.y - ty) * math.sin(left)
        along = (kart.x - tx) * math.cos(LEG_TH) + (kart.y - ty) * math.sin(LEG_TH)
        self.assertAlmostEqual(lat, 0.06, places=6)
        self.assertAlmostEqual(along, 0.0, places=6)

    def test_small_heading_error_still_covers_the_leg(self):
        kart = self._kart(lateral=0.0, off_deg=4.0)
        leg = Leg(FRM, TO, kart.theta, CELL, straight=True, **absolute_kw(TO, FRM))
        self.assertEqual(drive(kart, leg), "arrived")
        self.assertNotIn("turn", [c[0] for c in kart.commands])
        self.assertAlmostEqual(leg.shortfall, 0.0, places=6)

    def test_goto_leg_still_turns_toward_the_diagonal(self):
        """Without the mode: the goto the mode replaces."""
        kart = self._kart(lateral=0.06)
        drive(kart, Leg(FRM, TO, kart.theta, CELL, **absolute_kw(TO, FRM)))
        self.assertEqual(kart.commands[0][0], "goto")
        self.assertGreater(kart.turn1_sweep_deg, 10.0)


def runner(fresh=True, side_cm=None, unsafe=None):
    r = LiveMazeRunner.__new__(LiveMazeRunner)
    r._sonar_fresh = fresh
    r._side_cm = side_cm
    r.turning_unsafe = unsafe
    return r


class TestRunnerMode(unittest.TestCase):

    def test_close_side_enters_and_drives_straight(self):
        r = runner(side_cm={"left": 3.0, "right": 17.0})
        self.assertTrue(r._straight_leg(FRM, TO, False, LEG_TH))
        self.assertEqual(r.turning_unsafe, ("left", 3.0))

    def test_clear_sides_stay_on_goto(self):
        r = runner(side_cm={"left": 9.0, "right": 11.0})
        self.assertFalse(r._straight_leg(FRM, TO, False, LEG_TH))
        self.assertIsNone(r.turning_unsafe)

    def test_next_cell_over_the_margin_returns_to_goto(self):
        r = runner(side_cm={"left": 6.5, "right": 13.0}, unsafe=("left", 3.0))
        self.assertFalse(r._straight_leg(FRM, TO, False, LEG_TH))
        self.assertIsNone(r.turning_unsafe)

    def test_next_cell_still_close_stays_straight(self):
        r = runner(side_cm={"left": 4.0, "right": 15.0}, unsafe=("left", 3.0))
        self.assertTrue(r._straight_leg(FRM, TO, False, LEG_TH))
        self.assertEqual(r.turning_unsafe, ("left", 4.0))

    def test_no_fresh_reading_cannot_leave_the_mode(self):
        r = runner(fresh=False, side_cm={"left": 9.0, "right": 9.0}, unsafe=("left", 3.0))
        self.assertTrue(r._straight_leg(FRM, TO, False, LEG_TH))
        self.assertEqual(r.turning_unsafe, ("left", 3.0))

    def test_reverse_leg_is_left_alone_but_the_mode_stays(self):
        r = runner(side_cm={"left": 3.0, "right": 17.0})
        self.assertFalse(r._straight_leg(FRM, TO, True, LEG_TH))
        self.assertIsNotNone(r.turning_unsafe)

    def test_too_far_off_axis_falls_back_to_goto(self):
        r = runner(side_cm={"left": 3.0, "right": 17.0})
        wth = LEG_TH + math.radians(TURNING_IS_UNSAFE_MAX_OFF_AXIS_DEG + 5.0)
        self.assertFalse(r._straight_leg(FRM, TO, False, wth))


if __name__ == "__main__":
    unittest.main()
