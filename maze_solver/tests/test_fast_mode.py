#!/usr/bin/python3
"""
Unit tests for FAST_MODE (runner/sonar_service.py, the fast path of
runner/side_sonar.py, runner/clearance_nb.py, the runner's arrival changes).

Pinned:
  * the service tags frames moving/still from the odometry and hands out only
    still frames of the current still window;
  * a fast measurement uses the frames already buffered: a session that
    starts late finishes at once, where the standard one settles and samples
    again -- and both correct the pose the same;
  * a cell whose next leg turns measures once, after the turn;
  * the turn is checked over an envelope of poses: a turn the belief alone
    calls clear gets a clearing move when a pose of the envelope would touch,
    and the kart turns right after it, without measuring in between;
  * the runner skips the physical recentring and the arrival measurement.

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

import numpy as np                                                # noqa: E402

import Coppelia.helpers as cop                                    # noqa: E402
from runner import clearance_nb as nb                             # noqa: E402
from runner.constants import (FAST_SAMPLES, FAST_SETTLE_S,        # noqa: E402
                              SIDE_SONAR_OFFSET_M)
from runner.fast_mode import is_fast, set_fast                    # noqa: E402
from runner.live_maze_runner import LiveMazeRunner                # noqa: E402
from runner.range_fix import predict_range                        # noqa: E402
from runner.side_sonar import SonarFix, sonar_bias_m              # noqa: E402
from runner.sonar_service import SonarService                     # noqa: E402
from runner.turn_clearance import clearing_move, turn_hits        # noqa: E402
from test_range_fix import FakeView                               # noqa: E402

CELL = 0.30
FRAME_HZ = 15.0
POLL_DT = 1.0 / 60.0


class Clock:
    def __init__(self, now=100.0):
        self.now = now

    def __call__(self):
        return self.now


class SimLink:
    """The kart: telemetry frames at 15 Hz (a new `ts` per frame), sonars read
    from the TRUE pose, odometry = truth, a move active for a while and its
    displacement applied when it ends."""

    def __init__(self, view, origin, pose, clock):
        self.view, self.origin, self.clock = view, origin, clock
        self.x, self.y, self.th = pose
        self.move_end = None
        self._pending = None
        self.commands = []

    def update(self):
        if self.move_end is not None and self.clock() >= self.move_end:
            self.x, self.y, self.th = self._pending
            self.move_end = None

    def pose(self):
        return self.x, self.y, self.th

    def _read(self, beam):
        r, _ = predict_range(self.view, self.origin, CELL, self.x, self.y, beam, 1.0,
                             sensor_offset_m=SIDE_SONAR_OFFSET_M, border_is_wall=True)
        return 300.0 if r is None else (r + sonar_bias_m(CELL)) * 100.0

    # -- KartLink surface --
    def sonar_telemetry(self):
        ts = int(self.clock() * FRAME_HZ)
        sonar = {"left": {"cm": self._read(self.th + math.pi / 2), "healthy": True},
                 "right": {"cm": self._read(self.th - math.pi / 2), "healthy": True}}
        return ts, sonar, True

    def drive_telemetry(self):
        return {"goal_active": self.move_end is not None}

    def latest(self):
        return (self.x, self.y, self.th), (0.0, 0.0)

    def turn(self, angle_deg, speed=1.0):
        self.commands.append(("turn", angle_deg))
        self._pending = (self.x, self.y, self.th + math.radians(angle_deg))
        self.move_end = self.clock() + 0.3 + abs(angle_deg) / 90.0 * 0.6

    def drive_distance(self, d, speed=0.2):
        self.commands.append(("drive_distance", d))
        self._pending = (self.x + d * math.cos(self.th), self.y + d * math.sin(self.th),
                         self.th)
        self.move_end = self.clock() + 0.3 + abs(d) / 0.12


def corridor():
    """3 x 5: rows 0 and 2 walls, the kart in (1, 2) facing along row 1."""
    walls = {(r, c) for r in (0, 2) for c in range(5)}
    view = FakeView(3, 5, walls)
    origin = cop.maze_origin(3, 5, (0.0, 0.0, 0.0), CELL)
    x, y, _ = cop.cell_to_world(origin, CELL, (1, 2))
    nx, ny, _ = cop.cell_to_world(origin, CELL, (1, 3))
    return view, origin, (x, y, math.atan2(ny - y, nx - x))


def run(fix, link, svc, clock, belief_offset=(0.0, 0.0), limit=10.0):
    """Poll like the runner (60 Hz), the service ingesting every tick.
    Returns the time the session took."""
    t0 = clock.now
    while clock.now - t0 < limit:
        link.update()
        svc.ingest()
        x, y, th = link.pose()
        if fix.poll(link.drive_telemetry(), x + belief_offset[0], y + belief_offset[1],
                    th) == "done":
            return clock.now - t0
        clock.now += POLL_DT
    raise AssertionError("session never finished")


def idle(link, svc, clock, seconds):
    end = clock.now + seconds
    while clock.now < end:
        link.update()
        svc.ingest()
        clock.now += POLL_DT


class FastOn(unittest.TestCase):
    def setUp(self):
        self._was = is_fast()
        set_fast(True)

    def tearDown(self):
        set_fast(self._was)


# -- the service ----------------------------------------------------------------
class ScriptLink:
    def __init__(self):
        self.ts, self.pose, self.active, self.left, self.fresh = 0, (0.0, 0.0, 0.0), False, 10.0, True

    def sonar_telemetry(self):
        return self.ts, {"left": {"cm": self.left, "healthy": True}}, self.fresh

    def drive_telemetry(self):
        return {"goal_active": self.active}

    def latest(self):
        return self.pose, (0.0, 0.0)


class TestSonarService(unittest.TestCase):

    def setUp(self):
        self.clock = Clock()
        self.link = ScriptLink()
        self.svc = SonarService(self.link, clock=self.clock)

    def frame(self, **kw):
        for k, v in kw.items():
            setattr(self.link, k, v)
        self.link.ts += 1
        self.clock.now += 1 / 15
        self.assertTrue(self.svc.ingest())

    def test_same_ts_is_one_frame(self):
        self.frame()
        self.assertFalse(self.svc.ingest())

    def test_still_window_starts_at_the_first_still_frame(self):
        self.frame(active=True)
        self.assertIsNone(self.svc.still_since)
        self.frame(active=False, pose=(0.05, 0.0, 0.0))     # pose jumped: moving
        self.assertIsNone(self.svc.still_since)
        self.frame()
        t_still = self.clock.now
        self.frame()
        self.assertEqual(self.svc.still_since, t_still)

    def test_only_still_frames_of_the_current_window(self):
        self.frame(left=30.0)
        self.frame(left=31.0)
        self.frame(active=True, left=50.0)                   # a move ends the window
        self.frame(active=False, pose=(0.1, 0.0, 0.0))
        for cm in (9.0, 10.0, 11.0, 12.0):
            self.frame(left=cm)
        vals, n = self.svc.values_after(0.0, 3)
        self.assertEqual(n, 3)
        self.assertEqual(vals["left"], [10.0, 11.0, 12.0])  # the latest three
        self.assertEqual(self.svc.medians_after(0.0, 3)["left"], 11.0)
        self.assertIsNone(self.svc.medians_after(0.0, 5))

    def test_dead_sensors_give_no_values(self):
        self.frame(fresh=False)
        vals, n = self.svc.values_after(0.0, 1)
        self.assertEqual((n, vals["left"]), (1, []))

    def test_thread_runs_and_stops(self):
        svc = SonarService(self.link, period_s=0.001).start()
        self.link.ts += 1
        import time
        time.sleep(0.05)
        svc.stop()
        self.assertGreaterEqual(len(svc.frames_after(0.0)), 1)
        self.assertEqual(svc.errors, 0)


# -- the sonar session ------------------------------------------------------------
class TestFastMeasurement(FastOn):

    def _arrival(self, fast, late_s):
        view, origin, centre = corridor()
        x, y, th = centre
        truth = (x - 0.02 * math.sin(th), y + 0.02 * math.cos(th), th)   # 2 cm left
        clock = Clock()
        link = SimLink(view, origin, truth, clock)
        svc = SonarService(link, clock=clock)
        idle(link, svc, clock, late_s)            # kart stopped; runner busy elsewhere
        fix = SonarFix(view, origin, CELL, link, *truth, clock=clock,
                       service=svc if fast else None)
        took = run(fix, link, svc, clock, belief_offset=(x - truth[0], y - truth[1]))
        return fix, took

    def test_late_session_uses_the_buffered_frames(self):
        fast, t_fast = self._arrival(True, late_s=0.4)
        slow, t_slow = self._arrival(False, late_s=0.4)
        self.assertTrue(fast.fast)
        self.assertLess(t_fast, 0.05)
        self.assertGreater(t_slow, 0.6)
        self.assertEqual(len(fast.measurements), 1)

    def test_session_right_at_the_stop_waits_only_the_still_window(self):
        fast, t_fast = self._arrival(True, late_s=0.0)
        slow, t_slow = self._arrival(False, late_s=0.0)
        self.assertLess(t_fast, FAST_SETTLE_S + (FAST_SAMPLES + 2) / FRAME_HZ)
        self.assertLess(t_fast, t_slow)

    def test_fast_corrects_like_the_standard_one(self):
        fast, _ = self._arrival(True, late_s=0.4)
        slow, _ = self._arrival(False, late_s=0.4)
        self.assertTrue(fast.lateral_ok and slow.lateral_ok)
        self.assertAlmostEqual(fast.anchor_shift[0], slow.anchor_shift[0], places=4)
        self.assertAlmostEqual(fast.anchor_shift[1], slow.anchor_shift[1], places=4)
        self.assertAlmostEqual(math.hypot(*fast.anchor_shift), 0.02, delta=0.002)

    def test_off_means_standard_even_with_a_service(self):
        set_fast(False)
        view, origin, centre = corridor()
        clock = Clock()
        link = SimLink(view, origin, centre, clock)
        fix = SonarFix(view, origin, CELL, link, *centre, clock=clock,
                       service=SonarService(link, clock=clock))
        self.assertFalse(fix.fast)


class TestTurnOnce(FastOn):

    def _preleg(self, fast):
        view, origin, centre = corridor()
        clock = Clock()
        link = SimLink(view, origin, centre, clock)
        svc = SonarService(link, clock=clock)
        idle(link, svc, clock, 0.4)
        turn_to = centre[2] + math.pi / 2
        # What the runner passes: FAST measures after the turn only.
        fix = SonarFix(view, origin, CELL, link, *centre, turn_to=turn_to, clock=clock,
                       measure_first=not fast, service=svc if fast else None)
        took = run(fix, link, svc, clock)
        return fix, took, link

    def test_one_measurement_after_the_turn(self):
        fast, t_fast, link = self._preleg(True)
        slow, t_slow, _ = self._preleg(False)
        self.assertEqual(len(fast.measurements), 1)
        self.assertEqual(len(slow.measurements), 2)
        self.assertTrue(fast.turned)
        self.assertLess(t_fast, t_slow)
        # Centred in a corridor the envelope touches the side walls, which no
        # move along the heading clears: the belief turns clear, so no move.
        self.assertEqual([c[0] for c in link.commands], ["turn"])
        self.assertIsNotNone(fast.last_side_cm)


# -- the envelope -------------------------------------------------------------------
def wall_ahead():
    """The kart centred in (1, 1) facing (1, 2), a wall: a 90 deg turn clears
    it by ~2 mm from the centre, not from 2 cm closer."""
    view = FakeView(3, 4, {(1, 2)})
    origin = cop.maze_origin(3, 4, (0.0, 0.0, 0.0), CELL)
    x, y, _ = cop.cell_to_world(origin, CELL, (1, 1))
    nx, ny, _ = cop.cell_to_world(origin, CELL, (1, 2))
    return view, origin, (x, y, math.atan2(ny - y, nx - x))


class TestEnvelope(FastOn):

    def test_kernels_match_the_single_pose_geometry(self):
        view, origin, (x, y, th) = wall_ahead()
        for dx in (0.0, 0.004, 0.01, 0.03):
            for delta in (math.pi / 2, -math.pi / 2):
                px, py = x + dx * math.cos(th), y + dx * math.sin(th)
                one = np.array([[px, py, th]])
                with self.subTest(dx=dx, delta=delta):
                    self.assertEqual(
                        turn_hits(view, origin, CELL, px, py, th, delta) is None,
                        nb.envelope_turn_hits(view, origin, CELL, px, py, th, delta,
                                              poses=one) is None)
                    a = clearing_move(view, origin, CELL, px, py, th, delta)
                    b = nb.envelope_clearing_move(view, origin, CELL, px, py, th, delta,
                                                  poses=one)
                    self.assertEqual(a is None, b is None)
                    if a is not None:
                        self.assertAlmostEqual(a, b, places=9)

    def test_envelope_sees_what_the_belief_does_not(self):
        view, origin, (x, y, th) = wall_ahead()
        self.assertIsNone(turn_hits(view, origin, CELL, x, y, th, math.pi / 2))
        self.assertEqual(nb.envelope_turn_hits(view, origin, CELL, x, y, th, math.pi / 2),
                         (1, 2))
        d = nb.envelope_clearing_move(view, origin, CELL, x, y, th, math.pi / 2)
        self.assertIsNotNone(d)
        self.assertLess(d, 0.0)                       # backs away from the wall
        # ...and from there every pose of the envelope turns clear.
        bx, by = x + d * math.cos(th), y + d * math.sin(th)
        self.assertIsNone(nb.envelope_turn_hits(view, origin, CELL, bx, by, th,
                                                math.pi / 2))

    def test_fast_session_backs_off_then_turns_without_measuring(self):
        view, origin, centre = wall_ahead()
        clock = Clock()
        link = SimLink(view, origin, centre, clock)
        svc = SonarService(link, clock=clock)
        idle(link, svc, clock, 0.4)
        fix = SonarFix(view, origin, CELL, link, *centre, turn_to=centre[2] + math.pi / 2,
                       clock=clock, measure_first=False, service=svc)
        run(fix, link, svc, clock)
        kinds = [c[0] for c in link.commands]
        self.assertEqual(kinds, ["drive_distance", "turn"])
        self.assertLess(link.commands[0][1], 0.0)
        self.assertEqual(len(fix.measurements), 1)        # only after the turn

    def test_standard_session_turns_straight_away_here(self):
        set_fast(False)
        view, origin, centre = wall_ahead()
        clock = Clock()
        link = SimLink(view, origin, centre, clock)
        svc = SonarService(link, clock=clock)
        fix = SonarFix(view, origin, CELL, link, *centre, turn_to=centre[2] + math.pi / 2,
                       clock=clock, measure_first=False, service=svc)
        run(fix, link, svc, clock)
        self.assertEqual([c[0] for c in link.commands], ["turn"])


# -- the runner ------------------------------------------------------------------------
def stub_runner(path, plan_index=0, view=None, origin=None):
    r = LiveMazeRunner.__new__(LiveMazeRunner)
    r.plan_path = path
    r.plan_index = plan_index
    r._leg_max_cells = 2
    r._last_leg_reversed = False
    r._sonar_fresh = True
    r.link = object()
    r.view = view if view is not None else FakeView(4, 4)        # open: turns clear
    r.origin = origin if origin is not None else cop.maze_origin(4, 4, (0.0, 0.0, 0.0), CELL)
    r.cell_length = CELL
    r.turn_speed = 0.2
    r.sonar_service = None
    r.side_sonar = None
    r._preleg_for = None
    return r


class TestRunner(FastOn):
    PATH = [(1, 1), (1, 2), (2, 2)]

    def _wth(self, frm, to):
        from runner.leg import run_heading
        from shadow import grid_heading_to_world_theta
        return grid_heading_to_world_theta(run_heading(frm, to))

    def test_next_leg_turn(self):
        r = stub_runner(self.PATH, plan_index=1)
        wth = self._wth((1, 1), (1, 2))
        self.assertAlmostEqual(r._next_leg_turn_deg(wth), 90.0, places=6)
        r.plan_index = 2
        self.assertIsNone(r._next_leg_turn_deg(wth))

    def _pose(self, r, cell):
        x, y, _ = cop.cell_to_world(r.origin, CELL, cell)
        return x, y

    def test_arrival_before_a_turn_does_not_measure(self):
        r = stub_runner(self.PATH, plan_index=1)
        started = r._start_lateral(*self._pose(r, (1, 2)), self._wth((1, 1), (1, 2)))
        self.assertFalse(started)
        self.assertIsNone(r.side_sonar)
        self.assertFalse(r._sonar_fresh)            # the pre-leg session measures

    def test_skips_the_physical_recentring(self):
        r = stub_runner(self.PATH, plan_index=1)
        calls = []
        r._nearest_cell = lambda wx, wy: (1, 2)
        r._start_lateral = lambda *a: calls.append("lateral")
        r._continue_arrival = lambda: calls.append("continue")
        r._start_recenter = lambda *a: calls.append("recenter")
        r._begin_arrival("medida", 0.0, 0.0, 0.0)
        self.assertEqual(calls, ["lateral", "continue"])
        set_fast(False)
        calls.clear()
        r._begin_arrival("medida", 0.0, 0.0, 0.0)
        self.assertEqual(calls, ["recenter"])


if __name__ == "__main__":
    unittest.main()


# -- fixes after the 2026-11-13 run -------------------------------------------------
class ShortTurnLink(SimLink):
    """The first turn stops at `first` of what was commanded (hit a wall)."""

    def __init__(self, *a, first=0.45, **kw):
        super().__init__(*a, **kw)
        self.first = first

    def turn(self, angle_deg, speed=1.0):
        if self.first is not None:
            angle_deg, self.first = angle_deg * self.first, None
            self.commands.append(("turn-curto", angle_deg))
            self._pending = (self.x, self.y, self.th + math.radians(angle_deg))
            self.move_end = self.clock() + 0.4
            return
        super().turn(angle_deg, speed)


class TestShortTurnIsMeasured(FastOn):

    def test_turn_that_stops_short_is_measured_before_going_on(self):
        """(5,6): +90 commanded, +41 done -- the belief is measured then."""
        view, origin, centre = corridor()
        clock = Clock()
        link = ShortTurnLink(view, origin, centre, clock)
        svc = SonarService(link, clock=clock)
        idle(link, svc, clock, 0.4)
        fix = SonarFix(view, origin, CELL, link, *centre, turn_to=centre[2] + math.pi / 2,
                       clock=clock, measure_first=False, service=svc)
        run(fix, link, svc, clock)
        self.assertEqual(len(fix.measurements), 2)        # after the short one too
        self.assertIn("parou em", fix.summary())

    def test_planned_steps_still_skip_the_middle_measurement(self):
        view, origin, centre = corridor()
        clock = Clock()
        link = SimLink(view, origin, centre, clock)
        svc = SonarService(link, clock=clock)
        idle(link, svc, clock, 0.4)
        fix = SonarFix(view, origin, CELL, link, *centre, turn_to=centre[2] + math.pi,
                       clock=clock, measure_first=False, service=svc)
        run(fix, link, svc, clock)
        self.assertEqual([c[0] for c in link.commands], ["turn", "turn"])
        self.assertEqual(len(fix.measurements), 1)


class TestTightCellMeasuresFirst(FastOn):
    """wall_ahead(): (1,1) facing the wall (1,2); turning there is tight."""

    _wth = TestRunner._wth

    def _runner(self):
        view, origin, (x, y, th) = wall_ahead()
        r = stub_runner([(1, 2), (1, 1), (0, 1)], plan_index=1, view=view, origin=origin)
        r._sonar_fresh = False
        return r, (x, y, th)

    def test_arrival_measures_in_a_tight_cell(self):
        r, pose = self._runner()
        self.assertIsNotNone(r._tight_turn(*pose, r._next_leg_turn(pose[2])))
        self.assertTrue(r._start_lateral(*pose))
        self.assertIsNotNone(r.side_sonar)

    def test_preleg_measures_before_the_turn_in_a_tight_cell(self):
        r, pose = self._runner()
        self.assertTrue(r._start_preleg((1, 1), (0, 1), False, *pose))
        self.assertEqual(r.side_sonar._phase, "settle")         # measure first

    def test_preleg_in_an_open_cell_turns_first(self):
        r = stub_runner([(1, 2), (1, 1), (0, 1)], plan_index=1)
        r._sonar_fresh = False
        x, y, _ = cop.cell_to_world(r.origin, CELL, (1, 1))
        th = self._wth((1, 2), (1, 1))                          # arrived from (1, 2)
        self.assertTrue(r._start_preleg((1, 1), (0, 1), False, x, y, th))
        self.assertEqual(r.side_sonar._phase, "next_turn")      # turn, then measure


class TestFarWallAlone(unittest.TestCase):
    """SIDE_SONAR_SINGLE_ADJACENT_ONLY: a side alone needs the wall on the
    neighbour cell; as half of a consistent pair a far wall still counts."""

    def setUp(self):
        from runner.side_sonar import combine, judge_side
        self.combine, self.judge_side = combine, judge_side
        # 5 x 5: left wall two cells away (row 0), right wall adjacent (row 3).
        walls = {(0, c) for c in range(5)} | {(3, c) for c in range(5)}
        self.view = FakeView(5, 5, walls)
        self.origin = cop.maze_origin(5, 5, (0.0, 0.0, 0.0), CELL)
        x, y, _ = cop.cell_to_world(self.origin, CELL, (2, 2))
        nx, ny, _ = cop.cell_to_world(self.origin, CELL, (2, 3))
        self.pose = (x, y, math.atan2(ny - y, nx - x))

    def side(self, tag, delta_cm):
        """A reading `delta_cm` off the map's prediction."""
        x, y, th = self.pose
        probe = self.judge_side(self.view, self.origin, CELL, x, y, th, tag, [20.0])
        return self.judge_side(self.view, self.origin, CELL, x, y, th, tag,
                               [probe.expected_cm + delta_cm])

    def test_far_and_adjacent_are_told_apart(self):
        sides = {s.tag: s for s in (self.side("left", 0.0), self.side("right", 0.0))}
        far = [t for t, s in sides.items() if s.far]
        near = [t for t, s in sides.items() if not s.far]
        self.assertEqual(len(far), 1)
        self.assertEqual(len(near), 1)
        self.far_tag, self.near_tag = far[0], near[0]

    def test_far_side_alone_corrects_nothing(self):
        self.test_far_and_adjacent_are_told_apart()
        far = self.side(self.far_tag, 6.1)
        self.assertTrue(far.usable and far.far)
        self.assertIsNone(self.combine([far]))
        self.assertIn("parede distante", far.describe())

    def test_adjacent_side_alone_still_corrects(self):
        self.test_far_and_adjacent_are_told_apart()
        fix = self.combine([self.side(self.near_tag, 3.0)])
        self.assertIsNotNone(fix)
        self.assertEqual(fix.tag, self.near_tag)

    def test_consistent_pair_with_a_far_wall_still_counts(self):
        self.test_far_and_adjacent_are_told_apart()
        # Kart 2 cm toward the far side: far reads 2 less, near 2 more.
        fix = self.combine([self.side(self.far_tag, -2.0), self.side(self.near_tag, 2.0)])
        self.assertEqual(fix.tag, "both")
        self.assertAlmostEqual(abs(fix.offset_m), 0.02, places=6)

    def test_inconsistent_pair_falls_back_to_the_adjacent_side_only(self):
        self.test_far_and_adjacent_are_told_apart()
        fix = self.combine([self.side(self.far_tag, 6.0), self.side(self.near_tag, 4.0)])
        self.assertEqual(fix.tag, self.near_tag)
