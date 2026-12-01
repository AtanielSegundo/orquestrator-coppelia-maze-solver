#!/usr/bin/python3
"""
PREPLANNED_LINE_FIT_HEADING_FIX (runner/line_fit.py preplanned_stops): the
line fit runs on the leg's NEXT cell, driven from the cell before instead of
backing up -- ~L/2 to just inside it, then LINE_FIT_MOVE_FRACTION per stop up
to the measurable end of that cell's box (N stops, not always 3).

    cd maze_solver && python -m unittest discover -s tests -p "test_preplanned_line_fit.py"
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
from runner.constants import (LINE_FIT_MOVE_FRACTION,             # noqa: E402
                              PREPLANNED_LINE_FIT_EDGE_MARGIN_M)
from runner.line_fit import (FRONT, LineFitHeadingFix, Stop,      # noqa: E402
                             estimate, neighbour_along, preplanned_stops,
                             raytrace, readiness)
from runner.live_maze_runner import LiveMazeRunner                # noqa: E402
from runner.side_sonar import sonar_bias_m                        # noqa: E402
from test_range_fix import FakeView                               # noqa: E402

CELL = 0.30
ROWS, COLS = 5, 7
A, B, C = (2, 2), (2, 3), (2, 4)           # kart in A, session in B, leg goes east
MARGIN = PREPLANNED_LINE_FIT_EDGE_MARGIN_M


def origin():
    return cop.maze_origin(ROWS, COLS, (0.0, 0.0, 0.0), CELL)


def pose_in(cell, back=0.0):
    o = origin()
    x, y, _ = cop.cell_to_world(o, CELL, cell)
    nx, ny, _ = cop.cell_to_world(o, CELL, C)
    th = math.atan2(ny - y, nx - x)
    return x - math.cos(th) * back, y - math.sin(th) * back, th


def beside(cell):
    """Both side neighbours of `cell` (left, right) for the eastward leg."""
    _x, _y, th = pose_in(A)
    return [neighbour_along(origin(), CELL, cell, t, th) for t in ("left", "right")]


def view_with(*cells):
    walls = [w for c in cells for w in beside(c)]
    return FakeView(ROWS, COLS, walls)


def along_b(x, y):
    """Coordinate along the leg, relative to B's centre."""
    o = origin()
    bx, by, _ = cop.cell_to_world(o, CELL, B)
    _x, _y, th = pose_in(A)
    return (x - bx) * math.cos(th) + (y - by) * math.sin(th)


class TestStops(unittest.TestCase):
    def test_half_cell_then_fraction_up_to_the_box_end(self):
        x, y, th = pose_in(A)
        moves, sides, why, block = preplanned_stops(view_with(B), origin(), CELL,
                                                    x, y, th, B)
        self.assertIsNone(block, why)
        self.assertEqual(sorted(sides), ["left", "right"])
        self.assertAlmostEqual(moves[0], CELL / 2 + MARGIN, places=6)
        self.assertTrue(all(abs(m - LINE_FIT_MOVE_FRACTION * CELL) < 1e-9
                            for m in moves[1:]))
        # Every stop inside B's box, and one more fraction would leave it.
        s = along_b(x, y) + np.cumsum(moves)
        self.assertTrue(np.all(s >= -CELL / 2 + MARGIN - 1e-9))
        self.assertTrue(np.all(s <= CELL / 2 - MARGIN + 1e-9))
        self.assertGreater(s[-1] + LINE_FIT_MOVE_FRACTION * CELL, CELL / 2 - MARGIN)

    def test_smaller_fraction_gives_more_stops(self):
        x, y, th = pose_in(A)
        m35, *_ = preplanned_stops(view_with(B), origin(), CELL, x, y, th, B, f=0.35)
        m20, *_ = preplanned_stops(view_with(B), origin(), CELL, x, y, th, B, f=0.20)
        self.assertEqual(len(m35), 3)
        self.assertEqual(len(m20), 5)

    def test_first_move_reaches_b_from_where_the_kart_really_is(self):
        x, y, th = pose_in(A, back=0.02)
        moves, *_ = preplanned_stops(view_with(B), origin(), CELL, x, y, th, B)
        self.assertAlmostEqual(moves[0], CELL / 2 + MARGIN + 0.02, places=6)

    def test_no_box_beside_b(self):
        # Walls beside A and C, B open on both sides: nothing to measure there.
        x, y, th = pose_in(A)
        moves, _s, why, block = preplanned_stops(view_with(A, C), origin(), CELL,
                                                 x, y, th, B)
        self.assertEqual(moves, [])
        self.assertIn("parada", block)

    def test_one_side_is_enough(self):
        x, y, th = pose_in(A)
        left_only = FakeView(ROWS, COLS, [beside(B)[0]])
        moves, sides, why, block = preplanned_stops(left_only, origin(), CELL, x, y, th, B)
        self.assertIsNone(block)
        self.assertEqual(sides, ["left"])
        self.assertIn("right", why)

    def test_kart_already_inside_b(self):
        x, y, th = pose_in(B)
        *_, block = preplanned_stops(view_with(B), origin(), CELL, x, y, th, B)
        self.assertIn("dentro", block)


class SimLink:
    """Drives a TRUE pose (believed + heading error) and reads the sonars
    from it, the way the kart would."""

    def __init__(self, view, x, y, th, err):
        self.view, self.err = view, err
        self.x, self.y, self.th = x, y, th + err
        self.drives = []
        self.ts = 0

    def drive_distance(self, d, speed=0.2):
        self.drives.append(d)
        self.x += math.cos(self.th) * d
        self.y += math.sin(self.th) * d

    def drive_telemetry(self):
        return {"goal_active": False}

    def sonar_telemetry(self):
        self.ts += 1
        bias = sonar_bias_m(CELL)
        out = {}
        for tag in ("left", "right", FRONT):
            r, _h = raytrace(self.view, origin(), CELL, (self.x, self.y, self.th), tag)
            if r is not None:
                out[tag] = {"cm": (r if tag == FRONT else r + bias) * 100.0,
                            "healthy": True}
        return self.ts, out, True


class TestSession(unittest.TestCase):
    def test_n_stops_measure_the_heading(self):
        view = view_with(B)
        x, y, th = pose_in(A)
        moves, *_ = preplanned_stops(view, origin(), CELL, x, y, th, B)
        err = math.radians(1.5)
        link = SimLink(view, x, y, th, err)
        t = [0.0]

        def clock():
            t[0] += 0.05
            return t[0]
        fix = LineFitHeadingFix(view, origin(), CELL, link, x, y, th, clock=clock,
                                moves=moves, cell=B)
        bx, by, bth = x, y, th                    # the belief: no heading error
        for _ in range(2000):
            if fix.poll({"goal_active": False}, bx, by, bth) == "done":
                break
            moved = sum(link.drives)
            bx, by = x + math.cos(th) * moved, y + math.sin(th) * moved
        self.assertIsNone(fix.refused)
        self.assertEqual(link.drives, moves)
        self.assertEqual(len(fix.stops), len(moves))
        self.assertTrue(fix.preplanned)
        self.assertEqual(fix.cell, B)
        self.assertAlmostEqual(math.degrees(fix.result.heading), 1.5, delta=0.1)

    def test_estimate_with_n_stops_uses_b_walls_only(self):
        view = view_with(B)
        x, y, th = pose_in(A)
        moves, *_ = preplanned_stops(view, origin(), CELL, x, y, th, B, f=0.20)
        err = math.radians(-1.0)
        bias = sonar_bias_m(CELL)
        stops, d = [], 0.0
        for m in moves:
            d += m
            believed = (x + math.cos(th) * d, y + math.sin(th) * d, th)
            real = (x + math.cos(th + err) * d, y + math.sin(th + err) * d, th + err)
            med = {}
            for tag in ("left", "right", FRONT):
                r, _h = raytrace(view, origin(), CELL, real, tag)
                med[tag] = None if r is None else (r if tag == FRONT else r + bias) * 100
            stops.append(Stop(believed, med))
        res = estimate(view, origin(), CELL, stops, B)
        self.assertTrue(all(s.usable for s in res.sides), res.summary())
        self.assertAlmostEqual(math.degrees(res.heading), -1.0, delta=0.1)


def stub_runner(path, plan_index, view):
    r = LiveMazeRunner.__new__(LiveMazeRunner)
    r.plan_path, r.plan_index = path, plan_index
    r.view, r.origin, r.cell_length = view, origin(), CELL
    r.link = object()
    r.line_fit, r._line_fit_into, r._line_fit_for = None, None, None
    r._cells_since_line_fit = 99
    r.visited = list(path[:plan_index + 1])
    r._cells_since_sweep = r._cells_since_camera = 0
    r._cells_since_correction = None
    r._dismissed = set()
    r.arrivals = []
    r._begin_arrival = lambda kind, *p: r.arrivals.append((kind, r._nearest_cell(p[0], p[1])))
    return r


class TestRunner(unittest.TestCase):
    PATH = [A, B, C]

    def test_due_at_a_starts_the_session_for_b(self):
        # PREPLANNED_LINE_FIT_HEADING_FIX is off: the session runs at the
        # kart's own cell A, so the walls must be beside A (and, with a
        # single side, continue beside B -- the continuity rule).
        r = stub_runner(self.PATH, 0, view_with(A))
        x, y, th = pose_in(A)
        self.assertTrue(r._start_line_fit(A, B, False, x, y, th))
        self.assertFalse(r.line_fit.preplanned)
        self.assertIsNotNone(r.line_fit)

    def test_no_wall_beside_a_stays_due(self):
        r = stub_runner(self.PATH, 0, view_with(B))
        x, y, th = pose_in(A)
        self.assertFalse(r._start_line_fit(A, B, False, x, y, th))
        self.assertIsNone(r.line_fit)
        self.assertEqual(r._cells_since_line_fit, 99)

    def test_single_side_not_continuing_into_b_stays_due(self):
        # Only A's left wall, nothing beside B: a lone one-cell wall's
        # edge leans the measured line (2026-12-01, (7,1) -> (7,2)).
        r = stub_runner(self.PATH, 0, FakeView(ROWS, COLS, [beside(A)[0]]))
        x, y, th = pose_in(A)
        self.assertFalse(r._start_line_fit(A, B, False, x, y, th))
        self.assertIsNone(r.line_fit)

    def test_finish_arrives_at_b(self):
        r = stub_runner(self.PATH, 0, view_with(B))
        r._line_fit_into = B
        x, y, th = pose_in(B, back=-0.07)             # the last stop, past B's centre
        r.last_world_pose = (x, y, th)
        r._finish_preplanned_line_fit(None, x, y, th)
        self.assertEqual(r.plan_index, 1)
        self.assertEqual(r.visited[-1], B)
        self.assertEqual(r._cells_since_line_fit, 0)
        self.assertEqual(r.arrivals[-1][1], B)
        self.assertIsNone(r._line_fit_into)

    def test_cut_short_does_not_advance(self):
        r = stub_runner(self.PATH, 0, view_with(B))
        r._line_fit_into, r._line_fit_leg = B, (A, B)
        x, y, th = pose_in(A, back=-0.05)
        r.last_world_pose = (x, y, th)
        r._finish_preplanned_line_fit(None, x, y, th)
        self.assertEqual(r.plan_index, 0)
        self.assertEqual(r.arrivals[-1][1], A)
        self.assertEqual(r._line_fit_for, (A, B))       # not retried on this leg


class TestReadinessContinuity(unittest.TestCase):
    """2026-12-01, (7,1) -> (7,2) no home_test_3.maze: a sessao rodou com
    UMA parede de uma celula so; a borda dela entortou a reta medida e a
    correcao piorou um rumo que estava certo. Com um lado so, a parede
    desse lado tem de continuar na celula seguinte da perna (onde a
    ultima parada mede); com os dois lados as bordas se cancelam
    (side_sonar.combine)."""

    @staticmethod
    def one_side_view(cell):
        """Only the LEFT wall beside `cell` (the leg runs east)."""
        left, _right = beside(cell)
        return FakeView(ROWS, COLS, [left])

    def test_single_side_wall_must_continue_into_the_next_cell(self):
        x, y, th = pose_in(A)
        sides, why, block = readiness(self.one_side_view(A), origin(), CELL,
                                      x, y, th, to=B)
        self.assertIsNotNone(block)
        self.assertIn("nao continua", block)

    def test_single_side_continuing_runs(self):
        x, y, th = pose_in(A)
        view = FakeView(ROWS, COLS, [beside(A)[0], beside(B)[0]])
        sides, why, block = readiness(view, origin(), CELL, x, y, th, to=B)
        self.assertIsNone(block, why)
        self.assertEqual(sides, ["left"])

    def test_both_sides_present_runs_without_next_cell_walls(self):
        x, y, th = pose_in(A)
        sides, why, block = readiness(view_with(A), origin(), CELL,
                                      x, y, th, to=B)
        self.assertIsNone(block, why)
        self.assertEqual(sorted(sides), ["left", "right"])


class TestReadinessPlannedCell(unittest.TestCase):
    """2026-12-01: all 15 sessions in tcc.maze ran in cells with NO wall
    beside them. The belief was displaced enough that cell_of(belief)
    rounded to a cell WITH a wall; the readiness then passed against that
    wrong cell. `frm` (the planned cell) pins the check to where the plan
    says the kart is."""

    def test_belief_rounding_to_a_cell_with_walls_does_not_unlock_it(self):
        # A has no side walls; B has both. The belief sits 0.14 into B
        # (cell_of rounds to B) -- readiness without frm would pass.
        x, y, th = pose_in(A, back=-0.14)
        sides, why, block = readiness(view_with(B), origin(), CELL,
                                      x, y, th, to=B, frm=A)
        self.assertIsNotNone(block)

    def test_frm_matching_belief_still_runs(self):
        x, y, th = pose_in(A)
        sides, why, block = readiness(view_with(A), origin(), CELL,
                                      x, y, th, to=B, frm=A)
        self.assertIsNone(block, why)
        self.assertEqual(sorted(sides), ["left", "right"])


if __name__ == "__main__":
    unittest.main()
