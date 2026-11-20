#!/usr/bin/python3
"""
Unit tests for the sonar line fit (runner/line_fit.py).

Pinned: only walls ONE cell away are used (LINE_FIT_ADJACENT_WALLS_ONLY).
At the session cell, a sonar counts only when its map wall is the obstacle
cell right next to it (or an adjacent map edge); a wall further off is
refused even inside the sonar's trusted range, and a cell with no adjacent
wall on any side does not run the session at all.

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
from runner.line_fit import (FRONT, Stop, estimate, neighbour_along,  # noqa: E402
                             raytrace, readiness, stop_poses)
from runner.side_sonar import sonar_bias_m                        # noqa: E402
from test_range_fix import FakeView                               # noqa: E402

CELL = 0.30
ROWS, COLS = 5, 7
HERE_CELL = (2, 3)
NEXT_CELL = (2, 4)


def origin():
    return cop.maze_origin(ROWS, COLS, (0.0, 0.0, 0.0), CELL)


def start_pose():
    o = origin()
    x, y, _ = cop.cell_to_world(o, CELL, HERE_CELL)
    nx, ny, _ = cop.cell_to_world(o, CELL, NEXT_CELL)
    return x, y, math.atan2(ny - y, nx - x)


def side_cells():
    """{tag: (adjacent cell, cell two away)} for the session at HERE_CELL."""
    o = origin()
    _x, _y, th = start_pose()
    out = {}
    for tag in ("left", "right"):
        near = neighbour_along(o, CELL, HERE_CELL, tag, th)
        far = neighbour_along(o, CELL, near, tag, th)
        out[tag] = (near, far)
    return out


def view_with(*walls):
    return FakeView(ROWS, COLS, walls)


def measured_stops(view, heading_err=0.0, lateral=0.0):
    """Stops as the session records them: BELIEVED poses, readings from the
    TRUE ones (start `lateral` m to the left, driving along th + err)."""
    o = origin()
    x, y, th = start_pose()
    bias = sonar_bias_m(CELL)
    tx = x - math.sin(th) * lateral
    ty = y + math.cos(th) * lateral
    true = stop_poses(tx, ty, th + heading_err, CELL)
    stops = []
    for believed, real in zip(stop_poses(x, y, th, CELL), true):
        med = {}
        for tag in ("left", "right", FRONT):
            r, _hit = raytrace(view, o, CELL, real, tag)
            med[tag] = None if r is None else (r if tag == FRONT else r + bias) * 100.0
        stops.append(Stop(believed, med))
    return stops


class TestReadiness(unittest.TestCase):

    def test_adjacent_walls_both_sides(self):
        cells = side_cells()
        view = view_with(cells["left"][0], cells["right"][0])
        sides, why, block = readiness(view, origin(), CELL, *start_pose())
        self.assertIsNone(block)
        self.assertEqual(sorted(sides), ["left", "right"])

    def test_wall_two_cells_away_is_refused(self):
        """In trusted range (~38 cm) but not the neighbour: not used."""
        cells = side_cells()
        view = view_with(cells["left"][0], cells["right"][1])
        sides, why, block = readiness(view, origin(), CELL, *start_pose())
        self.assertIsNone(block)
        self.assertEqual(sides, ["left"])
        self.assertIn("vizinha", why["right"])

    def test_no_adjacent_wall_does_not_run(self):
        cells = side_cells()
        view = view_with(cells["left"][1], cells["right"][1])
        sides, why, block = readiness(view, origin(), CELL, *start_pose())
        self.assertEqual(sides, [])
        self.assertIsNotNone(block)
        self.assertIn("vizinha", why["left"])
        self.assertIn("vizinha", why["right"])

    def test_adjacent_map_edge_counts(self):
        """Session on the map's first row: the edge is the neighbour there."""
        global HERE_CELL, NEXT_CELL
        saved = HERE_CELL, NEXT_CELL
        try:
            HERE_CELL, NEXT_CELL = (0, 3), (0, 4)
            o = origin()
            _x, _y, th = start_pose()
            inner = [t for t in ("left", "right")
                     if FakeView(ROWS, COLS).in_bounds(neighbour_along(o, CELL, HERE_CELL, t, th))]
            self.assertEqual(len(inner), 1)
            sides, why, block = readiness(view_with(), o, CELL, *start_pose())
            self.assertIsNone(block)
            self.assertEqual(sides, [t for t in ("left", "right") if t not in inner])
        finally:
            HERE_CELL, NEXT_CELL = saved


class TestEstimate(unittest.TestCase):

    def test_heading_and_lateral_from_adjacent_walls(self):
        cells = side_cells()
        view = view_with(cells["left"][0], cells["right"][0])
        res = estimate(view, origin(), CELL,
                       measured_stops(view, math.radians(2.0), 0.01), HERE_CELL)
        self.assertTrue(all(s.usable for s in res.sides))
        self.assertAlmostEqual(math.degrees(res.heading), 2.0, delta=0.05)
        self.assertIsNotNone(res.lateral)

    def test_far_side_is_left_out_of_the_fit(self):
        cells = side_cells()
        view = view_with(cells["left"][0], cells["right"][1])
        res = estimate(view, origin(), CELL,
                       measured_stops(view, math.radians(2.0)), HERE_CELL)
        by = {s.tag: s for s in res.sides}
        self.assertTrue(by["left"].usable)
        self.assertFalse(by["right"].usable)
        self.assertIn("vizinha", by["right"].reason)
        self.assertAlmostEqual(math.degrees(res.heading), 2.0, delta=0.05)

    def test_front_wall_past_the_free_next_cell_gives_no_longitudinal(self):
        """The leg's next cell is free, so the front always sees past it."""
        o = origin()
        cells = side_cells()
        ahead = neighbour_along(o, CELL, NEXT_CELL, FRONT, start_pose()[2])
        view = view_with(cells["left"][0], cells["right"][0], ahead)
        res = estimate(view, o, CELL, measured_stops(view), HERE_CELL)
        self.assertIsNone(res.longitudinal)
        self.assertIn("uma celula", res.front)


if __name__ == "__main__":
    unittest.main()
