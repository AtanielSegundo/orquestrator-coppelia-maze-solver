"""PLAN_WHOLE_PATH_ESCAPED: the escape ladder's route pruned before the kart
gets it (src/solver/plan_prune.py, RLSolver._plan_escaped)."""
import io
import os
import sys
import unittest
from contextlib import redirect_stdout

MAZE_SOLVER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(MAZE_SOLVER))
sys.path.insert(0, MAZE_SOLVER)

import numpy as np                                                # noqa: E402

from src.solver.plan_prune import (describe, prune, to_moves,     # noqa: E402
                                   to_path, unnecessary)
from src.solver.solve_rl import RLSolver                          # noqa: E402

# The user's example: start (0,1), goal (4,5).
RAW = [(0, 1), (0, 2), (1, 2), (0, 2), (0, 3), (0, 4), (1, 4), (2, 4), (3, 4),
       (3, 5), (3, 6), (3, 5), (3, 4), (4, 4), (4, 5)]
PRUNED = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 4), (2, 4), (3, 4), (4, 4), (4, 5)]


class TestPrune(unittest.TestCase):
    def test_user_example(self):
        self.assertEqual(prune(RAW), PRUNED)
        self.assertEqual(prune(RAW, shortcuts=False), PRUNED)

    def test_loop_around_a_block(self):
        # Goes round the 2x2 block and comes back to (0,0) before leaving.
        raw = [(0, 0), (0, 1), (1, 1), (1, 0), (0, 0), (0, -1)]
        self.assertEqual(prune(raw, shortcuts=False), [(0, 0), (0, -1)])

    def test_detour_is_cut_only_with_shortcuts(self):
        # (0,0) -> down, right, up -> (0,1): (0,0) and (0,1) are neighbours.
        raw = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 2)]
        self.assertEqual(prune(raw, shortcuts=False), raw)
        self.assertEqual(prune(raw), [(0, 0), (0, 1), (0, 2)])

    def test_clean_route_is_untouched(self):
        self.assertEqual(prune(PRUNED), PRUNED)

    def test_ends_are_kept(self):
        out = prune(RAW)
        self.assertEqual((out[0], out[-1]), (RAW[0], RAW[-1]))


class TestGate(unittest.TestCase):
    def test_raw_has_unnecessary_moves(self):
        why = unnecessary(RAW)
        self.assertTrue(any("(0, 2) visitada 2x" in w for w in why))
        self.assertTrue(any("volta para tras" in w for w in why))

    def test_pruned_has_none(self):
        self.assertEqual(unnecessary(PRUNED), [])
        self.assertEqual(unnecessary(prune(RAW)), [])

    def test_detour_flagged_only_with_shortcuts(self):
        raw = [(0, 0), (1, 0), (1, 1), (0, 1)]
        self.assertEqual(unnecessary(raw, shortcuts=False), [])
        self.assertTrue(unnecessary(raw, shortcuts=True))


class TestMoves(unittest.TestCase):
    def test_steps_and_turns(self):
        moves = to_moves(PRUNED)
        self.assertEqual(to_path(moves, PRUNED[0]), PRUNED)
        self.assertEqual([m.turn for m in moves], [0, 0, 0, -90, 0, 0, 0, 90])
        self.assertEqual(describe(moves), "E3 S4 E1 (8 passos, 2 giros)")

    def test_back_and_forth_shows_as_180(self):
        self.assertIn("de 180", describe(to_moves(RAW)))

    def test_jump_is_rejected(self):
        with self.assertRaises(ValueError):
            to_moves([(0, 0), (0, 2)])


class OpenView:
    rows = cols = 8

    def __init__(self, walls=()):
        self.walls = set(walls)

    def in_bounds(self, c):
        return 0 <= c[0] < self.rows and 0 <= c[1] < self.cols

    def is_wall(self, c):
        return c in self.walls


def stub_solver(raw, levels="escape ok; 2 escape(s)"):
    s = RLSolver.__new__(RLSolver)
    s.last_plan, s._plan_cache, s._last_fail = None, {}, None
    s._walls = np.zeros((8, 8), dtype=bool)
    s.calls = 0

    def ladder(start, goal):
        s.calls += 1
        return raw, levels
    s._ladder = ladder
    return s


class TestSubmit(unittest.TestCase):
    def test_submits_the_pruned_route_and_keeps_the_plan(self):
        s = stub_solver(RAW)
        with redirect_stdout(io.StringIO()) as out:
            path = s._plan_escaped(OpenView(), (0, 1), (4, 5), True)
        self.assertEqual(path, PRUNED)
        self.assertEqual(s.last_plan["moves"], to_moves(PRUNED))
        self.assertEqual(s.last_plan["raw"], to_moves(RAW))
        self.assertIn("podado (6 passo(s) a menos)", out.getvalue())

    def test_same_request_is_cached(self):
        s = stub_solver(RAW)
        with redirect_stdout(io.StringIO()):
            s._plan_escaped(OpenView(), (0, 1), (4, 5), False)
            s._plan_escaped(OpenView(), (0, 1), (4, 5), False)
        self.assertEqual(s.calls, 1)

    def test_ladder_failure_is_none(self):
        s = stub_solver(None, "escape LIMITE, estocastico LIMITE")
        with redirect_stdout(io.StringIO()):
            self.assertIsNone(s._plan_escaped(OpenView(), (0, 1), (4, 5), True))

    def test_wall_on_the_plan_is_refused(self):
        s = stub_solver(RAW)
        with redirect_stdout(io.StringIO()) as out:
            path = s._plan_escaped(OpenView({(2, 4)}), (0, 1), (4, 5), True)
        self.assertIsNone(path)
        self.assertIn("(2, 4) e parede", out.getvalue())


if __name__ == "__main__":
    unittest.main()
