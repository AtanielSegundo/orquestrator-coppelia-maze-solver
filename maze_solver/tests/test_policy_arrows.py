"""P overlay: where the kart enters each cell, and the straight / L arrows."""
import os
import sys
import unittest

MAZE_SOLVER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(MAZE_SOLVER))
sys.path.insert(0, MAZE_SOLVER)

from runner.policy_arrows import (arrow_shape, came_from, heading_dir,
                                  incoming_dirs)

E, N, W, S = (0, 1), (-1, 0), (0, -1), (1, 0)


def points(tris):
    return [p for t in tris for p in t]


def area2(t):
    (ax, ay), (bx, by), (cx, cy) = t
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


class TestIncoming(unittest.TestCase):
    def test_heading_dir(self):
        self.assertEqual([heading_dir(d) for d in (0, 90, 180, 270, 359, -90)],
                         [E, N, W, S, E, S])

    def test_came_from_last_appearance(self):
        trail = [(2, 0), (2, 1), (1, 1), (2, 1), (2, 2)]
        self.assertEqual(came_from(trail, (2, 1)), S)
        self.assertEqual(came_from(trail, (2, 2)), E)
        self.assertIsNone(came_from(trail, (2, 0)))
        self.assertIsNone(came_from([(0, 0), (0, 2)], (0, 2)))

    def test_chain_uses_the_kart_route(self):
        # (0,0) E -> (0,1) S -> (1,1) S -> goal (2,1)
        field = {(0, 0): E, (0, 1): S, (1, 1): S}
        inc = incoming_dirs(field, (0, 0), N)
        self.assertEqual(inc[(0, 0)], N)
        self.assertEqual(inc[(0, 1)], E)
        self.assertEqual(inc[(1, 1)], S)

    def test_merge_prefers_straight(self):
        # (1,0) E and (0,1) S both point into (1,1), which goes E.
        field = {(1, 0): E, (0, 1): S, (1, 1): E}
        self.assertEqual(incoming_dirs(field)[(1, 1)], E)

    def test_chain_start_has_no_entry(self):
        field = {(0, 0): E, (0, 1): E}
        inc = incoming_dirs(field)
        self.assertNotIn((0, 0), inc)
        self.assertEqual(inc[(0, 1)], E)

    def test_loop_terminates(self):
        field = {(0, 0): E, (0, 1): S, (1, 1): W, (1, 0): N}
        inc = incoming_dirs(field, (0, 0), E)
        self.assertEqual(inc[(1, 0)], W)


class TestShape(unittest.TestCase):
    side = 100.0

    def test_straight_has_three_triangles(self):
        self.assertEqual(len(arrow_shape(E, E, self.side)), 3)
        self.assertEqual(len(arrow_shape(E, None, self.side)), 3)

    def test_u_turn_is_only_the_new_direction(self):
        self.assertEqual(arrow_shape(W, E, self.side), arrow_shape(W, W, self.side))

    def test_l_tail_on_entry_side_head_on_exit(self):
        # Arrives moving E (from the W side), leaves N (up the screen).
        tris = arrow_shape(N, E, self.side)
        self.assertEqual(len(tris), 5)
        tail, head, tip = tris[:2], tris[2:4], tris[4]
        self.assertLess(min(p[0] for p in points(tail)), -39)    # west edge
        self.assertTrue(all(abs(p[1]) <= 5.01 for p in points(tail)))
        self.assertLess(min(p[1] for p in points(head + [tip])), -39)   # north
        self.assertAlmostEqual(tip[1][1], -40.0)               # the tip
        self.assertAlmostEqual(tip[1][0], 0.0)

    def test_winding_is_the_same_as_the_straight_arrow(self):
        # raylib culls one winding: every triangle must keep the viewer's.
        ref = area2(arrow_shape(E, E, self.side)[0]) > 0
        for d_out in (E, N, W, S):
            for d_in in (E, N, W, S, None):
                for t in arrow_shape(d_out, d_in, self.side):
                    self.assertEqual(area2(t) > 0, ref, (d_out, d_in))


if __name__ == "__main__":
    unittest.main()
