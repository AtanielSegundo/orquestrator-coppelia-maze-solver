#!/usr/bin/python3
"""
ERROR MEMORY (plan_todo.md step 2, runner/error_memory.py): learns the
systematic heading / scale / shortfall error from the corrections, keeps it
across runs, and feeds it forward only when told to.

    cd maze_solver && python -m unittest discover -s tests -p "test_error_memory.py"
"""
import math
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
MAZE_SOLVER = os.path.dirname(HERE)
REPO = os.path.dirname(MAZE_SOLVER)
sys.path.insert(0, REPO)
sys.path.insert(0, MAZE_SOLVER)

import numpy as np                                                # noqa: E402

import Coppelia.helpers as cop                                    # noqa: E402
from runner import pose_measure as pm                             # noqa: E402
from runner.error_memory import ErrorMemory                       # noqa: E402
from runner.live_maze_runner import LiveMazeRunner                # noqa: E402
from shadow.sim_mirror import SimMirror                           # noqa: E402

D2R = math.pi / 180.0
QUARTER = math.pi / 2


def heading_fix(z_rad):
    return [pm.Row(pm.HEADING, z_rad, 0.3 * D2R, "th")]


def learn_turns(mem, rng, n=40, b_ccw=2.0, b_cw=-1.0, noise_deg=0.3):
    """Between fixes: some quarter turns each way and some driving; the fix
    sees b_ccw deg per rad left, b_cw per rad right."""
    for _ in range(n):
        left, right = rng.integers(0, 3), rng.integers(0, 3)
        for _ in range(left):
            mem.note_motion(0.0, 0.0, QUARTER)
        for _ in range(right):
            mem.note_motion(0.0, 0.0, -QUARTER)
        mem.note_motion(0.3, 0.0, 0.0)
        z = (b_ccw * left * QUARTER + b_cw * right * QUARTER) * D2R
        mem.observe(heading_fix(z + rng.normal(0, noise_deg * D2R)))


class TestLearning(unittest.TestCase):
    def test_turn_bias_is_recovered_per_direction(self):
        mem = ErrorMemory(None)
        learn_turns(mem, np.random.default_rng(0))
        b = np.degrees(mem.turn_bias())
        self.assertAlmostEqual(b[0], 2.0, delta=0.3)
        self.assertAlmostEqual(b[1], -1.0, delta=0.3)
        self.assertLess(abs(b[2]), 0.5)

    def test_shortfall_is_used_only_when_applying(self):
        rng = np.random.default_rng(1)
        for apply in (False, True):
            mem = ErrorMemory(None, apply=apply)
            for _ in range(20):
                mem.observe_shortfall("goto", rng.normal(0.0083, 0.003))
            if apply:
                self.assertAlmostEqual(mem.shortfall("goto"), 0.0083, delta=0.0015)
            else:
                self.assertEqual(mem.shortfall("goto"), 0.0)
            self.assertEqual(mem.shortfall("re"), 0.0)

    def test_a_stall_is_not_learned(self):
        mem = ErrorMemory(None, apply=True)
        for _ in range(10):
            mem.observe_shortfall("goto", 0.40)
        self.assertNotIn("goto", mem.short)

    def test_scale_from_the_displacement_along_the_row(self):
        mem = ErrorMemory(None)
        rng = np.random.default_rng(2)
        for _ in range(20):
            d = rng.uniform(0.3, 0.9)
            mem.note_motion(d, 0.0, 0.0)
            # The odometry reads 2 % long: the kart is short of the belief.
            mem.observe([pm.Row(pm.fwd(0.0), -0.02 * d + rng.normal(0, 0.002), 0.008, "long")])
        self.assertAlmostEqual(mem.scale.b[0], -0.02, delta=0.005)

    def test_front_sensor_bias_is_not_learned_as_scale(self):
        """The 2026-11-26 run: the front sonar read ~2.4 cm long at every fix
        and the 1-feature memory called it a -4.6 % scale. A constant per fix
        is a sensor offset: the bias term takes it, the scale stays ~0."""
        mem = ErrorMemory(None)
        rng = np.random.default_rng(5)
        for _ in range(30):
            d = rng.uniform(0.3, 1.2)
            mem.note_motion(d, 0.0, 0.0)
            mem.observe([pm.Row(pm.fwd(0.0), -0.024 + rng.normal(0, 0.006), 0.01, "long")])
        self.assertLess(abs(mem.scale.b[0]), 0.012)
        self.assertAlmostEqual(mem.scale.b[1], -0.024, delta=0.008)
        self.assertEqual(ErrorMemory(None, apply=True).scale_bias(), 0.0)

    def test_scale_needs_its_own_switch_and_separable_data(self):
        import runner.error_memory as em
        mem = ErrorMemory(None, apply=True)
        rng = np.random.default_rng(6)
        for _ in range(40):
            d = rng.uniform(0.1, 1.5)
            mem.note_motion(d, 0.0, 0.0)
            mem.observe([pm.Row(pm.fwd(0.0), -0.03 * d + rng.normal(0, 0.003), 0.01, "long")])
        self.assertLess(mem.scale.b[0], -0.02)
        old = em.ERROR_MEMORY_APPLY_SCALE
        try:
            em.ERROR_MEMORY_APPLY_SCALE = False
            self.assertEqual(mem.scale_bias(), 0.0)          # off by default
            em.ERROR_MEMORY_APPLY_SCALE = True
            self.assertTrue(mem.scale_separable())
            self.assertLess(mem.scale_bias(), -0.02)
            same = ErrorMemory(None, apply=True)             # every fix one leg apart
            for _ in range(40):
                same.note_motion(0.3, 0.0, 0.0)
                same.observe([pm.Row(pm.fwd(0.0), -0.01 + rng.normal(0, 0.003), 0.01, "long")])
            self.assertFalse(same.scale_separable())
            self.assertEqual(same.scale_bias(), 0.0)
        finally:
            em.ERROR_MEMORY_APPLY_SCALE = old

    def test_old_one_feature_memory_restarts_the_scale(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "mem.json")
            import json
            from runner.error_memory import Rls
            json.dump({"k": {"th": Rls(3).to_dict(), "scale": Rls(1).to_dict(), "short": {}}},
                      open(path, "w"))
            mem = ErrorMemory(path, key="k")
            self.assertTrue(mem.loaded)
            self.assertEqual(mem.scale.n, 2)

    def test_lateral_row_does_not_reset_the_longitudinal_motion(self):
        mem = ErrorMemory(None)
        mem.note_motion(0.6, 0.0, 0.0)
        mem.observe([pm.Row(pm.left(0.0), 0.01, 0.006, "lat")])
        np.testing.assert_allclose(mem._D, [0.6, 0.0])

    def test_feed_forward_is_learned_through(self):
        """Once applied, the sensors see only what is left: the memory must
        not unlearn the bias it is compensating."""
        mem = ErrorMemory(None, apply=True)
        rng = np.random.default_rng(3)
        learn_turns(mem, rng)
        before = np.degrees(mem.turn_bias()[0])
        for _ in range(30):
            mem.note_motion(0.0, 0.0, QUARTER)
            ff = mem.take_pending()[2]
            mem.observe(heading_fix(2.0 * QUARTER * D2R - ff + rng.normal(0, 0.3 * D2R)))
        self.assertAlmostEqual(np.degrees(mem.turn_bias()[0]), before, delta=0.3)


class TestPersistence(unittest.TestCase):
    def test_save_load_per_key(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "mem.json")
            a = ErrorMemory(path, key="kart|madeira")
            learn_turns(a, np.random.default_rng(4))
            a.save()
            b = ErrorMemory(path, key="kart|madeira")
            self.assertTrue(b.loaded)
            np.testing.assert_allclose(b.th.b, a.th.b)
            other = ErrorMemory(path, key="kart|ceramica")
            self.assertFalse(other.loaded)
            other.save()
            again = ErrorMemory(path, key="kart|madeira")
            np.testing.assert_allclose(again.th.b, a.th.b)


def runner_with(mem):
    r = LiveMazeRunner.__new__(LiveMazeRunner)
    m = SimMirror.__new__(SimMirror)
    m.initial = (0.0, 0.0, 0.0)
    r.mirror, r.odom_ref = m, (0.0, 0.0, 0.0)
    r.origin = cop.maze_origin(5, 5, (0.0, 0.0, 0.0), 0.3)
    r.cell_length = 0.3
    r.plan_path, r.plan_index = [(2, 1), (2, 2)], 0
    r.error_memory = mem
    r._leg_ext = 0.0
    return r


class TestRunner(unittest.TestCase):
    def test_goto_target_moves_by_the_learned_shortfall(self):
        mem = ErrorMemory(None, apply=True)
        for _ in range(20):
            mem.observe_shortfall("goto", 0.008 + (0.001 if _ % 2 else -0.001))
        r = runner_with(mem)
        (tx, ty), _odom = r._leg_target((2, 2), "goto")
        cx, cy, _ = cop.cell_to_world(r.origin, 0.3, (2, 2))
        self.assertAlmostEqual(math.hypot(tx - cx, ty - cy), mem.shortfall("goto"), places=9)
        self.assertGreater(r._leg_ext, 0.007)
        # Without a mode (retargeting mid-leg), the plain centre.
        (tx, ty), _odom = r._leg_target((2, 2))
        self.assertAlmostEqual(math.hypot(tx - cx, ty - cy), 0.0, places=9)

    def test_shortfall_is_learned_against_the_commanded_target(self):
        """The target already carries the extension: what is learned is how
        short of IT the leg stopped, or compensating would feed back on itself
        (found by tools/simulated_real_based_model.py)."""
        mem = ErrorMemory(None, apply=True)
        r = runner_with(mem)
        for _ in range(30):
            ext = mem.shortfall("goto")
            leg = SimpleNamespace(target_world=(1.0 + ext, 0.0), target_theta=0.0,
                                  reverse=False, straight=False, relative=False)
            r._leg_ext = ext
            r._learn_shortfall(leg, 1.0 + ext - 0.008, 0.0)   # always 8 mm short of it
        self.assertAlmostEqual(mem.shortfall("goto"), 0.008, delta=1e-3)


if __name__ == "__main__":
    unittest.main()
