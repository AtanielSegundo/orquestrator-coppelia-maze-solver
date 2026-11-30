#!/usr/bin/python3
"""
POSE FUSION (plan_todo.md steps 0-1): runner/pose_estimator.py's predict /
update / gate, and LiveMazeRunner._apply_correction -- with the fusion off it
must move the anchor exactly as the modules used to.

    cd maze_solver && python -m unittest discover -s tests -p "test_pose_estimator.py"
"""
import io
import math
import os
import sys
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
MAZE_SOLVER = os.path.dirname(HERE)
REPO = os.path.dirname(MAZE_SOLVER)
sys.path.insert(0, REPO)
sys.path.insert(0, MAZE_SOLVER)

import numpy as np                                                # noqa: E402

import runner.live_maze_runner as lmr                             # noqa: E402
from runner import pose_measure as pm                             # noqa: E402
from runner.live_maze_runner import LiveMazeRunner                # noqa: E402
from runner.pose_estimator import PoseEstimator                   # noqa: E402
from shadow.sim_mirror import SimMirror                           # noqa: E402

D2R = math.pi / 180.0


def est(sxy=0.02, sth=1.0):
    e = PoseEstimator(p0_xy=sxy, p0_th_deg=sth)
    return e


class TestUpdate(unittest.TestCase):
    def test_scalar_gain_matches_hand_computation(self):
        e = est(0.02)
        row = pm.Row((1.0, 0.0, 0.0), 0.03, 0.01, "long")
        upd = e.update(pm.Measurement("t", [row]))
        k = 0.02 ** 2 / (0.02 ** 2 + 0.01 ** 2)            # 0.8
        self.assertAlmostEqual(upd.delta[0], k * 0.03, places=12)
        self.assertAlmostEqual(upd.delta[1], 0.0, places=12)
        self.assertAlmostEqual(e.P[0, 0], (1 - k) * 0.02 ** 2, places=12)

    def test_tiny_sigma_reproduces_the_hard_overwrite(self):
        e = est(0.05)
        rows = [pm.Row(pm.left(0.3), 0.04, 1e-6, "lat"),
                pm.Row(pm.fwd(0.3), -0.02, 1e-6, "long")]
        upd = e.update(pm.Measurement("t", rows))
        hard = np.array(pm.local_to_world(0.3, -0.02, 0.04))
        np.testing.assert_allclose(upd.delta[:2], hard, atol=1e-6)
        self.assertAlmostEqual(upd.delta[2], 0.0, places=6)

    def test_old_rule_widens_p_at_once(self):
        e = PoseEstimator(p0_xy=0.005, max_refusals=0, confirm=False)
        upd = e.update(pm.Measurement("s", [pm.Row((1.0, 0.0, 0.0), 0.10, 0.01, "long")]))
        self.assertTrue(upd.rows[0].forced)
        self.assertGreater(upd.delta[0], 0.05)

    def test_gate_refuses_then_forces(self):
        e = PoseEstimator(p0_xy=0.005, max_refusals=2, confirm=False)  # confident: 5 mm
        row = pm.Row((1.0, 0.0, 0.0), 0.10, 0.01, "long")  # 10 cm says otherwise
        for _ in range(2):
            upd = e.update(pm.Measurement("s", [row]))
            self.assertFalse(upd.rows[0].accepted)
            self.assertEqual(upd.delta, (0.0, 0.0, 0.0))
        upd = e.update(pm.Measurement("s", [row]))
        self.assertTrue(upd.rows[0].forced)
        self.assertGreater(upd.delta[0], 0.05)

    def test_small_residual_still_shrinks_p(self):
        e = est(0.02)
        before = e.sigma_along((0, 1, 0))
        e.update(pm.Measurement("t", [pm.Row((0.0, 1.0, 0.0), 0.002, 0.006, "lat")]))
        self.assertLess(e.sigma_along((0, 1, 0)), before)

    def test_commit_false_leaves_p(self):
        e = est(0.02)
        P = e.P.copy()
        e.update(pm.Measurement("t", [pm.Row((1, 0, 0), 0.01, 0.01, "x")]), commit=False)
        np.testing.assert_array_equal(e.P, P)


class TestConfirm(unittest.TestCase):
    """FUSION_GATE_CONFIRM: past the gate a row widens P and is held; the next
    row of the axis decides (the 2026-11-28 -10.3 deg in-motion heading)."""
    TH = pm.HEADING

    def heading(self, deg, sigma=2.9):
        return pm.Measurement("em movimento", [pm.Row(self.TH, deg * D2R, sigma * D2R, "th")])

    def test_spurious_row_is_held_and_changes_nothing(self):
        e = PoseEstimator(p0_th_deg=2.4, confirm=True)
        before = e.sigma_th_deg
        upd = e.update(self.heading(-10.3))
        self.assertFalse(upd.rows[0].accepted)
        self.assertTrue(upd.rows[0].held)
        self.assertEqual(upd.delta, (0.0, 0.0, 0.0))
        self.assertGreater(e.sigma_th_deg, before)        # it did widen P
        upd = e.update(self.heading(+0.3))                 # the next one: nothing there
        self.assertTrue(upd.rows[0].accepted)
        self.assertLess(abs(upd.delta[2]) / D2R, 1.0)

    def test_real_error_is_taken_on_the_second_row(self):
        e = PoseEstimator(p0_th_deg=2.4, confirm=True)
        e.update(self.heading(-10.3))
        upd = e.update(self.heading(-9.8))
        self.assertTrue(upd.rows[0].accepted)
        self.assertLess(upd.delta[2] / D2R, -7.0)

    def test_contradicting_row_past_the_gate_is_held_too(self):
        e = PoseEstimator(p0_xy=0.003, confirm=True)
        e.update(pm.Measurement("s", [pm.Row((1.0, 0.0, 0.0), 0.30, 0.005, "long")]))
        upd = e.update(pm.Measurement("s", [pm.Row((1.0, 0.0, 0.0), -0.90, 0.005, "long")]))
        self.assertTrue(upd.rows[0].held)
        self.assertEqual(upd.delta, (0.0, 0.0, 0.0))

    def test_opposite_facing_lateral_confirms(self):
        """A lateral seen facing east, then facing west: h flipped, the same
        world error -- the sign of z flips too, and it agrees."""
        e = PoseEstimator(p0_xy=0.003, confirm=True)
        e.update(pm.Measurement("s", [pm.Row(pm.left(0.0), 0.06, 0.006, "lat")]))
        e.P[1, 1] = 0.003 ** 2                              # still confident
        upd = e.update(pm.Measurement("s", [pm.Row(pm.left(math.pi), -0.06, 0.006, "lat")]))
        self.assertTrue(upd.rows[0].accepted)
        self.assertGreater(upd.delta[1], 0.04)

    def test_held_is_per_axis(self):
        e = PoseEstimator(p0_th_deg=1.0, p0_xy=0.003, confirm=True)
        e.update(self.heading(-10.0, sigma=1.0))
        e.update(pm.Measurement("s", [pm.Row(pm.left(0.0), 0.001, 0.006, "lat")]))
        self.assertIn("th", e._held)


class TestPredict(unittest.TestCase):
    def test_heading_uncertainty_becomes_lateral_as_the_kart_drives(self):
        e = est(0.001, 2.0)
        e.predict((0.0, 0.0, 0.0), 0.0)
        p_yy = e.P[1, 1]
        e.predict((0.30, 0.0, 0.0), 0.0)
        grown = e.P[1, 1] - p_yy
        # 0.30 m with 2 deg of heading sigma: ~1 cm of lateral sigma.
        self.assertGreater(grown, (0.30 * 2 * D2R) ** 2 * 0.99)
        self.assertGreater(e.P[1, 2], 0.0)                 # and they are correlated

    def test_heading_fix_after_driving_also_moves_the_position(self):
        e = est(0.001, 2.0)
        e.predict((0.0, 0.0, 0.0), 0.0)
        e.predict((0.30, 0.0, 0.0), 0.0)
        upd = e.update(pm.Measurement("reta", [pm.Row(pm.HEADING, 1.0 * D2R,
                                                      0.2 * D2R, "th")]))
        # True heading 1 deg left of the belief all along: the kart also ended
        # ~0.30 * 1 deg = 5 mm left of where it is believed.
        self.assertGreater(upd.delta[1], 0.003)
        self.assertLess(upd.delta[1], 0.006)

    def test_turning_grows_heading_not_lateral_drive_terms(self):
        e = est(0.001, 0.1)
        e.predict((0.0, 0.0, 0.0), 0.0)
        e.predict((0.0, 0.0, math.pi / 2), 0.0)
        self.assertGreater(e.sigma_th_deg, 1.0)
        self.assertLess(e.sigma_xy_m, 0.01)

    def test_rebase_skips_the_jump(self):
        e = est(0.001, 0.1)
        e.predict((0.0, 0.0, 0.0), 0.0)
        e.rebase((0.5, 0.0, 0.0))
        e.predict((0.5, 0.0, 0.0), 0.0)
        self.assertLess(e.sigma_xy_m, 0.002)


class TestTrust(unittest.TestCase):
    def test_a_source_noisier_than_its_sigma_loses_trust(self):
        e = PoseEstimator(adaptive=True, max_refusals=2)
        rng = np.random.default_rng(0)
        for _ in range(40):
            e.P = np.diag([0.02 ** 2, 0.02 ** 2, (1 * D2R) ** 2])
            z = rng.normal(0.0, 0.035)                       # says 1 cm, is ~3x worse
            e.update(pm.Measurement("sonares", [pm.Row((0, 1, 0), z, 0.01, "lat")]))
        self.assertGreater(e.trust["sonares/lat"], 1.5)

    def test_an_honest_source_stays_nominal(self):
        e = PoseEstimator(adaptive=True, gate=1e9)
        rng = np.random.default_rng(1)
        for _ in range(40):
            e.P = np.diag([0.02 ** 2, 0.02 ** 2, (1 * D2R) ** 2])
            z = rng.normal(0.0, math.sqrt(0.02 ** 2 + 0.01 ** 2))
            e.update(pm.Measurement("sonares", [pm.Row((0, 1, 0), z, 0.01, "lat")]))
        self.assertLess(abs(e.trust.get("sonares/lat", 1.0) - 1.0), 0.5)

    def test_a_correction_undone_by_another_source(self):
        e = PoseEstimator(p0_xy=0.05, adaptive=True)
        e.update(pm.Measurement("camera v2", [pm.Row((0, 1, 0), 0.06, 0.01, "lat")]))
        e.P[1, 1] = 0.05 ** 2
        e.update(pm.Measurement("sonares", [pm.Row((0, 1, 0), -0.05, 0.006, "lat")]))
        self.assertGreater(e.trust["camera v2/lat"], 1.0)
        self.assertNotIn("sonares/lat", e.trust)

    def test_off_by_default(self):
        e = PoseEstimator()
        e.update(pm.Measurement("s", [pm.Row((0, 1, 0), 0.3, 0.001, "lat")]))
        self.assertEqual(e.trust, {})


# -- the runner's single entry point ---------------------------------------------------
class FakeLink:
    def __init__(self, odom):
        self.odom = odom

    def latest(self):
        return self.odom, (0.0, 0.0)


class FakeView:
    rows = cols = 10


def runner(fusion):
    r = LiveMazeRunner.__new__(LiveMazeRunner)
    m = SimMirror.__new__(SimMirror)
    m.initial = (0.4, -0.2, 0.3)
    r.mirror = m
    r.odom_ref = (0.0, 0.0, 0.0)
    r.link = FakeLink((0.25, 0.05, 0.4))
    r.origin, r.cell_length, r.view = (0.0, 0.0, 0.0), 0.3, FakeView()
    r.pose_estimator = PoseEstimator()
    r.correction_log = None
    lmr.POSE_FUSION_ENABLED = fusion
    return r


class TestApplyCorrection(unittest.TestCase):
    def tearDown(self):
        lmr.POSE_FUSION_ENABLED = False

    def _belief(self, r):
        return r.mirror.world_pose(r.link.odom, r.odom_ref)

    def test_translation_is_the_old_shift_anchor(self):
        r = runner(False)
        ref = SimMirror.__new__(SimMirror)
        ref.initial = r.mirror.initial
        ref.shift_anchor(0.012, -0.034)
        wx, wy, wth = self._belief(r)
        with redirect_stdout(io.StringIO()):
            d = r._apply_correction(pm.Measurement(
                "sonares", [pm.Row(pm.left(wth), 0.01, 0.006, "lat")],
                (0.012, -0.034, 0.0)), wx, wy, wth)
        self.assertEqual(d, (0.012, -0.034, 0.0))
        self.assertEqual(r.mirror.initial, ref.initial)

    def test_heading_is_the_old_reanchor(self):
        r = runner(False)
        ref = SimMirror.__new__(SimMirror)
        ref.initial = r.mirror.initial
        wx, wy, wth = self._belief(r)
        rel = ref.relative(r.link.odom, r.odom_ref)
        ref.reanchor(rel, (wx + 0.01, wy + 0.02, wth + 0.03))
        with redirect_stdout(io.StringIO()):
            r._apply_correction(pm.Measurement(
                "reta", [pm.Row(pm.HEADING, 0.03, 0.01, "th")], (0.01, 0.02, 0.03),
                rel=rel, base=(wx, wy, wth)), wx, wy, wth)
        np.testing.assert_allclose(r.mirror.initial, ref.initial, atol=1e-15)

    def test_shadow_estimator_still_learns(self):
        r = runner(False)
        before = r.pose_estimator.P.copy()
        wx, wy, wth = self._belief(r)
        with redirect_stdout(io.StringIO()):
            r._apply_correction(pm.Measurement(
                "sonares", [pm.Row(pm.left(wth), 0.0, 0.006, "lat")], (0.0, 0.0, 0.0)),
                wx, wy, wth)
        self.assertLess(r.pose_estimator.P.trace(), before.trace())
        self.assertEqual(r.mirror.initial, (0.4, -0.2, 0.3))   # nothing applied

    def test_fusion_applies_the_weighted_update(self):
        r = runner(True)
        wx, wy, wth = self._belief(r)
        with redirect_stdout(io.StringIO()):
            d = r._apply_correction(pm.Measurement(
                "sonares", [pm.Row(pm.left(wth), 0.02, 0.01, "lat")],
                (pm.left(wth)[0] * 0.02, pm.left(wth)[1] * 0.02, 0.0)), wx, wy, wth)
        lateral = pm.dot(pm.left(wth), d)
        self.assertGreater(lateral, 0.0)
        self.assertLess(lateral, 0.02)                       # weighted, not gain 1
        nx, ny, _nth = self._belief(r)
        self.assertAlmostEqual(nx - wx, d[0], places=9)
        self.assertAlmostEqual(ny - wy, d[1], places=9)


if __name__ == "__main__":
    unittest.main()
