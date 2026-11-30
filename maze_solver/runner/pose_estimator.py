#!/usr/bin/python3
"""
Error-state Kalman filter on the belief (plan_todo.md step 1).

The belief is anchor (+) odometry (shadow/sim_mirror.py). This keeps no pose of
its own -- the anchor stays the single source of truth -- only the covariance
P (3x3, world frame: x, y, theta) of the error e = true - believed:

  predict  every telemetry frame, from how far the BELIEF moved since the last
           one: a random walk along and across the motion, on the heading per
           metre / per radian turned / per second, and the heading error
           turning into lateral error as the kart drives (the F Jacobian --
           1 deg of heading over a 30 cm leg is 0.52 cm to the side, thesis
           4.13).
  update   per Measurement row (h . e = z +- sigma), sequentially, each gated
           on its normalised innovation y^2/S. The result is the correction
           delta to ADD to the belief (the runner moves the anchor by it).

With POSE_FUSION_ENABLED off the runner applies the modules' own corrections
and calls `update` only to log (shadow): P then describes the estimator's own
estimate, not the one applied -- good enough to see what the gate would do.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from runner.constants import (FUSION_GATE_CHI2, FUSION_GATE_CONFIRM, FUSION_GATE_MAX_REFUSALS,
                              FUSION_P0_TH_DEG, FUSION_P0_XY_M,
                              FUSION_Q_LAT_M_PER_SQRT_M, FUSION_Q_LONG_M_PER_SQRT_M,
                              FUSION_Q_TH_DEG_PER_SQRT_M, FUSION_Q_TH_DEG_PER_SQRT_RAD,
                              FUSION_Q_TH_DEG_PER_SQRT_S, FUSION_Q_XY_M_PER_SQRT_RAD)
from runner.constants import (TRUST_MAX, TRUST_MIN, TRUST_MIN_COUNT, TRUST_NIS_ALPHA,
                              TRUST_NIS_HIGH, TRUST_NIS_LOW, TRUST_STEP,
                              TRUST_UNDONE_FRACTION, TRUST_UNDONE_MAX_TRAVEL_M,
                              TRUST_UNDONE_STEP)
from runner.pose_measure import Measurement, Row

D2R = math.pi / 180.0


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class RowResult:
    row: Row
    innovation: float          # y = z - h . delta (before this row)
    s: float                   # h P h' + R
    nis: float                 # y^2 / S
    accepted: bool
    forced: bool = False       # accepted after FUSION_GATE_MAX_REFUSALS refusals
    held: bool = False         # FUSION_GATE_CONFIRM: past the gate, waiting for the next row


@dataclass
class Update:
    source: str
    delta: Tuple[float, float, float]
    rows: List[RowResult] = field(default_factory=list)
    p_before: Optional[np.ndarray] = None
    p_after: Optional[np.ndarray] = None

    @property
    def accepted(self) -> int:
        return sum(1 for r in self.rows if r.accepted)

    def describe(self) -> str:
        parts = []
        for r in self.rows:
            unit = "deg" if r.row.axis == "th" else "cm"
            k = 1.0 / D2R if r.row.axis == "th" else 100.0
            tag = ("ok" if r.accepted and not r.forced else "forcado" if r.forced
                   else "retida" if r.held else "recusado")
            parts.append(f"{r.row.axis} {r.row.z * k:+.1f}{unit} nis {r.nis:.1f} {tag}")
        dx, dy, dth = self.delta
        return (f"fusao {self.source}: {', '.join(parts) or 'sem linhas'} -> "
                f"({dx * 100:+.1f}, {dy * 100:+.1f}) cm {dth / D2R:+.2f} deg")


class PoseEstimator:
    def __init__(self, p0_xy: float = FUSION_P0_XY_M, p0_th_deg: float = FUSION_P0_TH_DEG,
                 gate: float = FUSION_GATE_CHI2, max_refusals: int = FUSION_GATE_MAX_REFUSALS,
                 adaptive: bool = False, trust: Optional[Dict[str, float]] = None,
                 confirm: bool = FUSION_GATE_CONFIRM):
        # ADAPTIVE_SENSOR_TRUST: "source/axis" -> variance multiplier, shared
        # with the error memory (persisted); and its running NIS.
        self.adaptive = adaptive
        self.trust: Dict[str, float] = trust if trust is not None else {}
        self._nis: Dict[str, Tuple[float, int]] = {}
        self._last_applied: Dict[str, Tuple[str, np.ndarray, float, float]] = {}
        self.gate = gate
        self.max_refusals = max_refusals
        self.confirm = confirm
        # FUSION_GATE_CONFIRM: per axis, the row held past the gate --
        # (h, y, var) -- until the next row of that axis confirms or not.
        self._held: Dict[str, Tuple[np.ndarray, float, float]] = {}
        self.P = np.diag([p0_xy ** 2, p0_xy ** 2, (p0_th_deg * D2R) ** 2])
        self._last: Optional[Tuple[float, float, float]] = None
        self._last_t: Optional[float] = None
        self._refusals: Dict[str, int] = {}
        self.updates = 0
        self.travel_m = 0.0
        self.turned_rad = 0.0

    # -- predict -----------------------------------------------------------------
    def rebase(self, pose, t: Optional[float] = None) -> None:
        """The belief jumped (a correction moved the anchor): the next predict
        measures motion from here, not across the jump."""
        self._last = tuple(pose)
        if t is not None:
            self._last_t = t

    def predict(self, pose, t: float):
        """Grow P by the motion of the belief from the last call to `pose`.
        Returns that motion (world dx, dy, signed dth), None on the first call."""
        if self._last is None:
            self.rebase(pose, t)
            return None
        x0, y0, th0 = self._last
        x1, y1, th1 = pose
        dt = max(0.0, t - (self._last_t if self._last_t is not None else t))
        self._last, self._last_t = (x1, y1, th1), t
        dx, dy = x1 - x0, y1 - y0
        d = math.hypot(dx, dy)
        dth = abs(_wrap(th1 - th0))
        self.travel_m += d
        self.turned_rad += dth

        # Heading error -> position error as the kart moves.
        F = np.eye(3)
        F[0, 2] = -dy
        F[1, 2] = dx
        P = F @ self.P @ F.T

        thm = th0 + _wrap(th1 - th0) / 2.0
        c, s = math.cos(thm), math.sin(thm)
        rot = np.array([[c, -s], [s, c]])
        q_xy_turn = FUSION_Q_XY_M_PER_SQRT_RAD ** 2 * dth
        body = np.diag([FUSION_Q_LONG_M_PER_SQRT_M ** 2 * d + q_xy_turn,
                        FUSION_Q_LAT_M_PER_SQRT_M ** 2 * d + q_xy_turn])
        P[:2, :2] += rot @ body @ rot.T
        P[2, 2] += ((FUSION_Q_TH_DEG_PER_SQRT_M * D2R) ** 2 * d
                    + (FUSION_Q_TH_DEG_PER_SQRT_RAD * D2R) ** 2 * dth
                    + (FUSION_Q_TH_DEG_PER_SQRT_S * D2R) ** 2 * dt)
        self.P = 0.5 * (P + P.T)
        return dx, dy, _wrap(th1 - th0)

    def inflate(self, sigma_xy_m: float = 0.0, sigma_th_deg: float = 0.0) -> None:
        """Odometry not trusted (slip, a leg that stopped short)."""
        self.P[0, 0] += sigma_xy_m ** 2
        self.P[1, 1] += sigma_xy_m ** 2
        self.P[2, 2] += (sigma_th_deg * D2R) ** 2

    # -- update -------------------------------------------------------------------
    def update(self, m: Measurement, commit: bool = True) -> Update:
        """Fuse the rows of `m` in order. Returns the correction to add to the
        belief. `commit` False: compute only (P is left as it was)."""
        P = self.P.copy()
        delta = np.zeros(3)
        out = Update(m.source, (0.0, 0.0, 0.0), p_before=self.P.copy())
        for row in m.rows:
            h = np.asarray(row.h, dtype=float)
            tkey = f"{m.source}/{row.axis}"
            var = max(row.var, 1e-12) * (self.trust.get(tkey, 1.0) if self.adaptive else 1.0)
            y = row.z - float(h @ delta)
            hph = float(h @ P @ h)
            s = hph + var
            nis = y * y / s
            if commit and self.adaptive:
                self._note_nis(tkey, nis)      # refused rows count most
            # Refusals count per AXIS, whichever sensor: the lateral refused by
            # the side pair, then by the lateral reference, then by the line fit
            # is one estimator too sure of itself, not three bad sensors
            # (tools/simulated_real_based_model.py: per source, a 10 deg heading
            # error no sensor sees diverges the belief).
            key = row.axis
            forced = False
            if nis > self.gate and self.confirm:
                held = self._held.get(key)
                agrees = held is not None and self._agrees(held, h, y, var)
                # Widen P along h until the innovation is plausible -- the
                # estimator may be too sure of itself -- either way.
                hh = float(h @ h)
                P = P + max(y * y - s, 0.0) / (hh * hh) * np.outer(h, h)
                if not agrees:
                    if commit:
                        self._held[key] = (h.copy(), y, var)
                    out.rows.append(RowResult(row, y, s, nis, False, held=True))
                    continue
                hph = float(h @ P @ h)
                s = hph + var
                forced = True
            elif nis > self.gate:
                n = self._refusals.get(key, 0) + 1
                if n <= self.max_refusals:
                    if commit:
                        self._refusals[key] = n
                    out.rows.append(RowResult(row, y, s, nis, False))
                    continue
                # Refused over and over: P is too small, not the sensor wrong
                # every time. Widen P along h until the innovation is plausible
                # (S = y^2), then take the row as usual -- mostly believing it.
                hh = float(h @ h)
                P = P + max(y * y - s, 0.0) / (hh * hh) * np.outer(h, h)
                hph = float(h @ P @ h)
                s = hph + var
                forced = True
            if commit:
                self._refusals[key] = 0
                self._held.pop(key, None)
            k = (P @ h) / s
            if commit and self.adaptive:
                self._note_undone(tkey, row, h, k * y)
            delta = delta + k * y
            ikh = np.eye(3) - np.outer(k, h)
            P = ikh @ P @ ikh.T + var * np.outer(k, k)
            out.rows.append(RowResult(row, y, s, nis, True, forced))
        out.delta = (float(delta[0]), float(delta[1]), float(delta[2]))
        P = 0.5 * (P + P.T)
        out.p_after = P.copy()
        if commit:
            self.P = P
            self.updates += 1
        return out

    def _agrees(self, held, h, y, var) -> bool:
        """The held row and this one say the same thing: the held claim seen
        along this row's h (a lateral facing the other way flips its sign)
        has this row's sign and at least half its size. Not "within the gate
        of it": a real error GROWS between rows (a stalled turn's heading
        turns into lateral leg after leg), and the strict test kept holding
        it -- tools/simulated_real_based_model.py faults, tcc with stalls:
        lateral rms 6.8 cm strict, 4.7 this; identical without stalls."""
        h0, y0, _var0 = held
        e0 = h0 * (y0 / float(h0 @ h0))           # the error the held row claimed
        y0_here = float(h @ e0)
        return y0_here * y > 0.0 and abs(y) >= 0.5 * abs(y0_here)

    # -- adaptive trust ---------------------------------------------------------------
    def _note_nis(self, tkey: str, nis: float) -> None:
        mean, n = self._nis.get(tkey, (1.0, 0))
        mean = (1.0 - TRUST_NIS_ALPHA) * mean + TRUST_NIS_ALPHA * nis
        n += 1
        self._nis[tkey] = (mean, n)
        if n >= TRUST_MIN_COUNT:
            t = self.trust.get(tkey, 1.0)
            if mean > TRUST_NIS_HIGH:
                t *= TRUST_STEP
            elif mean < TRUST_NIS_LOW:
                t /= TRUST_STEP
            self.trust[tkey] = float(np.clip(t, TRUST_MIN, TRUST_MAX))

    def _note_undone(self, tkey: str, row: Row, h: np.ndarray, step: np.ndarray) -> None:
        # Undone: another source, the kart still where it was, pulls this axis
        # back by a good part of what the last source moved it.
        group = "th" if row.axis == "th" else "xy"
        prev = self._last_applied.get(group)
        applied = float(h @ step)
        if prev is not None:
            pkey, ph, pmoved, ptravel = prev
            if (pkey.split("/")[0] != tkey.split("/")[0]
                    and self.travel_m - ptravel <= TRUST_UNDONE_MAX_TRAVEL_M
                    and abs(float(ph @ h)) > 0.9):
                back = float(ph @ step)
                if back * pmoved < 0 and abs(back) >= TRUST_UNDONE_FRACTION * abs(pmoved):
                    self.trust[pkey] = float(np.clip(self.trust.get(pkey, 1.0) * TRUST_UNDONE_STEP,
                                                     TRUST_MIN, TRUST_MAX))
        self._last_applied[group] = (tkey, h, applied, self.travel_m)

    def trust_line(self) -> str:
        items = [f"{k} x{v:.2f}" for k, v in sorted(self.trust.items()) if abs(v - 1.0) > 0.01]
        return "confianca: " + (", ".join(items) if items else "todas nominais")

    # -- readouts ------------------------------------------------------------------
    @property
    def sigma_th_deg(self) -> float:
        return math.sqrt(max(self.P[2, 2], 0.0)) / D2R

    @property
    def sigma_xy_m(self) -> float:
        """The largest position sigma (the ellipse's semi-major axis)."""
        return math.sqrt(max(float(np.linalg.eigvalsh(self.P[:2, :2]).max()), 0.0))

    def sigma_along(self, h) -> float:
        h = np.asarray(h, dtype=float)
        return math.sqrt(max(float(h @ self.P @ h), 0.0))

    def ellipse(self, k: float = 2.0) -> Tuple[float, float, float]:
        """(semi-major, semi-minor, angle) of the k-sigma position ellipse."""
        w, v = np.linalg.eigh(self.P[:2, :2])
        w = np.clip(w, 0.0, None)
        return (k * math.sqrt(w[1]), k * math.sqrt(w[0]),
                math.atan2(v[1, 1], v[0, 1]))

    def describe(self) -> str:
        return (f"sigma xy {self.sigma_xy_m * 100:.1f} cm, "
                f"rumo {self.sigma_th_deg:.2f} deg")
