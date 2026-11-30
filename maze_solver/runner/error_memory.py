#!/usr/bin/python3
"""
Memory of SYSTEMATIC motion errors, across runs (plan_todo.md step 2).

Every accepted correction says how wrong the belief had become since the last
fix of that axis. Part of that is noise; part repeats every time -- the thesis
(2.2.2, after Borenstein & Feng) calls it the systematic error, the part
calibration can remove. This learns it online:

  heading   e_th = b_ccw * rad turned left + b_cw * rad turned right
                   + b_m * metres driven                 (since the last fix)
  scale     e_xy . h = s * (D . h) + c * [longitudinal row]
                                      D = displacement since the last fix
                                      along that axis, h the row's direction;
                                      c a CONSTANT per front-sonar fix -- a
                                      sensor offset, not a scale (without it
                                      the 2026-11-26 run's ~2.4 cm front bias
                                      was learned as a -4.6 % "scale")
  shortfall per leg mode ("goto", "reto", "re"): how far short of its target
            the leg stopped, along the leg (the 2026-11-19 run: 0.83 cm on
            all four directions, robust sigma 0.3 cm)

each as a recursive least squares with forgetting (ERROR_MEMORY_FORGET), with
its residual variance, so every coefficient carries a standard error. A
coefficient is USED only with ERROR_MEMORY_APPLY, after
ERROR_MEMORY_MIN_SAMPLES fixes, and while |b| > ERROR_MEMORY_Z * se:

  * the goto target is moved along the leg by the learned shortfall;
  * the expected heading / scale error of the motion since the last arrival
    is added to the belief at the next arrival, before the sensors look
    (extrapolated -- the sensors then only correct what is left).

The memory is kept per key (ERROR_MEMORY_KEY: kart and floor), in
maze_solver/logs/error_memory.json, so a different floor starts from scratch
instead of inheriting someone else's bias.
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from runner.constants import (ERROR_MEMORY_FORGET, ERROR_MEMORY_MAX_SCALE,
                              ERROR_MEMORY_APPLY_SCALE, ERROR_MEMORY_MAX_SCALE_BIAS_CORR,
                              ERROR_MEMORY_MAX_SHORTFALL_M, ERROR_MEMORY_MAX_TURN_DEG_PER_RAD,
                              ERROR_MEMORY_MIN_SAMPLES, ERROR_MEMORY_Z)

TH_FEATURES = ("ccw_rad", "cw_rad", "m")


class Rls:
    """y = b . x + noise, recursive least squares with forgetting `lam`."""

    def __init__(self, n: int, lam: float = ERROR_MEMORY_FORGET, p0: float = 1e4):
        self.n = n
        self.lam = lam
        self.b = np.zeros(n)
        self.P = np.eye(n) * p0
        self.var = 0.0                 # EW residual variance
        self.count = 0

    def update(self, x, y: float) -> None:
        x = np.asarray(x, dtype=float)
        if not np.any(x):
            return
        r = y - float(self.b @ x)
        px = self.P @ x
        k = px / (self.lam + float(x @ px))
        self.b = self.b + k * r
        self.P = (self.P - np.outer(k, px)) / self.lam
        self.count += 1
        a = 1.0 / min(self.count, 1.0 / (1.0 - self.lam))
        self.var = (1 - a) * self.var + a * r * r

    def se(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.P) * self.var, 0.0, None))

    def significant(self, z: float = ERROR_MEMORY_Z,
                    min_samples: int = ERROR_MEMORY_MIN_SAMPLES) -> np.ndarray:
        """b where it is trusted, 0 elsewhere."""
        if self.count < min_samples:
            return np.zeros(self.n)
        se = self.se()
        return np.where(np.abs(self.b) > z * se, self.b, 0.0)

    def to_dict(self) -> dict:
        return {"b": self.b.tolist(), "P": self.P.tolist(), "var": self.var,
                "count": self.count, "lam": self.lam}

    @classmethod
    def from_dict(cls, d: dict) -> "Rls":
        r = cls(len(d["b"]), d.get("lam", ERROR_MEMORY_FORGET))
        r.b, r.P = np.array(d["b"], dtype=float), np.array(d["P"], dtype=float)
        r.var, r.count = float(d.get("var", 0.0)), int(d.get("count", 0))
        return r


class ErrorMemory:
    def __init__(self, path: Optional[str], key: str = "default", apply: bool = False):
        self.path = path
        self.key = key
        self.apply = apply
        self.th = Rls(len(TH_FEATURES))
        self.scale = Rls(2)                # [scale, longitudinal sensor bias]
        self.short: Dict[str, Rls] = {}
        # ADAPTIVE_SENSOR_TRUST multipliers ("source/axis" -> x), shared with
        # the PoseEstimator and kept here so they carry over runs.
        self.trust: Dict[str, float] = {}
        # Since the last fix of each axis: the motion, and the feed-forward
        # already put into the belief (the error would have been that much
        # bigger without it -- learn from the total).
        self._th_x = np.zeros(len(TH_FEATURES))
        self._th_ff = 0.0
        self._D = np.zeros(2)
        self._xy_ff = np.zeros(2)
        # Feed-forward not yet applied (motion since the last arrival).
        self.pending_th = 0.0
        self.pending_xy = np.zeros(2)
        self.loaded = False
        if path:
            self.load()

    # -- persistence ----------------------------------------------------------------
    def load(self) -> None:
        try:
            with open(self.path, encoding="utf-8") as fp:
                d = json.load(fp).get(self.key)
        except (OSError, ValueError):
            return
        if not d:
            return
        self.th = Rls.from_dict(d["th"])
        scale = Rls.from_dict(d["scale"])
        # Memories saved before the bias term (1 feature): the scale they
        # learned had the front bias in it -- start the scale over.
        self.scale = scale if scale.n == 2 else Rls(2)
        self.short = {k: Rls.from_dict(v) for k, v in d.get("short", {}).items()}
        self.trust.update({k: float(v) for k, v in d.get("trust", {}).items()})
        self.loaded = True

    def save(self) -> None:
        if not self.path:
            return
        try:
            with open(self.path, encoding="utf-8") as fp:
                everything = json.load(fp)
        except (OSError, ValueError):
            everything = {}
        everything[self.key] = {"th": self.th.to_dict(), "scale": self.scale.to_dict(),
                                "short": {k: v.to_dict() for k, v in self.short.items()},
                                "trust": dict(self.trust)}
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump(everything, fp, indent=1)
        os.replace(tmp, self.path)

    # -- motion ------------------------------------------------------------------------
    def note_motion(self, dx: float, dy: float, dth: float) -> None:
        """Belief motion of one telemetry frame (world dx, dy, signed dth)."""
        d = math.hypot(dx, dy)
        x = np.array([max(dth, 0.0), max(-dth, 0.0), d])
        self._th_x += x
        self._D += (dx, dy)
        if self.apply:
            self.pending_th += float(self.turn_bias() @ x)
            self.pending_xy += self.scale_bias() * np.array([dx, dy])

    def turn_bias(self) -> np.ndarray:
        b = self.th.significant()
        lim = math.radians(ERROR_MEMORY_MAX_TURN_DEG_PER_RAD)
        b[:2] = np.clip(b[:2], -lim, lim)
        b[2] = float(np.clip(b[2], -lim, lim))
        return b

    def scale_separable(self) -> bool:
        """The scale estimate is not just the front bias in disguise: the two
        are not too correlated (fixes at varied distances)."""
        P = self.scale.P
        d = math.sqrt(max(P[0, 0] * P[1, 1], 1e-30))
        return abs(P[0, 1]) / d <= ERROR_MEMORY_MAX_SCALE_BIAS_CORR

    def scale_bias(self) -> float:
        if not ERROR_MEMORY_APPLY_SCALE or not self.scale_separable():
            return 0.0
        return float(np.clip(self.scale.significant()[0], -ERROR_MEMORY_MAX_SCALE,
                             ERROR_MEMORY_MAX_SCALE))

    def take_pending(self) -> Tuple[float, float, float]:
        """The extrapolated correction to add to the belief now, (dx, dy, dth);
        accounted as feed-forward of the axes it touches."""
        dx, dy = (float(v) for v in self.pending_xy)
        dth = self.pending_th
        self._xy_ff += self.pending_xy
        self._th_ff += dth
        self.pending_xy = np.zeros(2)
        self.pending_th = 0.0
        return dx, dy, dth

    # -- learning ---------------------------------------------------------------------------
    def observe(self, rows: List) -> None:
        """Rows of one correction that were actually applied (pose_measure.Row).

        Learned from z (the innovation), also under the fusion: what a partial
        update leaves for the next fix shows up there as a constant, which the
        scale's constant term takes -- the scale itself comes out right (K 0.3
        to 1: -2.05 % for a true -2.00 %), while learning from the applied K*z
        under-reads it (-0.62 % at K 0.3). Checked 2026-11-26."""
        th_rows = [r for r in rows if r.axis == "th"]
        xy_rows = [r for r in rows if r.axis != "th"]
        if th_rows:
            z = sum(r.z for r in th_rows) / len(th_rows)
            self.th.update(self._th_x, z + self._th_ff)
            self._th_x[:] = 0.0
            self._th_ff = 0.0
        for r in xy_rows:
            h = np.array(r.h[:2], dtype=float)
            x = float(self._D @ h)
            front = 1.0 if r.axis == "long" else 0.0
            if abs(x) > 0.05 or front:
                self.scale.update([x, front], r.z + float(self._xy_ff @ h))
            # This axis is fixed: forget the motion and feed-forward along it.
            self._D -= float(self._D @ h) * h
            self._xy_ff -= float(self._xy_ff @ h) * h

    def observe_shortfall(self, mode: str, along_m: float) -> None:
        if abs(along_m) > 3 * ERROR_MEMORY_MAX_SHORTFALL_M:
            return                    # stalled, blocked: not the systematic part
        self.short.setdefault(mode, Rls(1)).update([1.0], along_m)

    def shortfall(self, mode: str) -> float:
        """The learned shortfall to add to that mode's target (0 when untrusted
        or ERROR_MEMORY_APPLY is off)."""
        r = self.short.get(mode)
        if not self.apply or r is None:
            return 0.0
        return float(np.clip(r.significant()[0], -ERROR_MEMORY_MAX_SHORTFALL_M,
                             ERROR_MEMORY_MAX_SHORTFALL_M))

    # -- report ------------------------------------------------------------------------------
    def describe(self) -> str:
        b, se = self.th.b, self.th.se()
        sb, sse = self.scale.b, self.scale.se()
        parts = [f"rumo/rad esq {math.degrees(b[0]):+.2f}+-{math.degrees(se[0]):.2f} deg, "
                 f"dir {math.degrees(b[1]):+.2f}+-{math.degrees(se[1]):.2f} deg, "
                 f"por m {math.degrees(b[2]):+.2f}+-{math.degrees(se[2]):.2f} deg "
                 f"({self.th.count} fix)",
                 f"escala {sb[0] * 100:+.2f}+-{sse[0] * 100:.2f} % ({self.scale.count}"
                 f"{'' if self.scale_separable() else ', nao separavel do vies'}"
                 f"{'' if ERROR_MEMORY_APPLY_SCALE else ', nao aplicada (ERROR_MEMORY_APPLY_SCALE)'})",
                 f"vies longitudinal do sonar frontal {sb[1] * 100:+.2f}+-{sse[1] * 100:.2f} cm "
                 f"(so informado: calibrar SENSOR_FORWARD_OFFSET_M)"]
        for mode, r in sorted(self.short.items()):
            parts.append(f"falta {mode} {r.b[0] * 100:+.2f}+-{r.se()[0] * 100:.2f} cm "
                         f"({r.count})")
        return f"memoria [{self.key}{', aplicando' if self.apply else ', so aprende'}]: " \
               + "; ".join(parts)
