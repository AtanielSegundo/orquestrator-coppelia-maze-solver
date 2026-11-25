#!/usr/bin/python3
"""
The HC-SR04 sees a cone, not a ray (plan_todo.md step 4, SONAR_CONE_MODEL).

The map prediction everywhere else is one ray down the beam's axis. A sonar
reports the NEAREST echo inside its ~15 deg cone (thesis 2.2.1), so near a box
corner it reads the corner, and the ray-based check calls it "parede errada?"
-- in the 2026-11-19 run, 3 % of the left, 8 % of the right and 12 % of the
front readings. Two things follow:

  cone_range   nearest hit over a fan of rays across +-CONE_HALF_ANGLE_DEG,
               each cast from the sensor face. Where it is clearly shorter
               than the axis ray, a corner is in the cone: a reading that
               matches it is explained (and unusable as a wall), not a lost
               belief.
  wide_limit   with POSE_FUSION, the residual a reading may have is not a fixed
               8/10/15 cm but k sigma of (belief along the beam + sensor),
               capped by SONAR_HARD_MAX_ERROR_M: after many cells without a
               fix a 12 cm residual is drift, not a wrong wall.
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

from runner.constants import (SONAR_CONE_CORNER_M, SONAR_CONE_HALF_ANGLE_DEG,
                              SONAR_CONE_RAYS, SONAR_GATE_K, SONAR_HARD_MAX_ERROR_M,
                              SONAR_SENSOR_SIGMA_M, SONAR_BORDER_IS_WALL)
from runner.range_fix import predict_range


def cone_range(view, origin, cell_length, wx, wy, beam: float, reach: float,
               sensor_offset_m: float) -> Tuple[Optional[float], Optional[tuple]]:
    """(nearest range over the cone, the cell it hit), from the sensor face
    at `sensor_offset_m` along `beam` from the believed centre."""
    sx = wx + math.cos(beam) * sensor_offset_m
    sy = wy + math.sin(beam) * sensor_offset_m
    half = math.radians(SONAR_CONE_HALF_ANGLE_DEG)
    n = max(SONAR_CONE_RAYS, 1)
    best, cell = None, None
    for k in range(n):
        a = beam + (0.0 if n == 1 else -half + 2.0 * half * k / (n - 1))
        r, c = predict_range(view, origin, cell_length, sx, sy, a, reach,
                             sensor_offset_m=0.0, border_is_wall=SONAR_BORDER_IS_WALL)
        if r is not None and (best is None or r < best):
            best, cell = r, c
    return best, cell


def corner_explains(view, origin, cell_length, wx, wy, beam, reach, sensor_offset_m,
                    ray_expected_m: float, measured_m: float) -> Optional[str]:
    """Why a big residual is a corner in the cone, or None when it is not."""
    cone, cell = cone_range(view, origin, cell_length, wx, wy, beam, reach, sensor_offset_m)
    if cone is None or cone > ray_expected_m - SONAR_CONE_CORNER_M:
        return None
    if abs(measured_m - cone) >= abs(measured_m - ray_expected_m):
        return None
    return f"quina de {cell} no cone (prevista {cone * 100:.1f} cm)"


def wide_limit(belief_sigma: Optional[Callable[[float], float]], beam: float,
               fixed_m: float) -> float:
    """The residual a reading along `beam` may have: the fixed limit, or
    SONAR_GATE_K sigma when the belief is that uncertain, never past the hard
    cap."""
    if belief_sigma is None:
        return fixed_m
    s = belief_sigma(beam)
    if s is None:
        return fixed_m
    k = SONAR_GATE_K * math.sqrt(s * s + SONAR_SENSOR_SIGMA_M ** 2)
    return min(max(fixed_m, k), SONAR_HARD_MAX_ERROR_M)
