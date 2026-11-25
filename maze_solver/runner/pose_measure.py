#!/usr/bin/python3
"""
One belief correction, as data (plan_todo.md step 0).

Every module that corrects the belief -- side sonars, front range fix, sweep,
closest obstacle reference, line fit, camera v1/v2 -- used to move the anchor
itself, by its own amount at gain 1. Now it describes what it saw:

    Row:  h . e = z  (+- sigma)

with e = (ex, ey, eth) = TRUE pose - BELIEVED pose, in the world frame, at the
moment the session started (so several rows of one session can be fused
together), h the direction observed (a unit vector in x/y for a distance, or
(0, 0, 1) for the heading) and z what the sensor says that component of the
error is.

`legacy` keeps the correction the module would have applied by itself (with
its own deadbands and gains): with POSE_FUSION_ENABLED off that is exactly what
the runner applies, so the refactor changes nothing.

`rel` is the odometry motion the correction refers to (see SimMirror.reanchor):
None for "now". `base` is the believed pose the legacy correction is added to
(the module's own reference), None for the belief at `rel`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

Pose = Tuple[float, float, float]


@dataclass(frozen=True)
class Row:
    h: Tuple[float, float, float]
    z: float
    sigma: float
    axis: str                      # "lat" | "long" | "th" | "x" | "y" -- for logs and gating

    @property
    def var(self) -> float:
        return self.sigma * self.sigma


@dataclass
class Measurement:
    source: str
    rows: List[Row] = field(default_factory=list)
    legacy: Pose = (0.0, 0.0, 0.0)     # world (dx, dy, dth) the module would apply
    rel: Optional[Pose] = None
    base: Optional[Pose] = None
    note: str = ""

    @property
    def legacy_is_zero(self) -> bool:
        return not any(self.legacy)


def fwd(th: float) -> Tuple[float, float, float]:
    return (math.cos(th), math.sin(th), 0.0)


def left(th: float) -> Tuple[float, float, float]:
    return (-math.sin(th), math.cos(th), 0.0)


HEADING = (0.0, 0.0, 1.0)


def dot(h, v) -> float:
    return h[0] * v[0] + h[1] * v[1] + (h[2] * v[2] if len(v) > 2 else 0.0)


def local_to_world(th: float, along: float, lateral: float) -> Tuple[float, float]:
    """(along the heading, to its left) -> world (dx, dy)."""
    c, s = math.cos(th), math.sin(th)
    return c * along - s * lateral, s * along + c * lateral


def world_to_local(th: float, dx: float, dy: float) -> Tuple[float, float]:
    """World (dx, dy) -> (along the heading, to its left)."""
    c, s = math.cos(th), math.sin(th)
    return c * dx + s * dy, -s * dx + c * dy


def front_sigma(range_m: Optional[float], base: float, per_m: float) -> float:
    return base + per_m * (range_m or 0.0)
