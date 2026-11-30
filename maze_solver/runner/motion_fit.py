#!/usr/bin/python3
"""
Heading and lateral from the side sonars WHILE the kart drives a leg
(plan_todo.md step 3, IN_MOTION_SONAR_FIT).

The line fit (runner/line_fit.py) stops the kart three to eight times along a
cell to get points on each side wall; SonarService already records every
telemetry frame while the kart moves -- odometry pose and the three sonars,
~15 per second, ~1.3 cm apart at 0.2 m/s. A straight leg therefore carries a
free line fit per traversed cell box:

  * frames on the leg's axis (the turn phases are dropped), mapped to the
    world through the anchor;
  * per traversed cell, the frames inside its box, per side, the samples the
    map says see the neighbour wall with a plausible residual -- the same
    _side_line as the stop-based fit, so the same gates (rms, heading limit);
  * heading: every usable line, inverse-variance weighted; lateral: the last
    cell's (the one the kart stops in), from the pair when it agrees.

Integer-cm readings are NOT dithered by the motion: driving parallel to a
wall, the side range only changes by the heading error (0.5 cm per degree over
a 30 cm cell), so the readings stay on one or two whole-cm steps
(plan_todo_impacts.md, section 3). The line's sigma therefore never assumes a
point better than the 1 cm step allows (1/sqrt(12) cm): a long box gives a
usable heading, a short one a wide sigma the estimator weighs down.

The output is a pose_measure Measurement with rows only: with POSE_FUSION off
nothing is applied (shadow / logging), with it on the estimator weighs it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import Coppelia.helpers as cop
from runner import pose_measure as pm
from runner.constants import (FUSION_SIGMA_LINE_LAT_M, FUSION_SIGMA_LINE_TH_MIN_DEG,
                              IN_MOTION_SIGMA_LAT_SINGLE_M, IN_MOTION_BOX_MARGIN_M,
                              IN_MOTION_MAX_OFF_AXIS_DEG, IN_MOTION_MIN_KEEP_FRACTION,
                              IN_MOTION_MIN_SAMPLES, IN_MOTION_MIN_SPAN_M,
                              IN_MOTION_SIGMA_SCALE, IN_MOTION_SINGLE_LINE_MAX_DEG,
                              SIDE_SONAR_MAX_TRUSTED_CM,
                              SIDE_SONAR_MIN_CM, SIDE_SONAR_NO_ECHO_CM,
                              SIDE_SONAR_PAIR_MAX_COMMON_M, SIDE_SONAR_PAIR_MAX_ERROR_M)
from runner.line_fit import (HALF_PI, SideLine, Stop, _side_line, _u, not_adjacent,
                             raytrace)
from runner.side_sonar import SIDES, sonar_bias_m


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class CellLines:
    cell: tuple
    lines: List[SideLine] = field(default_factory=list)
    samples: Dict[str, int] = field(default_factory=dict)
    why: Dict[str, str] = field(default_factory=dict)


@dataclass
class MotionFit:
    heading: Optional[float] = None
    heading_sigma: Optional[float] = None
    lateral: Optional[float] = None
    lateral_sigma: Optional[float] = None
    axis: float = 0.0
    cells: List[CellLines] = field(default_factory=list)
    frames: int = 0
    lines_n: int = 0
    # IN_MOTION_SINGLE_LINE_MAX_DEG: a single line claimed this heading --
    # not fused; the stop-based line fit should check it.
    suspect: Optional[float] = None

    def rows(self) -> List[pm.Row]:
        out = []
        if self.heading is not None:
            out.append(pm.Row(pm.HEADING, self.heading, self.heading_sigma, "th"))
        if self.lateral is not None:
            out.append(pm.Row(pm.left(self.axis), self.lateral, self.lateral_sigma, "lat"))
        return out

    def summary(self) -> str:
        h = "nada" if self.heading is None else (
            f"{math.degrees(self.heading):+.2f}+-{math.degrees(self.heading_sigma):.2f} deg")
        la = "nada" if self.lateral is None else (
            f"{self.lateral * 100:+.1f}+-{self.lateral_sigma * 100:.1f} cm")
        parts = []
        for c in self.cells:
            used = ", ".join(f"{l.tag[0].upper()} {math.degrees(l.heading):+.1f} deg/"
                             f"{l.samples_n} pts" for l in c.lines) or "nada"
            why = "; ".join(f"{t}: {w}" for t, w in c.why.items())
            parts.append(f"{c.cell}: {used}" + (f" ({why})" if why else ""))
        if self.suspect is not None:
            h = (f"nada (uma reta so diz {math.degrees(self.suspect):+.1f} deg: "
                 f"implausivel, a reta parada confere)")
        return f"em movimento ({self.frames} quadros): rumo {h}, lateral {la} [{' | '.join(parts)}]"


def _usable_sample(view, origin, cell_length, pose, tag, cm, cell, bias) -> bool:
    if cm is None or cm >= SIDE_SONAR_NO_ECHO_CM - 0.5:
        return False
    if cm < SIDE_SONAR_MIN_CM or cm > SIDE_SONAR_MAX_TRUSTED_CM:
        return False
    r_pred, hit = raytrace(view, origin, cell_length, pose, tag)
    if r_pred is None or not_adjacent(origin, cell_length, cell, tag, pose[2], hit) is not None:
        return False
    return abs(cm / 100.0 - bias - r_pred) <= SIDE_SONAR_PAIR_MAX_ERROR_M


def _line_sigma(line: SideLine, n: int, span: float) -> float:
    rms = max(line.rms or 0.0, 0.01 / math.sqrt(12.0))     # the 1 cm step
    return rms * math.sqrt(12.0 / max(n, 2)) / max(span, 0.05)


def fit_leg(view, origin, cell_length, frames: Sequence[Tuple[tuple, dict]],
            cells: Sequence[tuple], axis: float) -> MotionFit:
    """`frames`: (believed world pose, {tag: raw cm}) of the leg, oldest
    first; `cells`: the cells it traversed, in order; `axis`: the heading the
    kart faced on the straight part."""
    out = MotionFit(axis=axis)
    on_axis = [(p, v) for p, v in frames
               if abs(math.degrees(_wrap(p[2] - axis))) <= IN_MOTION_MAX_OFF_AXIS_DEG]
    out.frames = len(on_axis)
    if not on_axis:
        return out
    along = _u(axis)
    left_n = _u(axis + HALF_PI)
    bias = sonar_bias_m(cell_length)
    half = cell_length / 2.0 - IN_MOTION_BOX_MARGIN_M
    heads, weights = [], []
    for cell in cells:
        cx, cy, _ = cop.cell_to_world(origin, cell_length, cell)
        centre = float(np.array([cx, cy]) @ along)
        inside = [(p, v) for p, v in on_axis
                  if abs(float(np.array(p[:2]) @ along) - centre) <= half]
        cl = CellLines(cell)
        out.cells.append(cl)
        for tag in SIDES:
            raw = [(p, v.get(tag)) for p, v in inside if v.get(tag) is not None]
            keep = [(p, cm) for p, cm in raw
                    if _usable_sample(view, origin, cell_length, p, tag, cm, cell, bias)]
            cl.samples[tag] = len(keep)
            if len(keep) < IN_MOTION_MIN_SAMPLES:
                cl.why[tag] = f"{len(keep)} amostra(s)"
                continue
            if len(keep) < IN_MOTION_MIN_KEEP_FRACTION * len(raw):
                cl.why[tag] = f"so {len(keep)}/{len(raw)} amostras na parede vizinha"
                continue
            a = [float(np.array(p[:2]) @ along) for p, _cm in keep]
            span = max(a) - min(a)
            if span < IN_MOTION_MIN_SPAN_M:
                cl.why[tag] = f"so {span * 100:.0f} cm de parede"
                continue
            stops = [Stop(p, {tag: cm}) for p, cm in keep]
            line = _side_line(view, origin, cell_length, stops, tag, along, left_n, cell)
            if not line.usable:
                cl.why[tag] = line.reason
                continue
            line.samples_n = len(keep)
            line.sigma = _line_sigma(line, len(keep), span)
            cl.lines.append(line)
            heads.append(line.heading)
            weights.append(1.0 / line.sigma ** 2)
    if heads:
        w = np.array(weights)
        out.heading = float(np.dot(w, heads) / w.sum())
        sig = math.sqrt(1.0 / w.sum()) * IN_MOTION_SIGMA_SCALE
        out.heading_sigma = max(sig, math.radians(FUSION_SIGMA_LINE_TH_MIN_DEG))
    out.lines_n = len(heads)
    screen(out)
    # Lateral: where the kart stops -- the last traversed cell.
    last = out.cells[-1] if out.cells else None
    if last is not None and last.lines:
        by = {l.tag: l for l in last.lines}
        if len(by) == 2:
            common = (by["right"].lateral - by["left"].lateral) / 2.0
            if abs(common) <= SIDE_SONAR_PAIR_MAX_COMMON_M:
                out.lateral = (by["left"].lateral + by["right"].lateral) / 2.0
                out.lateral_sigma = FUSION_SIGMA_LINE_LAT_M * IN_MOTION_SIGMA_SCALE
            else:
                last.why["par"] = f"comum {common * 100:+.1f} cm"
        else:
            only = next(iter(by.values()))
            # Lateral innovation gate: a single-side lateral > 3 sigma is
            # as suspect as a single-line heading past IN_MOTION_SINGLE_LINE_MAX_DEG
            # (2026-11-30: lateral ratios up to 5.4 passed through).
            sigma_m = IN_MOTION_SIGMA_LAT_SINGLE_M
            if sigma_m > 0 and abs(only.lateral) > 3.0 * sigma_m:
                last.why[only.tag] = f"lateral {only.lateral * 100:+.1f} cm ultrapassa 3 sigma"
            else:
                out.lateral = only.lateral
                out.lateral_sigma = sigma_m
    return out


def screen(fit: MotionFit, max_deg: Optional[float] = None) -> MotionFit:
    """IN_MOTION_SINGLE_LINE_MAX_DEG: a heading resting on ONE line (one side
    of one cell box) that claims more than the limit is dropped and marked
    `suspect` -- by a corner or an opening that line is the likeliest wrong
    one, and what a turn can really do (~2 deg) is well inside the limit."""
    lim = IN_MOTION_SINGLE_LINE_MAX_DEG if max_deg is None else max_deg
    if (lim and fit.heading is not None and fit.lines_n <= 1
            and abs(math.degrees(fit.heading)) > lim):
        fit.suspect = fit.heading
        fit.heading = None
        fit.heading_sigma = None
    return fit
