"""
Heading -- and lateral -- from lines fitted to sonar hit points
(MULTI_SENSOR_LINE_FIT_HEADING_CORRECTION_FEATURE).

Why
---
The sonar fix (side_sonar.py) reads all three sonars at one spot. That
closes lateral and longitudinal, but not a small heading error: a beam tilted
by d only reads 1/cos(d) more, far under the sonar's noise. Two side sonars
on the same side, far apart, would see it as a difference; the same thing is
had by moving ONE sonar along the wall and reading it at several spots.

The session
-----------
At a cell the kart goes straight through, the next leg starts with

    drive -f*L -> settle, read     (stop 1, behind the centre)
    drive +f*L -> settle, read     (stop 2, the centre)
    drive +f*L -> settle, read     (stop 3, ahead; the leg's goto goes on)

f = LINE_FIT_MOVE_FRACTION (0.45: 27 cm between stops 1 and 3 at 0.30 m
cells), each read the median of SIDE_SONAR_SAMPLES telemetry frames. The
pose of each stop is the BELIEVED one; nothing is corrected until the end.

The points
----------
For a sonar at distance `o` from the centre along its beam (left +90 deg,
right -90 deg: SIDE_SONAR_OFFSET_M; front 0 deg: SENSOR_FORWARD_OFFSET_M),
at a stop with believed centre C and heading th, beam n = u(th + beam):

    measured   M = C + (o + r_measured) n      (side raw - the sensor bias)
    predicted  P = C + (o + r_raytraced) n     (on the map's wall face)

Three stops give three M and three P per sonar: a measured line and a
predicted line (total least squares). If the kart's real heading is the
believed one + d, it drove along th + d while the belief drove along th: the
real distance to a side wall changes by s*sin(d) over a run s, so the
measured line leans by -d from the predicted one -- for the left and the
right wall alike:

    d   = -angle(predicted direction -> measured direction)
    lat = <P_line - M_line, left normal> at stop 3     (+ = kart further left)

The lateral is taken where the kart IS at the end (stop 3), so it includes the
drift the heading error made during the session. Two side lines: d is their
mean (they must agree within LINE_FIT_SIDES_AGREE_DEG), lat their mean (a
bias both sides share cancels, as in side_sonar.combine); one line: that
one (MIN_SIDE_LINES 1).

Only walls ONE CELL away
------------------------
Every sonar is used only when its map wall is the obstacle cell right next
to the session cell (LINE_FIT_ADJACENT_WALLS_ONLY): at (1,1), the cells
(0,1), (2,1), (1,0), (1,2) -- the map's edge counts as one when it is
adjacent. A cell without such a wall does not run the session; it stays due
for the next cell that has one.

The front cannot give a heading here: stops along its own beam all hit the
same spot of the wall ahead, whatever the heading (its points coincide). It
gives the longitudinal error at stop 3, and the change of its reading from
stop 1 to 3 against the believed run is the odometry's scale (logged).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

import Coppelia.helpers as cop
from runner.constants import (LINE_FIT_ADJACENT_WALLS_ONLY, LINE_FIT_MAX_HEADING_DEG, LINE_FIT_MAX_RMS_M,
                              LINE_FIT_MIN_SIDE_LINES, LINE_FIT_MOVE_FRACTION,
                              PREPLANNED_LINE_FIT_EDGE_MARGIN_M,
                              PREPLANNED_LINE_FIT_MAX_STOPS,
                              PREPLANNED_LINE_FIT_MIN_STOPS,
                              LINE_FIT_SIDES_AGREE_DEG, RANGE_FIX_MAX_TRUSTED_M,
                              RECENTER_SPEED, SENSOR_FORWARD_OFFSET_M,
                              SENSOR_MIN_RANGE_CM, SIDE_SONAR_MAX_ERROR_M,
                              SIDE_SONAR_MAX_TRUSTED_CM, SIDE_SONAR_MIN_CM,
                              SIDE_SONAR_NO_ECHO_CM, SIDE_SONAR_OFFSET_M,
                              SIDE_SONAR_PAIR_MAX_COMMON_M,
                              SIDE_SONAR_PAIR_MAX_ERROR_M, SIDE_SONAR_SETTLE_S,
                              SONAR_BORDER_IS_WALL, SONAR_FRONT_MAX_ERROR_M,
                              SWEEP_START_GRACE_S)
from runner.decision_log import vlog
from runner.move_start   import issue_stamp, still_starting
from runner.range_fix    import predict_range
from runner.side_sonar   import (FRONT, SIDES, SonarSampler, _discovered_before,
                               _step, sonar_bias_m)
from runner.turn_clearance import straight_path_clear

HALF_PI = math.pi / 2.0
FACE_TOL_M = 0.003              # predicted points of one face: this collinear


def _wrap(t: float) -> float:
    return (t + math.pi) % (2 * math.pi) - math.pi


def _snap(th: float) -> float:
    return _wrap(round(th / HALF_PI) * HALF_PI)


def _u(th: float) -> np.ndarray:
    return np.array([math.cos(th), math.sin(th)])


def beam_of(tag: str, th: float) -> float:
    return th if tag == FRONT else th + SIDES[tag] * HALF_PI


def offset_of(tag: str) -> float:
    return SENSOR_FORWARD_OFFSET_M if tag == FRONT else SIDE_SONAR_OFFSET_M


def reach_of(tag: str) -> float:
    if tag == FRONT:
        return RANGE_FIX_MAX_TRUSTED_M + SONAR_FRONT_MAX_ERROR_M
    return SIDE_SONAR_MAX_TRUSTED_CM / 100.0 + SIDE_SONAR_PAIR_MAX_ERROR_M


def raytrace(view, origin, cell_length, pose, tag) -> Tuple[Optional[float], Optional[tuple]]:
    """Geometric range (sensor face -> map wall) along `tag`'s beam."""
    x, y, th = pose
    return predict_range(view, origin, cell_length, x, y, beam_of(tag, th),
                         reach_of(tag), sensor_offset_m=offset_of(tag),
                         border_is_wall=SONAR_BORDER_IS_WALL)


def hit_point(pose, tag, r: float) -> np.ndarray:
    x, y, th = pose
    return np.array([x, y]) + (offset_of(tag) + r) * _u(beam_of(tag, th))


def cell_of(origin, cell_length, x, y) -> tuple:
    rf, cf = cop.world_to_cell(origin, cell_length, x, y)
    return (round(rf), round(cf))


def neighbour_along(origin, cell_length, cell, tag, th) -> tuple:
    """The cell next to `cell` in the direction `tag`'s beam points.

    Pure integer: _step() goes through float world coords and round(), which
    on cell boundaries can land on a different cell than raytrace returns
    (2026-11-30 bug: cell (4,3) left beam hit (4,1) but _step gave (4,2))."""
    beam = _snap(beam_of(tag, th))
    dr = -round(math.sin(beam))   # sin(90)=1 -> north (-row), sin(-90)=-1 -> south (+row)
    dc = round(math.cos(beam))    # cos(0)=1 -> east (+col), cos(180)=-1 -> west (-col)
    return (cell[0] + dr, cell[1] + dc)


def not_adjacent(origin, cell_length, cell, tag, th, hit) -> Optional[str]:
    """None when `hit` (the map's wall cell for `tag`) is the neighbour of
    `cell` the beam points to, or the rule is off; else why not."""
    if not LINE_FIT_ADJACENT_WALLS_ONLY:
        return None
    want = neighbour_along(origin, cell_length, cell, tag, th)
    if tuple(hit) != tuple(want):
        return f"parede em {tuple(hit)}, nao na vizinha {tuple(want)}"
    return None


def stop_poses(x, y, th, cell_length, f=LINE_FIT_MOVE_FRACTION):
    """The three believed stop poses, from the start pose."""
    c, s = math.cos(th), math.sin(th)
    return [(x + c * d, y + s * d, th) for d in (-f * cell_length, 0.0, f * cell_length)]


# -- before: can it run here? ---------------------------------------------------
def side_line_possible(view, origin, cell_length, poses, tag,
                       cell: Optional[tuple] = None) -> Optional[str]:
    """None when the map has, for `tag`, ONE wall face in trusted range at
    every stop, on the neighbour of `cell` (the session cell, default the
    middle stop's); else why not."""
    if cell is None:
        cell = cell_of(origin, cell_length, poses[1][0], poses[1][1])
    faces = []
    axis_n = _u(_snap(beam_of(tag, poses[0][2])))
    for pose in poses:
        r, hit = raytrace(view, origin, cell_length, pose, tag)
        if r is None:
            return "sem parede no mapa em todas as paradas"
        if r * 100.0 > SIDE_SONAR_MAX_TRUSTED_CM or r * 100.0 < SIDE_SONAR_MIN_CM:
            return f"parede a {r * 100:.0f} cm (fora da faixa)"
        far = not_adjacent(origin, cell_length, cell, tag, pose[2], hit)
        if far is not None:
            return far
        if _discovered_before(view, origin, cell_length, pose[0], pose[1],
                              _snap(beam_of(tag, pose[2])), hit) is not None:
            return "obstaculo descoberto no caminho do feixe"
        faces.append(float(hit_point(pose, tag, r) @ axis_n))
    if max(faces) - min(faces) > FACE_TOL_M:
        return "paredes diferentes ao longo das paradas"
    return None


def _continuity_block(view, origin, cell_length, ok, th, to) -> Optional[str]:
    """Why the session cannot run -- or None.

    With only ONE side line, that side's wall must also exist beside the
    leg's next cell `to` (the cell the last stop's beam measures): a lone
    one-cell wall ends mid-session and its edge leans the measured line
    (2026-12-01, (7,1) -> (7,2): the fit 'corrected' a heading that was
    right off the wall's edge). With BOTH sides the two edges cancel, as
    in side_sonar.combine."""
    if len(ok) != 1:
        return None
    tag = ok[0]
    wall = neighbour_along(origin, cell_length, to, tag, th)
    if not view.in_bounds(wall) or not view.is_wall(wall):
        return (f"a unica lateral {tag} nao continua na proxima celula {tuple(to)} "
                f"({tuple(wall)} nao e parede)")
    return None


def readiness(view, origin, cell_length, x, y, th,
              f=LINE_FIT_MOVE_FRACTION, to=None,
              frm=None) -> Tuple[List[str], Dict[str, str], Optional[str]]:
    """(side tags with a possible line, {tag: why not}, why the session cannot
    run at all or None). Map and believed pose only.

    `frm` is the PLANNED cell the kart is at (integer, from the plan); when
    given it overrides cell_of(belief) -- a noisy belief can round to the
    WRONG cell and pass the wall checks against a cell the kart is not in
    (2026-12-01: all 15 sessions ran in cells with no wall in tcc.maze)."""
    blocked = straight_path_clear(view, origin, cell_length, x, y, th,
                                  -f * cell_length, f * cell_length)
    if blocked is not None:
        return [], {}, f"a caixa do kart encostaria em {blocked} indo de -{f:.2f}L a +{f:.2f}L"
    poses = stop_poses(x, y, th, cell_length, f)
    cell = tuple(frm) if frm is not None else cell_of(origin, cell_length, x, y)
    ok, why = [], {}
    for tag in SIDES:
        reason = side_line_possible(view, origin, cell_length, poses, tag, cell)
        if reason is None:
            ok.append(tag)
        else:
            why[tag] = reason
    if len(ok) < LINE_FIT_MIN_SIDE_LINES:
        return ok, why, (f"{len(ok)} lateral(is) com parede ao longo das paradas "
                         f"(minimo {LINE_FIT_MIN_SIDE_LINES})")
    if to is not None:
        cont = _continuity_block(view, origin, cell_length, ok, th, to)
        if cont is not None:
            return ok, why, cont
    return ok, why, None


# -- preplanned: the session one cell ahead ---------------------------------------
def preplanned_stops(view, origin, cell_length, x, y, th, cell,
                     f=LINE_FIT_MOVE_FRACTION,
                     margin=PREPLANNED_LINE_FIT_EDGE_MARGIN_M,
                     min_stops=PREPLANNED_LINE_FIT_MIN_STOPS,
                     max_stops=PREPLANNED_LINE_FIT_MAX_STOPS
                     ) -> Tuple[List[float], List[str], Dict[str, str], Optional[str]]:
    """PREPLANNED_LINE_FIT_HEADING_FIX, from the kart's believed pose in the
    cell BEFORE `cell` (the session cell, next on the leg): (the drive of each
    stop, m: ~L/2 + margin into `cell`, then f*L each; the side tags with a
    line; {tag: why not}; why it cannot run or None).

    A stop counts for a side while that sonar, `margin` either way along the
    heading, hits the wall on `cell`'s neighbour with the same face -- the
    stops end at the measurable end of that box. N is the largest count
    LINE_FIT_MIN_SIDE_LINES sides reach; a side with fewer is not used."""
    axis = _snap(th)
    cos_off = math.cos(_wrap(th - axis))
    if cos_off < 0.5:
        return [], [], {}, "o kart nao aponta para a celula"
    ua = _u(axis)
    bx, by, _ = cop.cell_to_world(origin, cell_length, cell)
    s_kart = float((np.array([x, y]) - np.array([bx, by])) @ ua)
    d0 = (-0.5 * cell_length + margin - s_kart) / cos_off
    if d0 <= 0.0:
        return [], [], {}, f"o kart ja esta dentro de {tuple(cell)}"
    step = f * cell_length
    c, s = math.cos(th), math.sin(th)
    eps = 1e-3                      # off the box edge itself (raytrace ties)

    def pose(d):
        return (x + c * d, y + s * d, th)

    dists = [d0 + k * step for k in range(max_stops)]
    count, why = {}, {}
    for tag in SIDES:
        n = 0
        for d in dists:
            poses = [pose(d - margin + eps), pose(d), pose(d + margin - eps)]
            reason = side_line_possible(view, origin, cell_length, poses, tag, cell)
            if reason is not None:
                if n == 0:
                    why[tag] = reason
                break
            n += 1
        count[tag] = n
    ranked = sorted(count.values(), reverse=True)
    need = max(1, LINE_FIT_MIN_SIDE_LINES)
    n_stops = ranked[need - 1] if len(ranked) >= need else 0
    if n_stops < min_stops:
        return [], [t for t in SIDES if count[t] >= min_stops], why, (
            f"so {n_stops} parada(s) na caixa de {tuple(cell)} (minimo {min_stops})")
    sides = [t for t in SIDES if count[t] >= n_stops]
    for t in SIDES:
        if t not in sides and t not in why:
            why[t] = f"so {count[t]} parada(s) na caixa"
    last = dists[n_stops - 1]
    blocked = straight_path_clear(view, origin, cell_length, x, y, th, 0.0, last + margin)
    if blocked is not None:
        return [], sides, why, f"a caixa do kart encostaria em {blocked} ate a ultima parada"
    return [d0] + [step] * (n_stops - 1), sides, why, None


# -- after: the fit ----------------------------------------------------------------
def fit_line(points: np.ndarray, along: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """(centroid, unit direction oriented along `along`, rms of the
    perpendicular residuals) -- total least squares."""
    c = points.mean(axis=0)
    d = points - c
    w, v = np.linalg.eigh(d.T @ d)
    direction = v[:, int(np.argmax(w))]
    if direction @ along < 0:
        direction = -direction
    normal = np.array([-direction[1], direction[0]])
    rms = float(np.sqrt(np.mean((d @ normal) ** 2)))
    return c, direction, rms


def _at(c: np.ndarray, v: np.ndarray, along: np.ndarray, a: float) -> np.ndarray:
    """The point of line (c, v) whose coordinate along `along` is `a`."""
    return c + v * ((a - c @ along) / (v @ along))


@dataclass
class Stop:
    pose   : Tuple[float, float, float]
    medians: Dict[str, Optional[float]] # raw cm


@dataclass
class SideLine:
    tag: str
    heading: Optional[float] = None  # rad, true - believed
    lateral: Optional[float] = None  # m along the left normal
    rms    : Optional[float] = None
    mean_cm: Optional[float] = None
    reason : Optional[str]   = None  # why not usable; None = usable

    @property
    def usable(self) -> bool:
        return self.reason is None

    def describe(self) -> str:
        name = "E" if self.tag == "left" else "D"
        if not self.usable:
            return f"{name}: {self.reason}"
        return (f"{name} heading {math.degrees(self.heading):+.2f} deg, lat "
                f"{self.lateral * 100:+.1f} cm (rms {self.rms * 1000:.1f} mm)")


@dataclass
class LineFitResult:
    heading: Optional[float] = None                # rad to ADD to the belief
    lateral: Optional[float] = None                # m along the left normal
    longitudinal: Optional[float] = None           # m along the heading
    sides: List[SideLine] = field(default_factory=list)
    front: str = ""
    scale: Optional[float] = None                  # front run / believed run
    notes: List[str] = field(default_factory=list)

    def summary(self) -> str:
        h = "nada" if self.heading is None else f"{math.degrees(self.heading):+.2f} deg"
        la = "nada" if self.lateral is None else f"{self.lateral * 100:+.1f} cm"
        lo = "nada" if self.longitudinal is None else f"{self.longitudinal * 100:+.1f} cm"
        out = f"heading {h}, lateral {la}, longitudinal {lo}"
        parts = [s.describe() for s in self.sides] + ([f"F: {self.front}"] if self.front else [])
        if self.scale is not None:
            parts.append(f"escala odometria {self.scale:.3f}")
        out += " (" + "; ".join(parts) + ")"
        if self.notes:
            out += " [" + "; ".join(self.notes) + "]"
        return out


def _side_line(view, origin, cell_length, stops: List[Stop], tag: str,
               along: np.ndarray, left_n: np.ndarray, cell: tuple) -> SideLine:
    bias = sonar_bias_m(cell_length)
    meas, pred, raws = [], [], []
    for st in stops:
        cm = st.medians.get(tag)
        if cm is None:
            return SideLine(tag, reason="sem leitura numa parada")
        if cm >= SIDE_SONAR_NO_ECHO_CM - 0.5:
            return SideLine(tag, reason="sem eco numa parada")
        if cm < SIDE_SONAR_MIN_CM or cm > SIDE_SONAR_MAX_TRUSTED_CM:
            return SideLine(tag, reason=f"{cm:.1f} cm fora da faixa numa parada")
        r_pred, hit = raytrace(view, origin, cell_length, st.pose, tag)
        if r_pred is None:
            return SideLine(tag, reason="mapa sem parede numa parada")
        far = not_adjacent(origin, cell_length, cell, tag, st.pose[2], hit)
        if far is not None:
            return SideLine(tag, reason=far)
        r_meas = cm / 100.0 - bias
        if abs(r_meas - r_pred) > SIDE_SONAR_PAIR_MAX_ERROR_M:
            return SideLine(tag, reason=f"erro {(r_meas - r_pred) * 100:+.1f} cm numa "
                                        f"parada (parede errada?)")
        meas.append(hit_point(st.pose, tag, r_meas))
        pred.append(hit_point(st.pose, tag, r_pred))
        raws.append(cm)
    cm_, vm, rms = fit_line(np.array(meas), along)
    cp, vp, _ = fit_line(np.array(pred), along)
    if rms > LINE_FIT_MAX_RMS_M:
        return SideLine(tag, rms=rms, reason=f"pontos fora da reta (rms "
                                             f"{rms * 1000:.1f} mm)")
    alpha = math.atan2(vp[0] * vm[1] - vp[1] * vm[0], vp @ vm)
    heading = -alpha
    if abs(math.degrees(heading)) > LINE_FIT_MAX_HEADING_DEG:
        return SideLine(tag, heading=heading, rms=rms,
                        reason=f"heading {math.degrees(heading):+.1f} deg grande demais")
    a3 = float(np.array(stops[-1].pose[:2]) @ along)
    lateral = float((_at(cp, vp, along, a3) - _at(cm_, vm, along, a3)) @ left_n)
    return SideLine(tag, heading=heading, lateral=lateral, rms=rms,
                    mean_cm=float(np.mean(raws)))


def estimate(view, origin, cell_length, stops: List[Stop],
             cell: Optional[tuple] = None) -> LineFitResult:
    """Heading, lateral and longitudinal corrections from the three stops,
    with walls only on the neighbours of `cell` (the session cell, default the
    middle stop's)."""
    res = LineFitResult()
    if cell is None:
        cell = cell_of(origin, cell_length, stops[1].pose[0], stops[1].pose[1])
    th0 = stops[0].pose[2]
    along = _u(th0)
    left_n = _u(th0 + HALF_PI)
    res.sides = [_side_line(view, origin, cell_length, stops, tag, along, left_n, cell)
                 for tag in SIDES]
    good = [s for s in res.sides if s.usable]

    # heading
    if len(good) == 2:
        dl, dr = good[0].heading, good[1].heading
        if abs(math.degrees(dl - dr)) <= LINE_FIT_SIDES_AGREE_DEG:
            res.heading = (dl + dr) / 2.0
        else:
            res.notes.append(f"laterais discordam no heading ({math.degrees(dl):+.1f} "
                             f"x {math.degrees(dr):+.1f} deg)")
    elif len(good) == 1 and LINE_FIT_MIN_SIDE_LINES <= 1:
        res.heading = good[0].heading
    elif good:
        res.notes.append(f"so {len(good)} reta(s) lateral(is) (minimo "
                         f"{LINE_FIT_MIN_SIDE_LINES})")

    # lateral: the pair's mean (common bias cancels), else the far side alone
    if len(good) == 2:
        by = {s.tag: s for s in good}
        common = (by["right"].lateral - by["left"].lateral) / 2.0
        if abs(common) <= SIDE_SONAR_PAIR_MAX_COMMON_M:
            res.lateral = (by["left"].lateral + by["right"].lateral) / 2.0
        else:
            res.notes.append(f"par lateral inconsistente (comum {common * 100:+.1f} cm)")
            good = [max(good, key=lambda s: s.mean_cm)]
    if res.lateral is None and len(good) == 1:
        if abs(good[0].lateral) <= SIDE_SONAR_MAX_ERROR_M:
            res.lateral = good[0].lateral
        else:
            res.notes.append(f"lateral {good[0].lateral * 100:+.1f} cm de um lado so: "
                             f"grande demais")

    # front: longitudinal at stop 3, odometry scale over the run
    def front_range(st):
        cm = st.medians.get(FRONT)
        if cm is None or cm < SENSOR_MIN_RANGE_CM or cm / 100.0 > RANGE_FIX_MAX_TRUSTED_M:
            return None, None
        r_pred, hit = raytrace(view, origin, cell_length, st.pose, FRONT)
        if r_pred is None:
            return None, None
        if not_adjacent(origin, cell_length, cell, FRONT, st.pose[2], hit) is not None:
            return None, None
        return cm / 100.0, r_pred

    _r, front_hit = raytrace(view, origin, cell_length, stops[-1].pose, FRONT)
    front_far = (None if front_hit is None else
                 not_adjacent(origin, cell_length, cell, FRONT, stops[-1].pose[2], front_hit))
    m3, p3 = front_range(stops[-1])
    if front_far is not None:
        res.front = f"so vale parede a uma celula ({front_far})"
    elif m3 is None:
        res.front = "sem leitura/parede confiavel na ultima parada"
    elif abs(m3 - p3) > SONAR_FRONT_MAX_ERROR_M:
        res.front = f"erro {(m3 - p3) * 100:+.1f} cm grande demais"
    else:
        res.longitudinal = -(m3 - p3)
        res.front = f"{m3 * 100:.1f} cm (previsto {p3 * 100:.1f})"
        m1, _p1 = front_range(stops[0])
        run = float((np.array(stops[-1].pose[:2]) - np.array(stops[0].pose[:2])) @ along)
        if m1 is not None and abs(run) > 0.05:
            res.scale = (m1 - m3) / run
    return res


# -- the session ---------------------------------------------------------------------
class LineFitHeadingFix:
    """Three stops along the heading, then the fit. Polled once per frame
    like the other sessions; `poll` -> "pending" | "done". Afterwards
    `result` (LineFitResult) or `refused` (why nothing was measured)."""

    def __init__(self, view, origin, cell_length, link, wx, wy, wth,
                 clock=time.monotonic, moves: Optional[List[float]] = None,
                 cell: Optional[tuple] = None):
        """`moves` / `cell`: the drive of each stop and the session cell;
        default the usual -f*L, +f*L, +f*L around the kart's own cell
        (PREPLANNED_LINE_FIT_HEADING_FIX passes preplanned_stops' and the
        next cell)."""
        self._clock = clock
        self.view, self.origin, self.cell_length, self.link = view, origin, cell_length, link
        f = LINE_FIT_MOVE_FRACTION * cell_length
        self.moves = list(moves) if moves is not None else [-f, f, f]
        self.preplanned = moves is not None
        self.cell = (tuple(cell) if cell is not None
                     else cell_of(origin, cell_length, wx, wy))   # the session cell
        self.stops: List[Stop] = []
        self.result: Optional[LineFitResult] = None
        self.refused: Optional[str] = None
        self.moved_m = 0.0                         # commanded so far
        self.status = "comecando"
        self._i = 0
        self._phase = "move"
        self._seen_active = False
        self._active_by = 0.0
        self._start_cts = None
        self._settle_until = 0.0
        self._sampler: Optional[SonarSampler] = None

    def poll(self, drive_tel: dict, wx: float, wy: float, wth: float) -> str:
        drive_tel = drive_tel or {}
        if self._phase == "done":
            return "done"
        if self._phase == "move":
            d = self.moves[self._i]
            self.link.drive_distance(d, RECENTER_SPEED)
            self.moved_m += d
            self._seen_active = False
            self._active_by = self._clock() + SWEEP_START_GRACE_S
            self._start_cts = issue_stamp(self.link)
            self._phase = "moving"
            self.status = (f"parada {self._i + 1}/{len(self.moves)}: "
                           f"{'recuando' if d < 0 else 'avancando'} {abs(d) * 100:.1f} cm")
            vlog("linha", self.status)
            return "pending"
        if self._phase == "moving":
            if drive_tel.get("goal_active"):
                self._seen_active = True
                return "pending"
            if not self._seen_active and still_starting(drive_tel, self._clock(),
                                                        self._active_by, self._start_cts):
                return "pending"
            self._phase = "settle"
            self._settle_until = self._clock() + SIDE_SONAR_SETTLE_S
            return "pending"
        if self._phase == "settle":
            if drive_tel.get("goal_active"):
                self._settle_until = self._clock() + SIDE_SONAR_SETTLE_S
                return "pending"
            if self._clock() < self._settle_until:
                return "pending"
            self._sampler = SonarSampler(self.link, clock=self._clock)
            self._phase = "sample"
            self.status = f"parada {self._i + 1}/{len(self.moves)}: lendo os sonares"
            return "pending"
        if self._phase == "sample":
            out = self._sampler.poll(drive_tel)
            if out == "pending":
                return "pending"
            if out == "refused":
                self.refused = self._sampler.refused
                return self._finish()
            self.stops.append(Stop((float(wx), float(wy), float(wth)), self._sampler.medians))
            m = self._sampler.medians
            vlog("linha", f"parada {self._i + 1}: crenca ({wx:+.3f}, {wy:+.3f}) m, "
                          f"{math.degrees(wth):+.1f} deg; E {m.get('left')} D {m.get('right')} "
                          f"F {m.get('front')} cm")
            self._i += 1
            if self._i < len(self.moves):
                self._phase = "move"
                return "pending"
            self.result = estimate(self.view, self.origin, self.cell_length, self.stops,
                                   self.cell)
            return self._finish()
        return "done"

    def _finish(self) -> str:
        self._phase = "done"
        self.status = self.summary()
        return "done"

    def summary(self) -> str:
        if self.refused:
            return f"recusado: {self.refused}"
        return self.result.summary() if self.result is not None else self.status
