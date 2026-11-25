"""
Pose correction from ALL the sonars -- front (0 deg), left (+90), right (-90).

The kart carries three HC-SR04: the front one, SENSOR_FORWARD_OFFSET_M ahead
of the centre, and one on each side (telemetry `sonar.left` / `sonar.right`),
SIDE_SONAR_OFFSET_M from the centre. With the kart still on a grid axis, each
beam is raytraced through the map from the BELIEVED centre and compared with
what its sonar measured: the sides close the LATERAL axis -- the one that puts
the kart into a wall, and that used to need a +-90 deg turn
(closest_obstacle.py) or a whole sweep (sweep.py) -- and the front closes the
LONGITUDINAL one. The map's edge counts as a wall (SONAR_BORDER_IS_WALL).

One measurement
---------------
    settle -> sample (SIDE_SONAR_SAMPLES fresh telemetry frames) -> judge

Per side: the median raw reading, against the map's raycast from the believed
pose (sensor face at SIDE_SONAR_OFFSET_M along the beam) plus the constant
sensor bias (SIDE_SONAR_CENTERED_RAW_CM: a centred kart reads ~10 cm where the
geometry says 8.5). A side counts only if it read a real echo inside the
trusted band, the map has an ORIGINAL wall there with no discovered obstacle
in front of it, and the residual is not a wrong-wall hypothesis
(SIDE_SONAR_MAX_ERROR_M, just past where the kart body would be inside the
wall).

Both sides count -> the DIFFERENCE of the two is used. A kart displaced by d
toward the left wall reads d less on the left and d more on the right, while
anything both sides share (the sensor/mounting bias, a corridor narrower or
walls thicker than the map) moves both residuals the same way:

    r_left  = -d + common        r_right = +d + common
    d       = (r_right - r_left) / 2       common = (r_left + r_right) / 2

so the common part cancels instead of leaking into the pose. On the real kart
(2026-11-11 log) every pair summed ~2 cm short of the map, i.e. ~1 cm of
common error per side that the one-sided fix was folding into the belief. A
pair whose common part is over SIDE_SONAR_PAIR_MAX_COMMON_M disagrees about
the corridor itself (one side is seeing something else): it falls back to the
one-sided rule below.

Only one side counts -> that side's residual alone. When falling back with
both usable, the one that measured MORE is used: the HC-SR04 degrades close
to a surface, so the far reading is the good one. The residual moves the
belief along that beam, exactly as closest_obstacle.py does with the front
sonar facing the same wall:

    residual = measured - expected        (+ = further from the wall)
    shift    = -gain * residual * beam direction

Both cases are one lateral offset along the LEFT beam (+ = the kart is
further left than believed): -r_left, +r_right or d. The anchor shift the
runner applies once the session is over is gain * offset * left-beam
direction.

The front
---------
The median front reading against the raytrace from the believed pose, with
the range fix's trust band (SENSOR_MIN_RANGE_CM .. RANGE_FIX_MAX_TRUSTED_M)
and no bias; residuals past SONAR_FRONT_MAX_ERROR_M are a wrong wall. It moves
the belief along the heading:  shift = -gain * residual * heading.

Turns
-----
`turn_to` is the heading the next leg leaves with. The session turns there in
steps of at most SONAR_MAX_TURN_STEP_DEG and measures after EACH step: at a
+-90 deg corner the side sonars now look along the axis just driven, so they
close its longitudinal error, and the front the lateral one. The kart is left
facing `turn_to`. `measure_first` measures before the first turn too.

Before each step the body's sweep is checked against the walls from the
believed pose (turn_clearance.py, KART_TURN_CLEARANCE). If it would touch
one, the kart first drives forward or back the clearing distance (+10 %),
the sonars measure again -- correcting the belief the next check uses -- and
the step is checked again before it is made.

FAST_MODE
---------
With a SonarService (runner/sonar_service.py) and FAST_MODE on: the settle
waits for the service's still window (FAST_SETTLE_S of still odometry, not
the fixed SIDE_SONAR_SETTLE_S) and a measurement is the median of the latest
FAST_SAMPLES still frames the service already buffered. No measurement
between turn steps nor after a clearing move (FAST_MEASURE_AFTER_TURN_ONLY):
only once the kart faces `turn_to`. The clearance check before each step
sweeps an ENVELOPE of poses around the belief (runner/clearance_nb.py), and
the clearing move clears all of them.

`lateral_ok` / `longitudinal_ok` say whether the LAST measurement (facing the
heading the kart leaves with) had usable sides / front: the lateral axis of
the next leg is what decides whether the turning fallback is still needed.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from statistics import median
from typing import List, Optional, Tuple

import Coppelia.helpers as cop

from runner.constants import (SIDE_SONAR_ALIGN_TOLERANCE_DEG,
                              SIDE_SONAR_CENTERED_RAW_CM, SIDE_SONAR_GAIN,
                              SIDE_SONAR_MAX_ERROR_M, SIDE_SONAR_MAX_TRUSTED_CM,
                              SIDE_SONAR_MIN_CM, SIDE_SONAR_MIN_CORRECTION_M,
                              SIDE_SONAR_NO_ECHO_CM, SIDE_SONAR_OFFSET_M,
                              SIDE_SONAR_PAIR_MAX_COMMON_M,
                              SIDE_SONAR_PAIR_MAX_ERROR_M,
                              SIDE_SONAR_SAMPLE_TIMEOUT_S, SIDE_SONAR_SAMPLES,
                              SIDE_SONAR_SETTLE_S, SWEEP_START_GRACE_S,
                              RANGE_FIX_MAX_TRUSTED_M, SENSOR_FORWARD_OFFSET_M,
                              SONAR_BORDER_IS_WALL, SONAR_FRONT_MAX_ERROR_M,
                              SONAR_MAX_TURN_STEP_DEG)
from runner.constants import (KART_TURN_CLEARANCE, KART_TURN_MAX_CLEAR_MOVES,
                              RECENTER_SPEED)
from runner.constants import (FAST_MEASURE_AFTER_TURN_ONLY, FAST_SAMPLE_TIMEOUT_S,
                              FAST_SAMPLES, FAST_SETTLE_S, FAST_STILL_TIMEOUT_S,
                              FAST_TURN_SHORT_DEG, SIDE_SONAR_SINGLE_ADJACENT_ONLY)
from runner.clearance_nb import envelope_clearing_move, envelope_turn_hits
from runner.fast_mode import is_fast
from runner.range_fix import is_trusted_reading, predict_range
from runner.turn_clearance import clearing_move, turn_hits
from runner.move_start import issue_stamp, still_starting
from runner.decision_log import vlog
from runner import pose_measure as pm
from runner.pose_measure import Row
from runner.sonar_cone import corner_explains, wide_limit
from runner.constants import (FUSION_SIGMA_FRONT_M, FUSION_SIGMA_FRONT_PER_M,
                              FUSION_SIGMA_SIDE_PAIR_M, FUSION_SIGMA_SIDE_SINGLE_M)

HALF_PI = math.pi / 2.0
# +1 = left (+90 deg, ccw), -1 = right (-90 deg).
SIDES = {"left": +1, "right": -1}
FRONT = "front"

# Session purposes.
ARRIVAL = "chegada"
PRE_LEG = "antes da perna"
AFTER_CAMERA = "apos camera"


def _wrap(t: float) -> float:
    """Radians into (-pi, pi]."""
    return (t + math.pi) % (2 * math.pi) - math.pi


def _snap(wth: float) -> float:
    return _wrap(round(wth / HALF_PI) * HALF_PI)


def sonar_bias_m(cell_length: float) -> float:
    """Raw reading minus geometric range, from the centred-kart reading."""
    return SIDE_SONAR_CENTERED_RAW_CM / 100.0 - (cell_length / 2.0 - SIDE_SONAR_OFFSET_M)


@dataclass(frozen=True)
class SideReading:
    """One side of one measurement."""
    tag: str                          # "left" | "right"
    sign: int                         # +1 left, -1 right
    measured_cm: Optional[float] = None
    expected_cm: Optional[float] = None
    cell: Optional[Tuple[int, int]] = None
    reason: Optional[str] = None      # why not usable; None = usable
    # Residual past SIDE_SONAR_MAX_ERROR_M: only usable as half of a
    # consistent pair (combine), never alone (pick).
    big: bool = False
    # The wall is not on the cell next to the kart's: with
    # SIDE_SONAR_SINGLE_ADJACENT_ONLY, only half of a consistent pair too.
    far: bool = False
    # Past the fixed limit but inside the belief's own uncertainty
    # (SONAR_CONE_MODEL with POSE_FUSION, runner/sonar_cone.py).
    wide: bool = False

    @property
    def usable(self) -> bool:
        return self.reason is None

    @property
    def residual_m(self) -> float:
        return (self.measured_cm - self.expected_cm) / 100.0

    def describe(self) -> str:
        name = "F" if self.tag == FRONT else ("E" if self.sign > 0 else "D")
        if not self.usable:
            raw = (f" {self.measured_cm:.1f} cm" if self.measured_cm is not None else "")
            return f"{name}{raw}: {self.reason}"
        only_pair = self.big or (self.far and SIDE_SONAR_SINGLE_ADJACENT_ONLY)
        why = ("" if not only_pair else
               ", parede distante: so em par" if self.far and not self.big else
               ", so em par")
        if self.wide:
            why += ", pela incerteza"
        return (f"{name} {self.measured_cm:.1f} cm (previsto {self.expected_cm:.1f}, "
                f"erro {self.residual_m * 100:+.1f}{why})")


def judge_side(view, origin, cell_length, wx, wy, wth, tag: str,
               values: List[float], cone: bool = False,
               belief_sigma=None) -> SideReading:
    """The median of `values` (raw cm, already healthy/non-None) against the
    map, from the believed pose (wx, wy, wth). `cone`: a big residual that a
    box corner inside the cone explains is reported as that, not as a wrong
    wall; `belief_sigma(beam) -> m` widens the limits to the belief's own
    uncertainty (runner/sonar_cone.py)."""
    sign = SIDES[tag]
    if not values:
        return SideReading(tag, sign, reason="sem leitura")
    measured = float(median(values))
    if measured >= SIDE_SONAR_NO_ECHO_CM - 0.5:
        return SideReading(tag, sign, measured, reason="sem eco (livre)")
    if measured < SIDE_SONAR_MIN_CM:
        return SideReading(tag, sign, measured, reason="perto demais")
    if measured > SIDE_SONAR_MAX_TRUSTED_CM:
        return SideReading(tag, sign, measured, reason="alem do confiavel")
    off = abs(math.degrees(_wrap(wth - _snap(wth))))
    if off > SIDE_SONAR_ALIGN_TOLERANCE_DEG:
        return SideReading(tag, sign, measured,
                           reason=f"fora do eixo ({off:.0f} deg)")
    beam = wth + sign * HALF_PI
    reach = SIDE_SONAR_MAX_TRUSTED_CM / 100.0 + SIDE_SONAR_PAIR_MAX_ERROR_M
    expected, hit = predict_range(view, origin, cell_length, wx, wy, beam, reach,
                                  sensor_offset_m=SIDE_SONAR_OFFSET_M,
                                  border_is_wall=SONAR_BORDER_IS_WALL)
    if expected is None:
        return SideReading(tag, sign, measured, reason="mapa sem parede ao alcance")
    blocker = _discovered_before(view, origin, cell_length, wx, wy, _snap(beam), hit)
    if blocker is not None:
        return SideReading(tag, sign, measured, cell=hit,
                           reason=f"obstaculo descoberto em {blocker}")
    expected_cm = (expected + sonar_bias_m(cell_length)) * 100.0
    rf, cf = cop.world_to_cell(origin, cell_length, wx, wy)
    far = tuple(hit) != _step((round(rf), round(cf)), _snap(beam), origin, cell_length)
    reading = SideReading(tag, sign, measured, expected_cm, hit, far=far)
    res = abs(reading.residual_m)
    if res <= SIDE_SONAR_MAX_ERROR_M:
        return reading
    if cone:
        corner = corner_explains(view, origin, cell_length, wx, wy, beam, reach,
                                 SIDE_SONAR_OFFSET_M, expected,
                                 measured / 100.0 - sonar_bias_m(cell_length))
        if corner is not None:
            return SideReading(tag, sign, measured, expected_cm, hit, far=far, reason=corner)
    if res <= wide_limit(belief_sigma, beam, SIDE_SONAR_MAX_ERROR_M):
        return SideReading(tag, sign, measured, expected_cm, hit, far=far, wide=True)
    if res > wide_limit(belief_sigma, beam, SIDE_SONAR_PAIR_MAX_ERROR_M):
        return SideReading(tag, sign, measured, expected_cm, hit, far=far,
                           reason=f"erro {reading.residual_m * 100:+.1f} cm grande "
                                  f"demais (parede errada?)")
    return SideReading(tag, sign, measured, expected_cm, hit, big=True, far=far)


def judge_front(view, origin, cell_length, wx, wy, wth,
                values: List[float], cone: bool = False,
                belief_sigma=None) -> SideReading:
    """The median front reading against the map, from the believed pose
    (`cone`, `belief_sigma`: as judge_side)."""
    if not values:
        return SideReading(FRONT, 0, reason="sem leitura")
    measured = float(median(values))
    if not is_trusted_reading(measured):
        why = ("sem eco (livre)" if measured >= SIDE_SONAR_NO_ECHO_CM - 0.5
               else "fora da faixa confiavel")
        return SideReading(FRONT, 0, measured, reason=why)
    off = abs(math.degrees(_wrap(wth - _snap(wth))))
    if off > SIDE_SONAR_ALIGN_TOLERANCE_DEG:
        return SideReading(FRONT, 0, measured, reason=f"fora do eixo ({off:.0f} deg)")
    reach = RANGE_FIX_MAX_TRUSTED_M + SONAR_FRONT_MAX_ERROR_M
    expected, hit = predict_range(view, origin, cell_length, wx, wy, wth, reach,
                                  sensor_offset_m=SENSOR_FORWARD_OFFSET_M,
                                  border_is_wall=SONAR_BORDER_IS_WALL)
    if expected is None:
        return SideReading(FRONT, 0, measured, reason="mapa sem parede ao alcance")
    blocker = _discovered_before(view, origin, cell_length, wx, wy, _snap(wth), hit)
    if blocker is not None:
        return SideReading(FRONT, 0, measured, cell=hit,
                           reason=f"obstaculo descoberto em {blocker}")
    reading = SideReading(FRONT, 0, measured, expected * 100.0, hit)
    res = abs(reading.residual_m)
    if res <= SONAR_FRONT_MAX_ERROR_M:
        return reading
    if cone:
        corner = corner_explains(view, origin, cell_length, wx, wy, wth, reach,
                                 SENSOR_FORWARD_OFFSET_M, expected, measured / 100.0)
        if corner is not None:
            return SideReading(FRONT, 0, measured, expected * 100.0, hit, reason=corner)
    if res <= wide_limit(belief_sigma, wth, SONAR_FRONT_MAX_ERROR_M):
        return SideReading(FRONT, 0, measured, expected * 100.0, hit, wide=True)
    return SideReading(FRONT, 0, measured, expected * 100.0, hit,
                       reason=f"erro {reading.residual_m * 100:+.1f} cm grande "
                              f"demais (parede errada?)")


def _discovered_before(view, origin, cell_length, wx, wy, axis, hit):
    """A discovered (runtime) obstacle between the kart's cell and `hit`:
    the sonar would read IT, the map ray goes through it."""
    rf, cf = cop.world_to_cell(origin, cell_length, wx, wy)
    cell = (round(rf), round(cf))
    for _ in range(8):
        cell = _step(cell, axis, origin, cell_length)
        if cell == hit or not view.in_bounds(cell):
            return None
        if view.is_wall(cell) and not view.is_original_wall(cell):
            return cell
    return None


def _step(cell, axis, origin, cell_length):
    """The neighbour of `cell` along the world-axis `axis` (frame-agnostic:
    goes through world coordinates, so it never guesses the grid's row sign)."""
    x, y, _ = cop.cell_to_world(origin, cell_length, cell)
    rf, cf = cop.world_to_cell(origin, cell_length,
                               x + math.cos(axis) * cell_length,
                               y + math.sin(axis) * cell_length)
    return (round(rf), round(cf))


def pick(readings: List[SideReading]) -> Optional[SideReading]:
    """The usable side that measured more (the sonar degrades up close).
    Alone, a side must see the wall next to the kart's cell
    (SIDE_SONAR_SINGLE_ADJACENT_ONLY)."""
    usable = [r for r in readings if r.usable and not r.big
              and not (r.far and SIDE_SONAR_SINGLE_ADJACENT_ONLY)]
    if not usable:
        return None
    return max(usable, key=lambda r: r.measured_cm)


@dataclass(frozen=True)
class SideCorrection:
    """What one measurement concluded: the lateral offset along the LEFT beam
    (+ = the kart is further left than believed), and from which side(s)."""
    tag: str                          # "left" | "right" | "both"
    offset_m: float
    common_m: Optional[float] = None  # "both" only: the residual both share
    note: Optional[str] = None        # why a usable pair was not used


def combine(readings: List[SideReading]) -> Optional[SideCorrection]:
    """The lateral offset from the usable sides: the half-difference when
    both count and agree on the corridor, else the far side alone."""
    by_tag = {r.tag: r for r in readings if r.usable}
    note = None
    if "left" in by_tag and "right" in by_tag:
        r_left = by_tag["left"].residual_m
        r_right = by_tag["right"].residual_m
        common = (r_left + r_right) / 2.0
        if abs(common) <= SIDE_SONAR_PAIR_MAX_COMMON_M:
            return SideCorrection("both", (r_right - r_left) / 2.0, common)
        note = f"par inconsistente (comum {common * 100:+.1f} cm)"
    best = pick(readings)
    if best is None:
        return None
    return SideCorrection(best.tag, -best.sign * best.residual_m, note=note)


class SonarFix:
    """One sonar correction (front + sides), polled once per frame
    (non-blocking, like Recenter). See the module docstring.

        [settle -> sample -> judge] -> (turn step -> settle -> sample -> judge)* -> done

    `poll` returns "pending" or "done". Afterwards: `anchor_shift` (dx, dy)
    for the runner to apply, or None; `lateral_ok` / `longitudinal_ok` (the
    last measurement); `succeeded` (any measurement used); `turned` (the kart
    turned toward `turn_to`).
    """

    def __init__(self, view, origin, cell_length, link, wx, wy, wth,
                 turn_to: Optional[float] = None, turn_speed: float = 0.35,
                 measure_first: bool = True, purpose: str = ARRIVAL,
                 clock=time.monotonic, service=None):
        self._clock = clock
        # FAST_MODE: decided once per session, with the service to read from.
        self._service = service
        self.fast = bool(service is not None and is_fast())
        self._settle_t0 = clock()
        self._sample_after = 0.0
        self.view = view
        self.origin = origin
        self.cell_length = cell_length
        self.link = link
        self.turn_speed = turn_speed
        self.turn_to = turn_to
        self.purpose = purpose

        self.succeeded = False
        self.lateral_ok = False
        self.longitudinal_ok = False
        self.turned = False
        self.anchor_shift: Optional[Tuple[float, float]] = None
        # Raw side medians (cm) of the LAST measurement, facing the heading the
        # kart is left with -- TURNING_IS_UNSAFE reads them before the leg.
        self.last_side_cm: Optional[dict] = None
        # (label, side readings, lateral correction, front reading) per measurement.
        self.measurements: List[Tuple[str, List[SideReading], Optional[SideCorrection],
                                      SideReading]] = []
        # (label, correction) of every axis used: the sides' SideCorrection,
        # and a "front" one (offset along the heading, + = ahead) for the front.
        self.used: List[Tuple[str, SideCorrection]] = []
        # Every usable axis as a pose_measure Row on the error at the session's
        # start belief -- deadband or not (POSE_FUSION, runner/pose_estimator).
        self.rows: List[Row] = []
        # SONAR_CONE_MODEL: the cone check, and (POSE_FUSION) the belief's
        # sigma along a beam -- set by the runner after construction.
        self.cone = False
        self.belief_sigma = None
        self.refused: Optional[str] = None
        self.status = "assentando"
        self._parts: List[str] = []
        self._shift = (0.0, 0.0)
        self._steps = 0
        self._clear_moves = 0          # clearing moves before the current step
        self.clear_moved_m = 0.0       # all clearing moves, signed sum

        self._label = purpose
        self._settle_until = clock() + SIDE_SONAR_SETTLE_S
        self._deadline = 0.0
        self._last_ts = None
        self._values = {"left": [], "right": [], FRONT: []}
        self._frames = 0
        self._seen_active = False
        self._active_by = 0.0
        self._start_cts = None
        self._drive_tel: dict = {}
        self._phase = "settle" if (measure_first or turn_to is None) else "next_turn"

    # -- poll ------------------------------------------------------------------
    def poll(self, drive_tel: dict, wx: float, wy: float, wth: float) -> str:
        self._drive_tel = drive_tel or {}
        if self._phase == "done":
            return "done"
        if self._phase == "next_turn":
            return self._next_turn(wx, wy, wth)
        if self._phase == "settle":
            if self._drive_tel.get("goal_active"):
                self._settle_until = self._clock() + SIDE_SONAR_SETTLE_S
                self._settle_t0 = self._clock()
                return "pending"
            if self.fast:
                return self._fast_settle(wx, wy, wth)
            if self._clock() < self._settle_until:
                return "pending"
            self._start_sampling()
            return "pending"
        if self._phase == "sample":
            return self._do_sample(wx, wy, wth)
        if self._phase == "fast_sample":
            return self._do_fast_sample(wx, wy, wth)
        if self._phase in ("turn", "move"):
            return self._do_turn(self._drive_tel, wth)
        return "done"

    # -- FAST_MODE: still window + buffered frames from the service -------------
    def _fast_settle(self, wx, wy, wth) -> str:
        now = self._clock()
        since = self._service.still_since
        if since is not None and now - since >= FAST_SETTLE_S:
            self._sample_after = since + FAST_SETTLE_S
            self._deadline = now + FAST_SAMPLE_TIMEOUT_S
            self._phase = "fast_sample"
            self.status = f"lendo os sonares ({self._label}, rapido)"
            return self._do_fast_sample(wx, wy, wth)
        if now - self._settle_t0 > FAST_STILL_TIMEOUT_S:
            vlog("rapido", f"{self._label}: sem janela parada em "
                           f"{FAST_STILL_TIMEOUT_S:.1f} s -- amostragem normal")
            self._start_sampling()
        return "pending"

    def _do_fast_sample(self, wx, wy, wth) -> str:
        vals, count = self._service.values_after(self._sample_after, FAST_SAMPLES)
        if count < FAST_SAMPLES and self._clock() < self._deadline:
            if self._service.still_since is None:
                # Moved again (bumped, a late command): wait for a new window.
                self._phase = "settle"
                self._settle_t0 = self._clock()
            return "pending"
        if count == 0:
            return self._refuse("servico de sonares sem quadros parados")
        self._values = {"left": vals["left"], "right": vals["right"], FRONT: vals["front"]}
        self._frames = count
        vlog("rapido", f"{self._label}: {count} quadro(s) parados do servico "
                       f"(E {vals['left']} D {vals['right']} F {vals['front']})")
        self._judge(wx, wy, wth)
        return self._next_turn(wx, wy, wth)

    def _start_sampling(self) -> None:
        self._phase = "sample"
        self._values = {"left": [], "right": [], FRONT: []}
        self._frames = 0
        self._last_ts = None
        self._deadline = self._clock() + SIDE_SONAR_SAMPLE_TIMEOUT_S
        self.status = f"lendo os sonares ({self._label})"

    def _do_sample(self, wx, wy, wth) -> str:
        try:
            ts, sonar, fresh = self.link.sonar_telemetry()
        except AttributeError:
            return self._refuse("link sem sonar_telemetry()")
        if not any(t in sonar for t in SIDES):
            if ts is None and self._clock() < self._deadline:
                return "pending"            # no telemetry message yet
            return self._refuse("telemetria sem sonares laterais")
        if fresh is False:
            if self._clock() < self._deadline:
                return "pending"
            return self._refuse("processo de sensores parado (leituras congeladas)")
        if ts is not None and ts != self._last_ts:
            self._last_ts = ts
            self._frames += 1
            for tag in (*SIDES, FRONT):
                s = sonar.get(tag)
                if s is None and tag == FRONT:
                    # No `sonar.front`: the guard's reading is the same sensor.
                    s = {"cm": self._drive_tel.get("front_distance_cm"), "healthy": True}
                s = s or {}
                cm = s.get("cm")
                if s.get("healthy") and cm is not None:
                    try:
                        self._values[tag].append(float(cm))
                    except (TypeError, ValueError):
                        pass
        if self._frames < SIDE_SONAR_SAMPLES and self._clock() < self._deadline:
            return "pending"
        self._judge(wx, wy, wth)
        return self._next_turn(wx, wy, wth)

    def _judge(self, wx, wy, wth) -> None:
        sx, sy = self._shift
        bx, by = wx + sx, wy + sy
        readings = [judge_side(self.view, self.origin, self.cell_length,
                               bx, by, wth, tag, self._values[tag],
                               cone=self.cone, belief_sigma=self.belief_sigma)
                    for tag in SIDES]
        front = judge_front(self.view, self.origin, self.cell_length,
                            bx, by, wth, self._values[FRONT],
                            cone=self.cone, belief_sigma=self.belief_sigma)
        fix = combine(readings)
        self.last_side_cm = {tag: (float(median(self._values[tag]))
                                   if self._values[tag] else None) for tag in SIDES}
        self.measurements.append((self._label, readings, fix, front))
        detail = "; ".join(r.describe() for r in readings + [front])
        out = []

        shift0 = self._shift
        # Lateral, from the sides: an offset along the LEFT beam.
        self.lateral_ok = fix is not None
        if fix is not None:
            h = pm.left(wth)
            self.rows.append(pm.Row(h, pm.dot(h, shift0) + fix.offset_m,
                                    FUSION_SIGMA_SIDE_PAIR_M if fix.tag == "both"
                                    else FUSION_SIGMA_SIDE_SINGLE_M, "lat"))
        if front.usable:
            h = pm.fwd(wth)
            self.rows.append(pm.Row(h, pm.dot(h, shift0) - front.residual_m,
                                    pm.front_sigma(front.measured_cm / 100.0,
                                                   FUSION_SIGMA_FRONT_M,
                                                   FUSION_SIGMA_FRONT_PER_M), "long"))
        if fix is None:
            out.append("lateral: nada")
        else:
            self.used.append((self._label, fix))
            if abs(fix.offset_m) >= SIDE_SONAR_MIN_CORRECTION_M:
                left = wth + HALF_PI
                k = SIDE_SONAR_GAIN * fix.offset_m
                sx, sy = sx + k * math.cos(left), sy + k * math.sin(left)
                # Printed along the beam of the side used (the pair: along the
                # left beam, + = toward the left wall).
                along = -k if fix.tag == "right" else k
                what = f"{along * 100:+.1f} cm"
            else:
                what = "mantida"
            if fix.tag == "both":
                who = f"E-D (comum {fix.common_m * 100:+.1f} cm)"
            else:
                who = "esquerdo" if fix.tag == "left" else "direito"
                if fix.note:
                    who += f" [{fix.note}]"
            out.append(f"lateral {who} -> {what}")

        # Longitudinal, from the front: residual > 0 = the kart is further
        # from the wall ahead than believed, i.e. behind the belief.
        self.longitudinal_ok = front.usable
        if not front.usable:
            out.append("longitudinal: nada")
        else:
            residual = front.residual_m
            self.used.append((self._label, SideCorrection(FRONT, -residual)))
            if abs(residual) >= SIDE_SONAR_MIN_CORRECTION_M:
                k = SIDE_SONAR_GAIN * residual
                sx, sy = sx - k * math.cos(wth), sy - k * math.sin(wth)
                out.append(f"longitudinal frente -> {-k * 100:+.1f} cm")
            else:
                out.append("longitudinal frente -> mantida")

        if self.lateral_ok or self.longitudinal_ok:
            self.succeeded = True
        if (sx, sy) != self._shift:
            self._shift = (sx, sy)
            self.anchor_shift = self._shift
        self._parts.append(f"{self._label}: {', '.join(out)} ({detail})")

    # -- turns -------------------------------------------------------------------
    def _next_turn(self, wx, wy, wth) -> str:
        """One more step toward `turn_to` -- after a clearing move first if
        the body would touch a wall turning from here -- or the end."""
        if self.turn_to is None:
            return self._finish()
        delta = math.degrees(_wrap(self.turn_to - wth))
        if abs(delta) < 1.0:
            return self._finish()
        step = math.copysign(min(abs(delta), SONAR_MAX_TURN_STEP_DEG), delta)
        if KART_TURN_CLEARANCE and self._clear_first(wx, wy, wth, step):
            return "pending"
        self._clear_moves = 0
        vlog("giro", f"{self.purpose}: passo {self._steps + 1}: {step:+.0f} deg "
                     f"(rumo {math.degrees(wth):+.1f} -> {math.degrees(self.turn_to):+.1f})")
        self.link.turn(step, self.turn_speed)
        self.turned = True
        # What this step must do, and whether another step is PLANNED after
        # it: FAST skips the measurement only between planned steps.
        self._step_cmd = step
        self._step_from = wth
        self._planned_after = delta - step
        self._steps += 1
        self._label = f"apos giro {self._steps} ({step:+.0f} deg)"
        self._seen_active = False
        self._active_by = self._clock() + SWEEP_START_GRACE_S
        self._start_cts = issue_stamp(self.link)
        self._phase = "turn"
        self.status = f"girando {step:+.0f} deg para a proxima perna"
        return "pending"

    def _clear_first(self, wx, wy, wth, step) -> bool:
        """Start a clearing move when turning `step` deg from the believed
        pose would put the body into a wall. True when one was issued."""
        bx, by = wx + self._shift[0], wy + self._shift[1]
        if self.fast:
            # Measured less: the turn must clear every pose the belief may hide.
            hit = envelope_turn_hits(self.view, self.origin, self.cell_length, bx, by,
                                     wth, math.radians(step))
        else:
            hit = turn_hits(self.view, self.origin, self.cell_length, bx, by, wth,
                            math.radians(step))
        if hit is None:
            vlog("giro", f"{step:+.0f} deg a partir de ({bx:+.3f}, {by:+.3f}), "
                         f"{math.degrees(wth):+.1f} deg: caixa livre")
            return False
        vlog("giro", f"{step:+.0f} deg a partir de ({bx:+.3f}, {by:+.3f}), "
                     f"{math.degrees(wth):+.1f} deg: caixa encosta em {hit}")
        if self._clear_moves >= KART_TURN_MAX_CLEAR_MOVES:
            self._parts.append(f"giro {step:+.0f} deg ainda encosta em {hit} apos "
                               f"{self._clear_moves} movimento(s) -- girando assim mesmo")
            return False
        move = None
        if self.fast:
            move = envelope_clearing_move(self.view, self.origin, self.cell_length,
                                          bx, by, wth, math.radians(step))
            if move is None:
                # An offset ACROSS the heading in the envelope: no move along
                # it clears that. Back to the belief alone -- clear there means
                # turn as is, without a move that buys nothing.
                if turn_hits(self.view, self.origin, self.cell_length, bx, by, wth,
                             math.radians(step)) is None:
                    vlog("giro", f"{step:+.0f} deg: nenhum avanco/recuo livra o envelope "
                                 f"(desvio lateral); a crenca gira livre -- girando")
                    return False
                vlog("giro", f"{step:+.0f} deg: nenhum avanco/recuo livra o envelope -- "
                             f"so a crenca")
        if move is None:
            move = clearing_move(self.view, self.origin, self.cell_length, bx, by, wth,
                                 math.radians(step))
        if move is None:
            self._parts.append(f"giro {step:+.0f} deg encosta em {hit} e nenhum avanco/"
                               f"recuo livra (desvio lateral?) -- girando assim mesmo")
            return False
        self.link.drive_distance(move, RECENTER_SPEED)
        self._clear_moves += 1
        self.clear_moved_m += move
        verb = "avancando" if move > 0 else "recuando"
        self._parts.append(f"giro {step:+.0f} deg encostaria em {hit}: {verb} "
                           f"{abs(move) * 100:.1f} cm antes")
        self._label = (f"apos {'avancar' if move > 0 else 'recuar'} "
                       f"{abs(move) * 100:.1f} cm")
        self._seen_active = False
        self._active_by = self._clock() + SWEEP_START_GRACE_S
        self._start_cts = issue_stamp(self.link)
        self._phase = "move"
        self.status = (f"{verb} {abs(move) * 100:.1f} cm para girar "
                       f"{step:+.0f} deg sem encostar em {hit}")
        return True

    def _do_turn(self, drive_tel, wth: Optional[float] = None) -> str:
        if drive_tel.get("goal_active"):
            self._seen_active = True
        if not self._seen_active and still_starting(drive_tel, self._clock(), self._active_by, self._start_cts):
            return "pending"
        if drive_tel.get("goal_active"):
            return "pending"
        vlog("giro", f"{'giro' if self._phase == 'turn' else 'movimento'} terminou "
                     f"(goal_active visto={self._seen_active})")
        # A new heading or a new spot: its axes are judged afresh.
        self.lateral_ok = self.longitudinal_ok = False
        if self.fast and FAST_MEASURE_AFTER_TURN_ONLY and self._skip_measure(wth):
            self._phase = "next_turn"
            self.status = "seguindo sem medir (rapido)"
            return "pending"
        self.status = ("assentando apos o giro" if self._phase == "turn"
                       else "assentando apos o movimento")
        self._phase = "settle"
        self._settle_until = self._clock() + SIDE_SONAR_SETTLE_S
        self._settle_t0 = self._clock()
        return "pending"

    def _skip_measure(self, wth: Optional[float]) -> bool:
        """FAST_MODE: no measurement after a clearing move, nor after a turn
        step with another step still to come -- only facing `turn_to`."""
        if self._phase == "move":
            return True
        if self.turn_to is None or wth is None:
            return False
        step = getattr(self, "_step_cmd", None)
        if step is None:
            return False
        done = math.degrees(_wrap(wth - self._step_from))
        if abs(done - step) > FAST_TURN_SHORT_DEG:
            # Came up short (hit a wall, slipped): exactly when the belief
            # needs the sonars before anything else is decided from it.
            self._parts.append(f"giro {step:+.0f} deg parou em {done:+.0f} deg "
                               f"(encostou?) -- medindo")
            vlog("rapido", f"giro {step:+.0f} deg fez {done:+.1f} deg -- mede antes "
                           f"de seguir")
            return False
        return abs(self._planned_after) >= 1.0

    def _refuse(self, why: str) -> str:
        self.refused = why
        self._parts.append(f"{self._label}: {why}")
        # Without readings nothing is measured after the turns: the leg makes
        # them (its goto), as without this session.
        self.turn_to = None
        return self._finish()

    def _finish(self) -> str:
        self._phase = "done"
        self.status = self.summary()
        return "done"

    # -- reporting ---------------------------------------------------------------
    def summary(self) -> str:
        return " | ".join(self._parts) or self.status


# The name the runner used before the front sonar joined in.
SideSonarFix = SonarFix


class SonarSampler:
    """Medians of the three sonars over SIDE_SONAR_SAMPLES fresh telemetry
    frames (at most SIDE_SONAR_SAMPLE_TIMEOUT_S) -- the sampling SonarFix does,
    for sessions that only need the readings (runner/line_fit.py).

    `poll(drive_tel)` -> "pending" | "done" | "refused"; then `medians`
    {"left"|"right"|"front": cm or None} or `refused` (why)."""

    def __init__(self, link, clock=time.monotonic):
        self.link = link
        self._clock = clock
        self.medians = {}
        self.refused: Optional[str] = None
        self._values = {"left": [], "right": [], FRONT: []}
        self._frames = 0
        self._last_ts = None
        self._deadline = clock() + SIDE_SONAR_SAMPLE_TIMEOUT_S

    def poll(self, drive_tel: dict) -> str:
        try:
            ts, sonar, fresh = self.link.sonar_telemetry()
        except AttributeError:
            self.refused = "link sem sonar_telemetry()"
            return "refused"
        if not any(t in sonar for t in SIDES):
            if ts is None and self._clock() < self._deadline:
                return "pending"
            self.refused = "telemetria sem sonares laterais"
            return "refused"
        if fresh is False:
            if self._clock() < self._deadline:
                return "pending"
            self.refused = "processo de sensores parado (leituras congeladas)"
            return "refused"
        if ts is not None and ts != self._last_ts:
            self._last_ts = ts
            self._frames += 1
            for tag in (*SIDES, FRONT):
                s = sonar.get(tag)
                if s is None and tag == FRONT:
                    s = {"cm": (drive_tel or {}).get("front_distance_cm"), "healthy": True}
                s = s or {}
                cm = s.get("cm")
                if s.get("healthy") and cm is not None:
                    try:
                        self._values[tag].append(float(cm))
                    except (TypeError, ValueError):
                        pass
        if self._frames < SIDE_SONAR_SAMPLES and self._clock() < self._deadline:
            return "pending"
        self.medians = {tag: (float(median(v)) if v else None)
                        for tag, v in self._values.items()}
        return "done"
