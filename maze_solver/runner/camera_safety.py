"""
Camera safety check: one look at EVERY cell arrival, with the head where it
already sits between pose fixes -- CAMERA_SAFETY_PAN / CAMERA_SAFETY_TILT,
"frente_baixo" by default -- to tell how
well the simulation at the believed pose fits the camera frame. Past the
safety margin the runner starts the full camera pose fix (CameraFixV2) right
there, due or not.

Why: the scheduled fix runs every CAMERA_V2_EVERY_N_CELLS cells and is slow
(seven views, up to two measurements). Between two of them the belief can still
go wrong fast -- a wheel slip, a bump against a box, a closest obstacle
reference that read the wrong side. This is the cheap watch in between: no
servo move in the usual case, a couple of frames, one view.

Polled once per frame like the other boundary sessions:

    settle_kart -> [aim -> wait_servo -> settle_servo]  (only if the head is
                -> capture -> processing -> done         not there already)

What it measures, from that one view:
  encaixe  mean |offset| (px) of the simulated box edges at the BELIEVED pose
           against the real ones, and the share of them that found a real edge
           at all: how well the simulation fits, as seen. A mean, not a
           median: a yaw error moves the boxes' vertical sides, while the many
           floor-contact points barely move along their normals;
  pose     the single-view edge fit CameraFixV2 makes (yaw, longitudinal,
           lateral, common pitch), which splits that misfit into what the fix
           corrects (yaw, longitudinal) and what it does not (lateral, the
           closest obstacle reference's axis).
The decision uses yaw, longitudinal and -- since the fix corrects it
(CAMERA_V2_APPLY_LAT) -- lateral, each only when observable (the same std
gates as the fix). The real kart at (3,6), 2026-11-10, sat 8 cm left with the
heading fine: lateral past CAMERA_SAFETY_LAT_M starts the fix, which moves the
belief and turns the kart toward the centre line.

A frame the colour model cannot segment, or too few box edges in range, is
"inconclusivo": no decision, nothing started.
"""
from __future__ import annotations

import math
import threading
import time
from typing import List, NamedTuple, Optional, Tuple

import numpy as np

from runner.camera_fix_v2 import (PoseParams, make_segmenter, measure_prepared,
                                  undistort)
from runner.camera_setup import safety_head_view, v2_views
from runner.camera_fix_constants import (CAMERA_FIX_FRAME_LATENCY_S,
                                         CAMERA_FIX_KART_MOVED_DEG,
                                         CAMERA_FIX_KART_MOVED_M,
                                         CAMERA_FIX_KART_SETTLE_S,
                                         CAMERA_FIX_SERVO_ACK_TIMEOUT_S,
                                         CAMERA_FIX_SERVO_SETTLE_S,
                                         CAMERA_FIX_VIEW_TIMEOUT_S,
                                         CAMERA_SAFETY_FRAMES, CAMERA_SAFETY_LAT_M,
                                         CAMERA_SAFETY_LONG_M, CAMERA_V2_APPLY_LAT,
                                         CAMERA_V2_MAX_STD_LAT_M,
                                         CAMERA_SAFETY_MAX_FIT_PX,
                                         CAMERA_SAFETY_MIN_MATCHED,
                                         CAMERA_SAFETY_YAW_DEG, CAMERA_V2_MIN_POINTS,
                                         CAMERA_V2_MAX_STD_LONG_M,
                                         CAMERA_V2_MAX_STD_YAW_DEG, CAMERA_V2_SEARCH_PX,
                                         CAMERA_V2_SPLIT_PAN)
from runner.edge_match import EdgeFit, match_all, solve_edges
from runner.wall_world import WallWorld

# The purpose CameraFixV2 runs with when this check started it.
SAFETY = "seguranca"

OK = "ok"
OUT = "fora"
INCONCLUSIVE = "inconclusivo"

_NAN3 = (math.nan, math.nan, math.nan)


class SafetyResult(NamedTuple):
    outcome: str                 # OK | OUT | INCONCLUSIVE
    reason: str
    fit_px: float = math.nan     # mean |offset| at the believed pose, px
    matched: float = math.nan    # share of simulated edge points with a real match
    n_points: int = 0            # points the fit used
    yaw: float = math.nan        # rad, true - believed heading
    long: float = math.nan       # m, along the heading
    lat: float = math.nan        # m, + = left (informative only)
    std: Tuple[float, float, float] = _NAN3
    duration_s: float = 0.0

    @property
    def triggers(self) -> bool:
        return self.outcome == OUT

    def summary(self) -> str:
        if self.outcome == INCONCLUSIVE:
            return f"{self.outcome} ({self.reason})"
        out = (f"{self.outcome}: encaixe {self.fit_px:.1f} px "
               f"({self.matched * 100:.0f}% das bordas casadas)")
        if math.isfinite(self.yaw):
            out += (f", yaw {math.degrees(self.yaw):+.2f}+-{math.degrees(self.std[0]):.2f} deg, "
                    f"long {self.long * 100:+.1f}+-{self.std[1] * 100:.1f} cm, "
                    f"lat {self.lat * 100:+.1f} cm")
        if self.reason:
            out += f" -- {self.reason}"
        return out


def safety_view(calib):
    """The v2 view the head holds between fixes: CAMERA_SAFETY_PAN at
    CAMERA_SAFETY_TILT -- "frente_baixo" by default. A calibration without it
    falls back to the split pan at the fix tilt."""
    v = safety_head_view(calib)
    if v is not None:
        return v
    views = [v for v in v2_views(calib) if (v.pan_name or v.name) == CAMERA_V2_SPLIT_PAN]
    for v in views:
        if calib.view_tilt(v)[0] == int(calib.tilt_pct):
            return v
    return views[-1] if views else None


def judge(fit: Optional[EdgeFit], yaw_margin_deg: float = CAMERA_SAFETY_YAW_DEG,
          long_margin_m: float = CAMERA_SAFETY_LONG_M,
          lat_margin_m: float = CAMERA_SAFETY_LAT_M) -> Tuple[str, str]:
    """(outcome, reason) of one fit against the safety margins. Lateral
    counts only when the fix applies it (CAMERA_V2_APPLY_LAT)."""
    if fit is None or not fit.ok:
        return INCONCLUSIVE, (fit.reason if fit is not None else "sem ajuste")
    psi, a, b = float(fit.x[0]), float(fit.x[1]), float(fit.x[2])
    yaw_seen = float(fit.std[0]) <= math.radians(CAMERA_V2_MAX_STD_YAW_DEG)
    long_seen = float(fit.std[1]) <= CAMERA_V2_MAX_STD_LONG_M
    lat_seen = CAMERA_V2_APPLY_LAT and float(fit.std[2]) <= CAMERA_V2_MAX_STD_LAT_M
    over = []
    if yaw_seen and abs(psi) > math.radians(yaw_margin_deg):
        over.append(f"yaw {math.degrees(psi):+.1f} deg passa de {yaw_margin_deg:.1f}")
    if long_seen and abs(a) > long_margin_m:
        over.append(f"long {a * 100:+.1f} cm passa de {long_margin_m * 100:.1f}")
    if lat_seen and abs(b) > lat_margin_m:
        over.append(f"lat {b * 100:+.1f} cm passa de {lat_margin_m * 100:.1f}")
    if over:
        return OUT, "; ".join(over)
    if not yaw_seen and not long_seen:
        return INCONCLUSIVE, "yaw e long nao observaveis"
    notes = [n for n, seen in (("yaw nao observavel", yaw_seen),
                               ("long nao observavel", long_seen)) if not seen]
    return OK, "; ".join(notes)


def misfit(fit_px: float, matched: float, n_found: int,
           max_fit_px: float = CAMERA_SAFETY_MAX_FIT_PX,
           min_matched: float = CAMERA_SAFETY_MIN_MATCHED,
           min_points: int = CAMERA_V2_MIN_POINTS) -> Optional[str]:
    """Why the simulation at the believed pose plainly does NOT fit the frame,
    or None. Only with enough matched edges to say so."""
    if n_found < min_points or not math.isfinite(fit_px):
        return None
    bad = []
    if fit_px > max_fit_px:
        bad.append(f"{fit_px:.1f} px (max {max_fit_px:.1f})")
    if matched < min_matched:
        bad.append(f"{matched * 100:.0f}% casadas (min {min_matched * 100:.0f}%)")
    return ("encaixe ruim: " + ", ".join(bad)) if bad else None


def decide(fit: Optional[EdgeFit], fit_px: float, matched: float,
           n_found: int) -> Tuple[str, str]:
    """judge(fit), except that a fit that cannot decide (none, or neither yaw
    nor long observable) on a frame the believed pose plainly misfits is
    "fora": one forward view cannot tell yaw from lateral (on the real kart at
    (3,6), 2026-11-10: yaw +2 / lat +6 cm, +4 / +4 and +6 / +2 fit alike, all
    4 cm back, and the single-view fit failed), the full fix's side views can.
    A fit that explains the misfit as lateral only still says "ok"."""
    outcome, reason = judge(fit)
    if outcome != INCONCLUSIVE:
        return outcome, reason
    why = misfit(fit_px, matched, n_found)
    if why is None:
        return outcome, reason
    return OUT, f"{why}; ajuste de uma vista: {reason}"


def _moved(a, b) -> Tuple[float, float]:
    d = math.hypot(a[0] - b[0], a[1] - b[1])
    th = math.degrees(abs((a[2] - b[2] + math.pi) % (2 * math.pi) - math.pi))
    return d, th


class CameraSafetyCheck:
    """One look forward; `result` (SafetyResult) once `poll` returns "done"."""

    def __init__(self, calib, head, stream, link, world: WallWorld, odom_ref,
                 frames: int = CAMERA_SAFETY_FRAMES, clock=time.monotonic):
        self.calib = calib
        self.head = head
        self.stream = stream
        self.link = link
        self.world = world
        self.odom_ref = odom_ref
        self.n_frames = max(1, int(frames))
        self._clock = clock
        self.view = safety_view(calib)
        self.segmenter = make_segmenter()

        self.result: Optional[SafetyResult] = None
        self.status = "assentando kart"
        self.capture_pose = None
        self.moved_head = False
        self._odom_capture = None
        self._t0 = clock()
        self._phase = "settle_kart"
        self._settle_until = self._t0 + CAMERA_FIX_KART_SETTLE_S
        self._target = (0, 0)
        self._deadline = 0.0
        self._ready_at = 0.0
        self._last_count = -1
        self._frames: List[np.ndarray] = []
        self._worker: Optional[threading.Thread] = None
        self._done = threading.Event()
        self._out = None
        # What the check saw, for the bench tools (test_camera_safety.py): the
        # first undistorted frame, its wallness field, the fit and its params.
        self.frame: Optional[np.ndarray] = None
        self.real = None
        self.fit: Optional[EdgeFit] = None
        self.params: Optional[PoseParams] = None
        self._error: Optional[str] = None
        if self.view is None:
            self._finish(INCONCLUSIVE, "calibracao sem a vista da frente")

    # -- poll ------------------------------------------------------------------
    def poll(self, drive_tel: dict, odom_pose, wx: float, wy: float, wth: float) -> str:
        if self._phase == "done":
            return "done"
        if self._phase == "settle_kart":
            return self._do_settle_kart(drive_tel, odom_pose, wx, wy, wth)
        if (self._phase in ("wait_servo", "settle_servo", "capture")
                and odom_pose is not None and self._odom_capture is not None):
            d, th = _moved(odom_pose, self._odom_capture)
            if d > CAMERA_FIX_KART_MOVED_M or th > CAMERA_FIX_KART_MOVED_DEG:
                return self._finish(INCONCLUSIVE, f"kart se mexeu durante a captura "
                                                  f"({d * 100:.1f} cm, {th:.1f} deg)")
        if self._phase == "wait_servo":
            if self._acked():
                self._ready_at = self._clock() + CAMERA_FIX_SERVO_SETTLE_S
                self._phase = "settle_servo"
            return "pending"
        if self._phase == "settle_servo":
            if self._clock() >= self._ready_at:
                self._start_capture()
            return "pending"
        if self._phase == "capture":
            return self._do_capture()
        return self._do_processing()

    def _do_settle_kart(self, drive_tel, odom_pose, wx, wy, wth) -> str:
        if drive_tel.get("goal_active"):
            self._settle_until = self._clock() + CAMERA_FIX_KART_SETTLE_S
            return "pending"
        if self._clock() < self._settle_until or odom_pose is None:
            return "pending"
        self.capture_pose = (float(wx), float(wy), float(wth))
        self._odom_capture = tuple(odom_pose)
        self._target = (int(self.calib.pan_pct(self.view)),
                        int(self.calib.view_tilt(self.view)[0]))
        here = (getattr(self.head, "pan_pct", None), getattr(self.head, "tilt_pct", None))
        if here == self._target:
            # The usual case: the head has held this position since the last
            # fix or the start of the run -- no move, no servo settle.
            self._start_capture()
        else:
            self.moved_head = True
            self.head.set_percents(*self._target)
            self._deadline = self._clock() + CAMERA_FIX_SERVO_ACK_TIMEOUT_S
            self._phase = "wait_servo"
            self.status = "apontando a camera para a frente"
        return "pending"

    def _acked(self) -> bool:
        if self._clock() >= self._deadline:
            return True
        try:
            tel = self.link.servo_telemetry() if self.link is not None else {}
        except Exception:                                       # noqa: BLE001
            tel = {}
        if not tel:
            return True
        pan_ch = str(getattr(self.head, "PAN_CHANNEL", 5))
        tilt_ch = str(getattr(self.head, "TILT_CHANNEL", 1))
        try:
            return (int(round(float(tel.get(pan_ch)))) == self._target[0]
                    and int(round(float(tel.get(tilt_ch)))) == self._target[1])
        except (TypeError, ValueError):
            return True

    def _start_capture(self) -> None:
        # Only frames that finished arriving after this: one already in
        # transit was taken before the kart (or the head) was still.
        self._ready_at = self._clock() + CAMERA_FIX_FRAME_LATENCY_S
        self._deadline = self._clock() + CAMERA_FIX_VIEW_TIMEOUT_S
        _f, count, _t = self.stream.latest_stamped()
        self._last_count = count
        self._frames = []
        self._phase = "capture"
        self.status = "olhando para a frente"

    def _do_capture(self) -> str:
        frame, count, t_recv = self.stream.latest_stamped()
        if frame is not None and count != self._last_count and t_recv >= self._ready_at:
            self._frames.append(frame.copy())
            self._last_count = count
        if len(self._frames) < self.n_frames and self._clock() < self._deadline:
            return "pending"
        if not self._frames:
            return self._finish(INCONCLUSIVE, "sem frames novos")
        self._done = threading.Event()
        self._worker = threading.Thread(target=self._work, args=(list(self._frames),),
                                        daemon=True, name="CameraSafety")
        self._worker.start()
        self._phase = "processing"
        self.status = "comparando com a simulacao"
        return "pending"

    # -- worker ----------------------------------------------------------------
    def _work(self, frames) -> None:
        try:
            prepared = [undistort(self.calib, f) for f in frames]
            real, why, img0 = measure_prepared(self.calib, self.view, prepared,
                                               self.capture_pose, self.world, self.segmenter)
            self.frame = img0
            if real is None:
                self._out = why
                return
            self.real = real
            reals = {self.view.name: real}
            params = PoseParams(self.calib, [self.view], self.capture_pose)
            self.params = params
            # The fit as it stands: the believed pose, nothing adjusted.
            _edges, deltas = match_all(reals, self.world, params.build(params.x0),
                                       CAMERA_V2_SEARCH_PX, obstacles=self.world.obstacles)
            d = deltas[self.view.name]
            found = np.isfinite(d)
            matched = float(np.count_nonzero(found)) / d.size if d.size else 0.0
            fit_px = float(np.mean(np.abs(d[found]))) if found.any() else math.nan
            n_found = int(np.count_nonzero(found))
            fit = solve_edges(reals, self.world, params.build, params.x0, params.sigma,
                              params.steps, obstacles=self.world.obstacles,
                              grid=params.grid, max_step=params.max_step)
            self.fit = fit
            self._out = (fit_px, matched, n_found, fit)
        except Exception as exc:                                # noqa: BLE001
            self._error = f"falha na checagem: {type(exc).__name__}: {exc}"
        finally:
            self._done.set()

    def _do_processing(self) -> str:
        if not self._done.is_set():
            return "pending"
        if self._error is not None:
            return self._finish(INCONCLUSIVE, self._error)
        if not isinstance(self._out, tuple):
            return self._finish(INCONCLUSIVE, str(self._out or "sem medida"))
        fit_px, matched, n_found, fit = self._out
        outcome, reason = decide(fit, fit_px, matched, n_found)
        if fit is None or not fit.ok:
            return self._finish(outcome, reason, fit_px=fit_px, matched=matched)
        return self._finish(outcome, reason, fit_px=fit_px, matched=matched,
                            n_points=int(fit.n_points),
                            yaw=float(fit.x[0]), long=float(fit.x[1]), lat=float(fit.x[2]),
                            std=tuple(float(s) for s in fit.std[:3]))

    def _finish(self, outcome: str, reason: str, **kw) -> str:
        self.result = SafetyResult(outcome, reason, duration_s=self._clock() - self._t0, **kw)
        self.status = self.result.summary()
        self._phase = "done"
        return "done"
