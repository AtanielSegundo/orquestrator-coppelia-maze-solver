import math
import os
import time
from typing import List, Optional, Tuple

import pyray as pr

import Coppelia.helpers as cop
from Coppelia.drive import TiredWheel
from camera_link import CameraMirror, MjpegCamera
from shadow import (KartLink, SimMirror, grid_heading_to_world_theta,
                    world_theta_to_grid_heading, wrap)

import src.styles as styles
from src.renders import HUDView, KartView, MazeView
from src.solver import DIRECTIONS, solve_bfs, heading_between

from runner.constants import (CAIXA_COR, GRID_HEADING_LABEL, LIVE_RETRY_INTERVAL_S,
                              RANGE_FIX_MAX_PREDICTED_M, SCAN_FIT_MIN_SAMPLES,
                              OBSTACLE_DISTANCE_CM, SENSOR_CLEAR_CONFIRMATIONS,
                              SENSOR_FORWARD_OFFSET_M, SENSOR_FROZEN_TRAVEL_M,
                              OBSTACLE_HIT_DEPTH_M, OBSTACLE_ALIGN_TOLERANCE_DEG,
                              OBSTACLE_STEADY_SPEED_MPS, OBSTACLE_CONFIRM_S,
                              OBSTACLE_SUSPECT_TIMEOUT_S, SWEEP_EVERY_N_LEGS,
                              LEG_MAX_CELLS, CLOSEST_OBSTACLE_AS_REFERENCE,
                              NEXT_BEST_CLOSEST_AS_REFERENCE, MAX_NEXT_BEST_CELLS,
                              CLOSEST_OBSTACLE_KEEPS_NEXT_HEADING,
                              SIDE_SONAR_ENABLED, SIDE_SONAR_TURN_MEASURE,
                              SIDE_SONAR_FALLBACK, REVERSE_INSTEAD_OF_180,
                              SONAR_PRELEG_MIN_TURN_DEG,
    MULTI_SENSOR_LINE_FIT_HEADING_CORRECTION_FEATURE,
    MULTI_SENSOR_LINE_FIT_HEADING_CORRECTION_EVERY_N_CELLS,
    LINE_FIT_MAX_START_OFF_AXIS_DEG, LINE_FIT_MIN_HEADING_DEG, LINE_FIT_GAIN,
    LINE_FIT_APPLY_LATERAL, LINE_FIT_APPLY_LONGITUDINAL, LINE_FIT_MIN_CORRECTION_M, ARRIVAL_LOG_ENABLED,
    PREPLANNED_LINE_FIT_HEADING_FIX,
    TURNING_IS_UNSAFE_FEATURE, TURNING_IS_UNSAFE_MAX_OFF_AXIS_DEG, TURNING_IS_UNSAFE_SIDE_CM,
    FAST_SKIP_RECENTER, FAST_MEASURE_AFTER_TURN_ONLY, FAST_MEASURE_BEFORE_TIGHT_TURN,
    SONAR_MAX_TURN_STEP_DEG)
from runner.camera_fix_constants import (CAMERA_FIX_AT_START, CAMERA_FIX_DEBUG_DUMP,
                                         CAMERA_FIX_ENABLED, CAMERA_FIX_ESCALATES,
                                         CAMERA_FIX_HOLD_TILT, CAMERA_FIX_MOVE_MODE,
                                         CAMERA_FIX_REVERIFY, CAMERA_FIX_YAW_GAIN,
                                         CAMERA_V2_AT_START, CAMERA_V2_ENABLED,
                                         CAMERA_V2_EVERY_N_CELLS,
                                         CAMERA_V2_MAX_NEXT_BEST_CELLS,
                                         CAMERA_SAFETY_ENABLED,
                                         CAMERA_V2_LOCK_ON_TURN,
                                         CAMERA_V2_SONAR_CHECK,
                                         CAMERA_V2_CHECK_MIN_SHIFT_M,
                                         CAMERA_V2_UNDONE_FRACTION,
                                         CAMERA_V2_DISTRUST_AFTER,
                                         CAMERA_V2_LOCK_TURN_DEG,
                                         CAMERA_SAFETY_FORCE_AFTER_CELLS)
from runner.arrival_log import ArrivalLog, _cm, _deg
from runner.correction_log import CorrectionLog
from runner import pose_measure as pm
from runner.pose_estimator import PoseEstimator
from runner.error_memory import ErrorMemory
from runner.motion_fit import fit_leg as motion_fit_leg
from runner.constants import ADAPTIVE_SENSOR_TRUST, IN_MOTION_SONAR_FIT, SONAR_CONE_MODEL
from runner.constants import IN_MOTION_SUSPECT_INFLATE
from runner.constants import (ERROR_MEMORY_APPLY, ERROR_MEMORY_ENABLED, ERROR_MEMORY_KEY,
                              ERROR_MEMORY_MIN_APPLY_DEG, ERROR_MEMORY_MIN_APPLY_M)
from runner.constants import (CORRECTION_LOG_ENABLED, FUSION_BLOCKED_INFLATE_M,
                              FUSION_CAMERA_SIGMA_M, FUSION_LINE_FIT_SIGMA_DEG,
                              FUSION_SIGMA_CAMERA_DEG, FUSION_SIGMA_CAMERA_M,
                              FUSION_SIGMA_FRONT_PER_M, FUSION_SIGMA_LINE_LAT_M,
                              FUSION_SIGMA_LINE_LONG_M, FUSION_SIGMA_LINE_TH_MIN_DEG,
                              FUSION_SIGMA_RANGE_FIX_M, FUSION_SIGMA_SWEEP_M,
                              FUSION_SLIP_INFLATE_M, POSE_FUSION_ADAPTIVE_CADENCE,
                              POSE_FUSION_ENABLED)
from runner.arrival_policy import MEASURE, START, VERIFY, plan_after_camera
from runner.camera_cells import (best_heading, find_camera_cell, heading_deg,
                                 path_headings)
from runner.camera_fix import CameraFix
from runner.camera_fix_v2 import ACCEPTED as V2_ACCEPTED
from runner.camera_fix_v2 import CORRECTED as V2_CORRECTED
from runner.camera_fix_v2 import CameraFixV2
from runner.camera_safety import INCONCLUSIVE as SAFETY_INCONCLUSIVE
from runner.camera_safety import SAFETY, CameraSafetyCheck
from runner.camera_setup import (build_view_geometries, hold_percents,
                                 load_camera_calibration)
from runner.center_move import CenterMove
from runner.closest_obstacle import (ClosestObstacleFix, better_side,
                                     find_next_best, side_refs, snap_to_axis)
from runner.leg import Leg, run_heading, straight_run_end
from runner.policy_arrows import arrow_shape, came_from, heading_dir, incoming_dirs
from runner.side_sonar import AFTER_CAMERA, PRE_LEG, SonarFix
from runner.decision_log import pose as fmt_pose, vlog
from runner.line_fit import (LineFitHeadingFix, preplanned_stops,
                             readiness as line_fit_readiness)
from runner.turn_clearance import turning_unsafe
from runner.clearance_nb import envelope_turn_hits, warmup as clearance_warmup
from runner.fast_mode import is_fast
from runner.sonar_service import SonarService
from runner.range_fix import RangeFix, is_trusted_reading, predict_range
from runner.recenter import Recenter
from runner.sweep import Sweep, plan_angles
from runner.wall_world import build_wall_world

_LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")


class LiveMazeRunner:
    """Two independent axes of state:

    `phase` -- has the operator confirmed the real kart's placement yet.
        "setup": no KartLink/mirror exist; picking start/goal only moves the
                 CoppeliaSim placement preview and updates the instructions.
        "live":  KartLink connected, odometry reset and anchored, telemetry
                 mirrored into both views every frame, path being driven.

    `state` -- only meaningful once `phase == "live"`: "running" (driving a
        leg or about to start the next one), "idle" (goal reached, waiting
        for a new one), "ready" (a new goal picked from idle: the route from
        the kart's cell is planned and shown, held until 'ok'), "blocked" (a
        leg came up short -- obstacle or stall) or "waiting" (no route to the
        goal through the live maze right now).

    The last two are holding patterns, NOT dead ends: the front sensor keeps
    writing the live maze while stopped, and both states re-run the planner on
    their own -- immediately when the live maze changes, and on a slow timer
    otherwise. Take a box off the floor and the kart sees the cell go clear,
    un-discovers it, finds a route and drives off without being told. `resume`
    is still there as the big hammer (forget EVERY discovery at once), but
    nothing waits for it anymore.
    """

    # Planner state, at class level for runners built without __init__ (the
    # tests do that); __init__ replaces `solver` per instance.
    # `_on_bfs_fallback`: the route on hand is BFS's because the RLSolver
    # looped computing it -- each cell boundary then retries RL from where the
    # kart is (once per cell + live-maze revision, `_rl_retry_key`).
    solver = staticmethod(solve_bfs)
    _on_bfs_fallback = False
    _rl_retry_key = None

    # Camera pose fix state, at class level for the same reason: a runner
    # built without __init__ runs with the camera off (camera_calib None).
    camera_fix = None
    center_move = None
    camera_calib = None
    camera_geoms = None
    camera_stream = None
    camera_source = "desligada"
    arrival_log = None
    _arrival = None
    _needs_start_fix = False
    last_camera_summary = ""
    camera_fixes_done = 0
    _cells_since_camera = 0
    _camera_next = None
    # Camera safety check (runner/camera_safety.py): the session, its last
    # summary, and how many times it started the full fix.
    safety_check = None
    last_safety_summary = ""
    safety_checks_done = 0
    safety_triggers = 0
    # Cells since the last camera v2 run that CORRECTED (None: never) -- an
    # inconclusive check forces the fix past CAMERA_SAFETY_FORCE_AFTER_CELLS.
    _cells_since_correction = None

    def __init__(self, sim, kart_base, motors, maze_path: str,
                view: MazeView, kart_view: KartView,
                cell_length: float, ws_url: str,
                turn_speed: float, drive_speed: float,
                video_url: str, command_url: str, 
                video_backend: str = "sim", wait_to_step: bool = False,
                solver=solve_bfs,
                camera_calib_path: Optional[str] = None,
                camera_fix_enabled: bool = True):
        self.sim         = sim
        self.kart_base   = kart_base
        self.motors      = motors
        self.maze_path   = maze_path
        self.view        = view
        self.kart_view   = kart_view
        self.hud         = HUDView()
        self.cell_length = cell_length
        self.ws_url      = ws_url
        self.turn_speed  = turn_speed
        self.drive_speed = drive_speed
        # Planner behind every route: solve_bfs, or an RLSolver (--rl). Both
        # take (view, start, goal) and return the cell list, [] if no route.
        self.solver      = solver
        # P: RL policy arrows over the maze (only with --rl).
        self.show_policy = False

        # Manual step gate: with `should_wait`, each leg is held at the cell
        # boundary until the operator calls release_step(). `_waiting_to_step`
        # is "parked at the gate right now" (a press is only honoured then, so
        # an early press cannot skip the next cell); `_step_released` is the
        # press itself, consumed by the leg it lets through.
        self.should_wait = wait_to_step
        self._waiting_to_step = False
        self._step_released = False

        # Video/pan-tilt mirror. Fully independent of the kart WS link (video
        # pulls straight over HTTP, and servo nudges fire-and-forget straight
        # over HTTP too -- see CameraMirror), so it works from the very start,
        # arrow keys and all, before ever typing 'ok'.
        self.camera = CameraMirror(sim, "/cam_base/joint", "/servos_link_struct/joint",
                                   video_url=video_url, command_url=command_url,
                                   video=video_backend)

        self.origin                      = None # Coppelia world origin, cell (0,0)
        self.maze_tag                    = None # for the {tag}_start/{tag}_goal markers
        self.link: Optional[KartLink]    = None
        self.mirror: Optional[SimMirror] = None
        self.odom_ref                    = None

        self.phase = "setup"
        self.state = "running"
        self.start_cell = view.start
        self.goal_cell = view.goal
        self.waypoint: Optional[Tuple[int, int]] = None   # pending re-route via
        self.replan_requested = False
        self._pending_reset_odom = False  # M1: deferred reset_odometry

        self.plan_path: List[Tuple[int, int]] = []
        self.plan_index = 0
        self.visited: List[Tuple[int, int]] = []
        self.leg: Optional[Leg] = None
        self.status = ""
        self._preview_heading             = 0.0
        self.last_world_pose              = None            # (x, y, theta), once live
        self.obstacles_found              = 0               # discovered by the distance sensor
        self._dist_seen_value             = None            # last front reading, and where the
        self._dist_seen_pose              = None            # kart was when it first read it
        self._last_slip                   = {}              # kart's slip sub-dict, for the HUD
        self.recenter: Optional[Recenter] = None            # physical recentring in flight
        self.sweep: Optional[Sweep]       = None            # angular sweep in flight
        # CLOSEST_OBSTACLE_AS_REFERENCE's replacement for the sweep, and the
        # side it turned to last (+1 = +90, -1 = -90, 0 = none yet) so the
        # next one turns the other way.
        self.side_ref: Optional[ClosestObstacleFix] = None
        self._last_side_turn = 0
        # NEXT_BEST_CLOSEST_AS_REFERENCE: a correction postponed to a cell
        # ahead, as (plan index, cell, side), and the leg length in force --
        # LEG_MAX_CELLS, except 1 while such a cell is still ahead.
        self._next_best: Optional[Tuple[int, Tuple[int, int], int]] = None
        self._leg_max_cells = LEG_MAX_CELLS
        self._leg_max_cells_saved = LEG_MAX_CELLS
        self._side_ref_scheduled = False
        # SIDE_SONAR_ENABLED: the side-sonar correction in flight, how many
        # corrected the pose, and its last summary for the HUD.
        self.side_sonar: Optional[SonarFix] = None
        self.side_sonar_done = 0
        self.last_side_sonar_summary = ""
        # REVERSE_INSTEAD_OF_180: the last leg was driven in reverse -- the
        # next one never is.
        self._last_leg_reversed = False
        # TURNING_IS_UNSAFE: (side, cm) while the kart is pressed against a
        # wall (legs straight, one cell); the side medians of the last sonar
        # measurement, valid while _sonar_fresh.
        self.turning_unsafe: Optional[Tuple[str, float]] = None
        self._side_cm: Optional[dict] = None
        # CAMERA_V2_SONAR_CHECK: the world shift the running camera fix has
        # applied, how many camera runs the sonars then undid, and whether
        # the camera fix is off for the rest of the run because of it.
        self._camera_world_shift = (0.0, 0.0)
        self._camera_undone = 0
        self._camera_distrusted = False
        # The sonars measured since the kart last moved or turned (a leg, the
        # turning fallback, the camera): no need to measure again before the
        # next leg unless it turns. And the leg (from, to) the pre-leg
        # measurement already ran for.
        self._sonar_fresh = False
        self._preleg_for = None
        # MULTI_SENSOR_LINE_FIT_HEADING_CORRECTION_FEATURE: the session in
        # flight, cells since the last one, the leg it was judged for, runs.
        self.line_fit: Optional[LineFitHeadingFix] = None
        self._cells_since_line_fit = 0
        # IN_MOTION_SINGLE_LINE_MAX_DEG: a single in-motion line claimed an
        # implausible heading -- the line fit is due to check it.
        self._heading_check_due = False
        self._line_fit_for = None
        self._line_fit_into = None     # PREPLANNED_LINE_FIT_HEADING_FIX: its cell
        self.line_fits_done = 0
        self.last_line_fit_summary = ""
        
        self._cells_since_sweep = 0     # cells, not legs -- see SWEEP_EVERY_N_LEGS
        # Camera pose fix v2 (CAMERA_V2_ENABLED): cells since the last one, and
        # the cell ahead it was postponed to, as (plan index, cell, heading) --
        # while that is set, a leg ends at that cell (runner/camera_cells.py).
        self._cells_since_camera = 0
        self._camera_next: Optional[Tuple[int, Tuple[int, int]]] = None
        self.sweeps_done = 0
        self.last_sweep_summary = ""

        # Camera pose fix (runner/camera_fix.py): the SMALL corrections, made
        # last at every boundary, after Recenter and after the sweep / closest
        # obstacle reference when one was due -- see _continue_arrival.
        self.video_url = video_url
        self.arrival_log = ArrivalLog(_LOG_DIR, enabled=ARRIVAL_LOG_ENABLED)
        self.correction_log = CorrectionLog(_LOG_DIR, enabled=CORRECTION_LOG_ENABLED)
        self.pose_estimator = None
        self.error_memory = (ErrorMemory(os.path.join(_LOG_DIR, "error_memory.json"),
                                         ERROR_MEMORY_KEY, apply=ERROR_MEMORY_APPLY)
                             if ERROR_MEMORY_ENABLED else None)
        if self.error_memory is not None and self.error_memory.loaded:
            print(f"[INFO] {self.error_memory.describe()}")
        self._leg_ext = 0.0
        if camera_fix_enabled and CAMERA_FIX_ENABLED:
            self.camera_calib, self.camera_source = load_camera_calibration(camera_calib_path)
            self.camera_geoms = build_view_geometries(self.camera_calib)
            print(f"[INFO] camera pose fix: calibracao {self.camera_source}")
        else:
            print("[INFO] camera pose fix desligado")

        # Obstacle confirmation (see _scan_obstacle). `_ahead_verdict` is the
        # running ((cell, blocked), since) a steady kart is accumulating about
        # the cell in front of it. `_suspect` is a cell a moving leg was
        # stopped short of, held until that verdict (or the timeout) settles
        # it; `_dismissed` holds suspects that did not confirm, so the leg
        # driven right after the hold does not stop for them again.
        self._ahead_verdict = None
        self._suspect: Optional[Tuple[int, int]] = None
        self._suspect_verdict: Optional[str] = None     # "blocked" | "clear"
        self._suspect_deadline: Optional[float] = None
        self._dismissed = set()

        # Live-maze bookkeeping for the self-retry loop. `_live_revision` ticks
        # on every discovery and every un-discovery; a holding state compares it
        # against the revision its last failed plan was computed from, so a real
        # change retries instantly while an unchanged maze only retries on the
        # timer.
        self._live_revision = 0
        self._planned_revision = -1
        self._retry_at = 0.0
        self._clear_looks = {}

        self._build_maze()

    # ---- maze (re)build ----------------------------------------------------
    def _build_maze(self):
        self.maze_tag = cop.get_maze_tag(self.maze_path)
        cop.remove_object(self.sim, self.maze_tag)
        _, origin = cop.render_maze(self.sim, self.maze_path,
                                    center=(0, 0, 0),
                                    cell_cube_size=self.cell_length,
                                    wall_color=CAIXA_COR)
        self.origin = origin
        # 1-D longitudinal pose correction, rebuilt with the maze because it
        # raycasts against this maze's walls and origin.
        self.range_fix = RangeFix(self.view, origin, self.cell_length)
        margin = 2 * self.cell_length
        cop.change_floor(self.sim,
                         (self.view.cols * self.cell_length + margin,
                          self.view.rows * self.cell_length + margin),
                         thickness=0.05)
        # The scene was just rebuilt straight from the .maze file, and the
        # discovered-obstacle boxes went out with the old tree (they hang off
        # the maze container). Put the live maze back to the file too, or the
        # two would disagree: BFS would keep routing around obstacles that no
        # longer exist in the scene. view's own clear, not the runner's --
        # the boxes are already gone, so there is nothing to remove.
        self.view.clear_obstacles()
        self.obstacles_found = 0
        self._forget_discoveries()
        self._replan_preview()

    def load_maze(self, maze_path: str) -> bool:
        if self.phase != "setup":
            print("[ERROR] so da pra trocar de maze antes do 'ok'")
            return False
        if not self.view.set_maze(maze_path):
            return False
        self.maze_path  = maze_path
        self.start_cell = self.view.start
        self.goal_cell  = self.view.goal
        self.waypoint   = None
        self._build_maze()
        return True

    # ---- setup phase ---------------------------------------------------
    def _replan_preview(self):
        """Setup-phase only: recompute where kart_base should sit and print
        the placement instructions for the operator."""
        self._on_bfs_fallback = False
        path = self._solve(self.start_cell, self.goal_cell)
        self.plan_path = path
        if not path:
            self._preview_heading = 0.0
            self.status = f"[WARN] sem caminho entre {self.start_cell} e {self.goal_cell}"
            print(self.status)
            return

        heading_deg = heading_between(path[0], path[1]) if len(path) > 1 else 0.0
        self._preview_heading = heading_deg
        x, y, _ = cop.cell_to_world(self.origin, self.cell_length, path[0])
        # set_planar_pose centers kart_base on (x, y) using its own bounding
        # box; KART_CENTER_OFFSET_LOCAL is a hand-tunable fudge on top of that
        # (see Coppelia/helpers/kart_center_offset.py) -- keep it in sync with
        # the SimMirror(...) call in confirm_ok() below, or the initial
        # placement and the ongoing tracking will disagree.
        cop.set_planar_pose(self.sim, self.kart_base, x, y,
                            grid_heading_to_world_theta(heading_deg),
                            center_offset_local=cop.KART_CENTER_OFFSET_LOCAL)

        label = GRID_HEADING_LABEL.get(heading_deg, f"{heading_deg:.0f} deg")
        self.status = (f"Posicione o kart REAL na celula {path[0]}, apontando {label}. "
                       f"Digite 'ok' quando estiver pronto.")
        print(f"[INFO] {self.status}")

    def confirm_ok(self):
        if self.phase == "live":
            self._confirm_ready()
            return
        if not self.plan_path:
            print("[ERROR] sem caminho -- ajuste start/goal antes do 'ok'")
            return
        print(f"[INFO] conectando no kart ({self.ws_url}) ...")
        self.link = KartLink(self.ws_url, teleop=False)
        self.link.on_command = self._log_command
        # FAST_MODE's background sonar sampling: always running once connected
        # (cheap), read only while the mode is on; kernels compiled meanwhile.
        if getattr(self, "sonar_service", None) is not None:
            self.sonar_service.stop()
        self.sonar_service = SonarService(self.link).start()
        clearance_warmup()
        self.link.reset_odometry()
        self.odom_ref = None
        self._pending_reset_odom = False
        # Uncertainty of the belief (runner/pose_estimator.py): fresh at every
        # connect, as the anchor is.
        mem = getattr(self, "error_memory", None)
        self.pose_estimator = PoseEstimator(
            adaptive=ADAPTIVE_SENSOR_TRUST and POSE_FUSION_ENABLED,
            trust=mem.trust if mem is not None else None)
        self._slip_was = False
        self.mirror = SimMirror(self.sim, self.kart_base, self.motors, TiredWheel(),
                               center_offset_local=cop.KART_CENTER_OFFSET_LOCAL)
        self.phase = "live"
        self.state = "running"
        self.plan_index = 0
        self.visited = [self.plan_path[0]]
        self.leg = None
        self.status = "aguardando telemetria..."
        if self.camera_calib is not None:
            # A Python-side frame source for the pose fix. The mirror's own
            # stream is reused when it is one; the "sim" backend decodes inside
            # CoppeliaSim, so the frames never reach this process.
            own = getattr(self.camera, "_stream", None)
            self.camera_stream = own if isinstance(own, MjpegCamera) else MjpegCamera(self.video_url)
            self._needs_start_fix = CAMERA_FIX_AT_START
            if CAMERA_FIX_HOLD_TILT:
                self.camera.set_percents(*hold_percents(self.camera_calib))

    # ---- start/goal, valid in both phases ----------------------------------
    @staticmethod
    def _log_command(msg: dict) -> None:
        kind = msg.get("type", "?")
        args = ", ".join(f"{k}={v:+.3f}" if isinstance(v, float) else f"{k}={v}"
                         for k, v in msg.items() if k != "type")
        vlog("kart", f"-> {kind}({args})")

    def _move_marker(self, name: str, cell):
        """render_maze() only draws the {tag}_start/{tag}_goal boxes once,
        from the .maze file's baked-in start/goal -- this is what keeps them
        following the operator's own choice instead of going stale."""
        cop.move_maze_marker(self.sim, self.maze_tag, name, self.origin,
                             self.cell_length, cell)

    def set_start(self, cell) -> bool:
        if self._parked_at_goal():
            # The start can only be where the kart already is, so any pick
            # made here is the next goal.
            return self._pick_next_goal(cell)
        if self.view.is_wall(cell) or cell == self.goal_cell:
            return False
        self._move_marker("start", cell)
        if self.phase == "setup":
            self.start_cell = cell
            self.view.set_start_goal(self.start_cell, self.goal_cell)
            self._replan_preview()
        else:
            self.waypoint = cell
            self.replan_requested = True
            self.state = "running"
        return True

    def set_goal(self, cell) -> bool:
        if self._parked_at_goal():
            return self._pick_next_goal(cell)
        if self.view.is_wall(cell) or cell == self.start_cell:
            return False
        self._move_marker("goal", cell)
        self.goal_cell = cell
        if self.phase == "setup":
            self.view.set_start_goal(self.start_cell, self.goal_cell)
            self._replan_preview()
        else:
            self.replan_requested = True
            self.state = "running"
        return True

    # ---- next goal, once the kart has reached the current one ---------------
    def _parked_at_goal(self) -> bool:
        return self.phase == "live" and self.state in ("idle", "ready")

    def _pick_next_goal(self, cell) -> bool:
        """The kart is parked on the goal it reached (or already holding a
        route to a new one): the cell it is actually in becomes the start and
        `cell` the goal, in both views. The route is planned and shown right
        away, but nothing moves until the operator confirms it with 'ok'."""
        start = self._nearest_cell(*self.last_world_pose[:2])
        if self.view.is_wall(cell) or cell == start:
            return False
        self.start_cell = start
        self.goal_cell  = cell
        self.waypoint   = None
        self.view.set_start_goal(start, cell)
        self._move_marker("start", start)
        self._move_marker("goal", cell)
        self._plan_ready()
        return True

    def _plan_ready(self):
        """Plan start_cell -> goal_cell through the live maze and hold it as
        "ready". Re-run by step() whenever the sensor changes the live maze
        while the kart waits, so the route on display is the one 'ok' drives."""
        self._cancel_next_best("novo goal")
        self._cancel_camera_next("novo goal")
        self._on_bfs_fallback = False
        path = self._solve(self.start_cell, self.goal_cell)
        self.plan_path  = path
        self.plan_index = 0
        self.visited    = [self.start_cell]
        self.replan_requested  = False
        self._planned_revision = self._live_revision
        self.state = "ready"
        if not path:
            self.status = (f"[WARN] sem caminho entre {self.start_cell} e "
                           f"{self.goal_cell} -- escolha outro goal")
            print(self.status)
            return
        self.status = (f"Novo caminho {self.start_cell} -> {self.goal_cell} "
                       f"({len(path) - 1} celula(s)). Digite 'ok' para seguir.")
        print(f"[INFO] {self.status}")

    def _confirm_ready(self):
        if self.state != "ready":
            return
        if not self.plan_path:
            print("[ERROR] sem caminho -- escolha outro goal antes do 'ok'")
            return
        self.state  = "running"
        self.status = f"{self.start_cell} -> {self.goal_cell}"

    def resume(self):
        """Forget EVERY discovery at once and replan from wherever the kart
        actually stopped. The runner already un-discovers cells by itself as
        the sensor sees them go clear, so this is no longer needed to get
        moving again -- it is the manual override for when the operator knows
        the whole live maze is stale (things moved somewhere the kart is not
        looking) and would rather re-learn it from scratch than wait. Anything
        still physically in the way is re-discovered on the next approach."""
        if self.phase != "live":
            return
        self.clear_obstacles()
        self.replan_requested = True
        self.state = "running"

    def release_step(self) -> bool:
        """Let the leg parked at the step gate go. Only counts while actually
        parked there -- returns False (and does nothing) otherwise."""
        if not self._waiting_to_step:
            return False
        self._step_released   = True
        self._waiting_to_step = False
        return True

    def clear_obstacles(self):
        """Live maze back to the original, in BOTH views: the discovered-cell
        boxes come out of the Coppelia scene and MazeView restores its grid
        from the pristine copy it snapshotted at load."""
        for (r, c) in self.view.obstacles:
            self._remove_obstacle_box((r, c))
        self.view.clear_obstacles()
        self.obstacles_found = 0
        self._forget_discoveries()

    def _forget_discoveries(self):
        """Drop the per-cell evidence the live maze was built from and mark it
        as changed, so any holding state re-plans against what is there now."""
        self._clear_looks = {}
        self._live_revision += 1

    def _remove_obstacle_box(self, cell):
        for_name = f"{self.maze_tag}_obs_{cell[0]}_{cell[1]}"
        try:
            cop.remove_object(self.sim, for_name)
        except Exception:                           # noqa: BLE001
            pass                                    # already gone -- fine

    # ---- camera (pan/tilt), valid in both phases ---------------------------
    def nudge(self, d_pan_deg: float, d_tilt_deg: float):
        """Move the sim pan/tilt joints by a relative amount (degrees); picked
        up next `step()` and pushed to the real servos too, so the real kart's
        camera shadows whatever the sim joints are set to."""
        if self.camera_fix is not None or self.safety_check is not None:
            return                  # the pose fix owns the head right now
        self.camera.nudge(d_pan_deg, d_tilt_deg)

    def look_forward(self):
        """Re-center the camera (sim + real) to its calibrated home pose --
        at the pose the safety check looks from (camera_setup.hold_percents)
        instead of the level one while a run
        holds it."""
        if self.camera_fix is not None or self.safety_check is not None:
            return
        if (self.phase == "live" and self.camera_calib is not None
                and CAMERA_FIX_HOLD_TILT):
            self.camera.set_percents(*hold_percents(self.camera_calib))
            return
        self.camera.look_forward()

    # ---- live phase ------------------------------------------------------
    def _nearest_cell(self, wx, wy) -> Tuple[int, int]:
        rf, cf = cop.world_to_cell(self.origin, self.cell_length, wx, wy)
        r = max(0, min(self.view.rows - 1, round(rf)))
        c = max(0, min(self.view.cols - 1, round(cf)))
        return (r, c)

    def _solve(self, start, goal):
        """self.solver, noting when an RLSolver looped and handed back BFS's
        route instead (solve_bfs itself has no `fell_back`)."""
        path = self.solver(self.view, start, goal)
        if getattr(self.solver, "fell_back", False):
            self._on_bfs_fallback = True
        return path

    def _rl_recovered(self, current_cell) -> bool:
        """On a BFS fallback route, whether the RL agent now reaches the goal
        from `current_cell` without looping -- a goal-conditioned policy that
        loops from one cell can be fine from the next. Only asks for the
        replan; _replan_live() builds the RL route the usual way. Tried once
        per cell and live-maze revision: the policy is deterministic, and the
        boundary is re-entered every frame while the step gate holds."""
        if (not self._on_bfs_fallback or self.waypoint is not None
                or current_cell == self.goal_cell):
            return False
        key = (current_cell, self.goal_cell, self._live_revision)
        if key == self._rl_retry_key:
            return False
        self._rl_retry_key = key
        if not self.solver.rollout(self.view, current_cell, self.goal_cell,
                                   verbose=False):
            return False
        print(f"[RL] sem loop a partir de {current_cell} -- voltando ao RL")
        return True

    def _replan_live(self, current_cell):
        vlog("plano", f"replanejando a partir de {current_cell} (estado {self.state}, "
                      f"pedido={self.replan_requested}, obstaculos {sorted(self.view.obstacles)})")
        # A postponed side reference names a plan index; a new plan makes it
        # meaningless. The next boundary looks again on the new path.
        self._cancel_next_best("replanejado")
        self._cancel_camera_next("replanejado")
        self._on_bfs_fallback = False
        if self.waypoint is not None:
            via, self.waypoint = self.waypoint, None
            leg1 = self._solve(current_cell, via)
            leg2 = self._solve(via, self.goal_cell) if leg1 else []
            path = (leg1 + leg2[1:]) if (leg1 and leg2) else []
        else:
            path = self._solve(current_cell, self.goal_cell)

        self.replan_requested = False
        self._planned_revision = self._live_revision
        
        if not path:
            # Not a dead end: _reconsider_live() keeps re-running this, so the
            # moment the live maze opens up -- something taken off the floor,
            # a cell un-discovered -- the run continues on its own.
            if self.view.obstacles:
                self.status = (f"[ESPERANDO] sem caminho a partir de {current_cell} "
                               f"({len(self.view.obstacles)} obstaculo(s) detectado(s)). "
                               f"Libere o caminho -- eu sigo sozinho.")
            else:
                self.status = (f"[ESPERANDO] sem caminho a partir de {current_cell}. "
                               f"Escolha outro start/goal.")
                
            if self.state != "waiting":
                print(self.status)      # once per entry, not once per retry
                
            self.plan_path = [current_cell]
            self.plan_index = 0
            self.state = "waiting"
            
            return
        
        if self.state in ("blocked", "waiting"):
            print(f"[INFO] caminho reaberto a partir de {current_cell} -- seguindo")
        vlog("plano", f"novo caminho: {' '.join(str(c) for c in path)}")
        
        self.plan_path = path
        self.plan_index = 0
        self.state = "running"

    def step(self, dt: float):
        # Camera mirroring runs in both phases -- it doesn't need the KartLink
        # at all (servo nudges fire straight over HTTP, see CameraMirror).
        self.camera.apply()
        self.camera.push_frame()

        if self.phase != "live" or self.link is None:
            return
        
        pose, wheel = self.link.latest()
        
        if pose is None:
            return
        if self.odom_ref is None:
            self.odom_ref = pose

        wx, wy, wth = self.mirror.world_pose(pose, self.odom_ref)
        
        self.mirror.apply_world_pose(wx, wy, wth)
        self.mirror.spin_wheels(wheel[0], wheel[1], dt)
        self.last_world_pose = (wx, wy, wth)
        self._update_kart_view(wx, wy, wth)

        drive_tel = self.link.drive_telemetry()
        # Cached for the HUD, and consulted by both the obstacle scan and the
        # range fix. Empty against a kart whose server predates the detector.
        self._last_slip = drive_tel.get("slip") or {}
        # M2: detect gyro disconnection — when the MPU6050 drops, the kart
        # falls back to encoder-only heading, which drifts and degrades every
        # correction that assumes a ground-truth heading (range_fix, line_fit).
        gyro_source = (drive_tel.get("gyro") or {}).get("source")
        if gyro_source == "encoder" and self.state == "running":
            self._note_big("giroscopio", 0.0)
            print("[AVISO] giroscopio desconectado: fonte=encoder (sem MPU6050)")
        # M3: structured guard log — track trip/release transitions with
        # duration and reported distance for false-alarm visibility.
        guard_now = bool(drive_tel.get("guard_blocked"))
        guard_was = getattr(self, "_guard_was", False)
        if guard_now and not guard_was:
            self._guard_trip_at = time.monotonic()
        elif guard_was and not guard_now:
            dt = time.monotonic() - getattr(self, "_guard_trip_at", 0.0)
            if dt > 0.0:
                dist = drive_tel.get("front_distance_cm", "?")
                print(f"[guard] liberado apos {dt:.1f}s, dist={dist} cm")
        self._guard_was = guard_now
        # M1: deferred reset_odometry — only when the kart is stopped (no
        # active goal) so the drive controller isn't mid-goto with stale
        # targets. Zeroing while active would make remaining distance
        # explode (the kart suddenly thinks it's at (0,0,0)).
        if getattr(self, "_pending_reset_odom", False) and not drive_tel.get("goal_active"):
            self.link.reset_odometry()
            self.odom_ref = None
            self._pending_reset_odom = False
        est = getattr(self, "pose_estimator", None)
        if est is not None:
            motion = est.predict((wx, wy, wth), time.monotonic())
            mem = getattr(self, "error_memory", None)
            if motion is not None and mem is not None:
                mem.note_motion(*motion)
            slipping = bool(self._last_slip.get("slipping"))
            if slipping and not getattr(self, "_slip_was", False):
                est.inflate(FUSION_SLIP_INFLATE_M)
            # M5: track slip events for odometry distrust — each slip event
            # means the kart's dead-reckoning accumulated unknown error. When
            # a slip ends with a higher event count than last seen, the
            # estimator's uncertainty is inflated further and the runner
            # schedules a recenter at the next safe moment.
            slip_events = self._last_slip.get("events", 0)
            slip_events_was = getattr(self, "_slip_events_was", 0)
            if not slipping and self._slip_was and slip_events > slip_events_was:
                extra = min(slip_events - slip_events_was, 5)
                est.inflate(FUSION_SLIP_INFLATE_M * extra)
            self._slip_events_was = slip_events
            self._slip_was = slipping
        # Nothing commanded AND the wheels actually stopped: the only state in
        # which a reading is allowed to block a cell (see _scan_obstacle).
        steady = (not drive_tel.get("goal_active")
                  and max(abs(wheel[0]), abs(wheel[1])) < OBSTACLE_STEADY_SPEED_MPS)
        # Runs even while blocked/waiting -- a stopped run is exactly when you
        # most want to learn what is actually in the way, and (now) when it
        # stops being in the way.
        self._scan_obstacle(drive_tel, wx, wy, wth, steady)

        # A manual `camfix` is a measurement only, so it runs in any state.
        if self.camera_fix is not None and self.camera_fix.purpose == "manual":
            self._poll_camera_fix(drive_tel, pose, wx, wy, wth)
            return

        if self.state in ("blocked", "waiting"):
            self._reconsider_live(wx, wy)
        elif self.state == "ready" and self._live_revision != self._planned_revision:
            # The sensor changed the live maze under the route on display.
            self._plan_ready()
        if self.state != "running":
            return
        
        self._advance(drive_tel, wx, wy, wth, odom=pose)

    def _reconsider_live(self, wx, wy):
        now = time.monotonic()
        if self._live_revision == self._planned_revision and now < self._retry_at:
            return
        self._retry_at = now + LIVE_RETRY_INTERVAL_S
        self._replan_live(self._nearest_cell(wx, wy))

    def _obstacle_scaned_is_valid(self,wx,wy,wth,cell) -> bool:
        """Gate a projected hit before it is allowed to block a cell.

        Every check here distrusts the PROJECTION, not the reading: the pose
        drifts, and a hit that lands somewhere the sensor could not have seen
        from means the pose was wrong -- not that the maze changed.

        Order matters. mark_obstacle() mutates the live maze, so it has to be
        the last thing that runs; anything checked after it would already have
        blocked the cell it was meant to reject."""
        # Cells lay in the maze
        if not self.view.in_bounds(cell):
            return False

        origin = self._nearest_cell(wx, wy)
        # Cell is not the one the kart is in, nor the current kart goal
        if cell == origin or cell == self.goal_cell:
            return False

        # Origin Cell is an blocked wall
        if self.view.is_wall(origin):
            return False

        # A ray from the Origin center to the Cell center must not cross an
        # already Blocked/Wall Cell
        if not self._has_line_of_sight(origin, cell):
            return False

        # Cell already a wall, or already discovered
        return self.view.mark_obstacle(cell)

    def _has_line_of_sight(self, src, dst) -> bool:
        """Walk the straight line between two cell centers and report whether
        it reaches `dst` without crossing a cell already known solid. The two
        endpoints are skipped -- they are what the line connects, not things
        standing in the way of it."""
        dr = dst[0] - src[0]
        dc = dst[1] - src[1]
        # ~20 samples per cell crossed: fine enough to catch any cell the line
        # genuinely passes through, coarse enough to ignore corner grazes that
        # clip a wall by a hair on a diagonal.
        steps = max(1, int(math.hypot(dr, dc) * 20))
        for i in range(1, steps):
            t = i / steps
            mid = (round(src[0] + dr * t), round(src[1] + dc * t))
            if mid == src or mid == dst:
                continue
            if self.view.is_wall(mid):
                return False
        return True

    def _scan_obstacle(self, drive_tel, wx, wy, wth, steady):
        """Front distance sensor <-> LIVE maze, in BOTH directions.

        Runs every frame, moving or not. A reading says three things:

        * Everything the beam passed THROUGH is empty -- it would have stopped
          earlier otherwise -- so any cell in that span previously discovered
          blocked gets un-discovered (`_carve_free`). Live, at any time: that
          is what lets a run resume by itself once a box is taken off the
          floor, without anybody typing 'resume'.
        * While a leg is driving, a hit on a cell that leg is about to enter
          makes it a SUSPECT, and the kart is stopped short of it, in the cell
          before (`_check_suspect`). Nothing is marked yet.
        * A STEADY kart, facing a grid axis, gets to judge the ONE cell right
          in front of it: blocked if the hit lands there, clear if the beam
          went past it (`_judge_ahead`). That is the only place a cell is ever
          marked.

        Why not mark wherever the beam lands, as this used to: a hit two cells
        out, from a moving kart, is projected through a pose that is still
        integrating the move, along a heading that may be mid-turn -- one
        frame of that is enough to block a corridor that is open. A steady
        kart one cell away has neither problem, and a wrong verdict there
        would need the obstacle to be somewhere the beam physically cannot
        miss.

        The hit is projected rather than blindly blamed on the next cell: it
        comes from the sensor, which sits SENSOR_FORWARD_OFFSET_M ahead of the
        tracked center, so adding that back and walking the measured distance
        along the current heading lands on whichever cell the obstacle is
        really in. The cell it is BLAMED on is taken OBSTACLE_HIT_DEPTH_M
        further on (the reading is the near face; see constants.py).

        The .maze file's own copy is never touched in either direction (see
        MazeView's original-vs-live split), so the original stays the reference
        for what was there to begin with -- and a wall that came from the file
        is never something a reading gets to erase.

        Suspended while the kart reports slipping. The reading itself is fine
        -- the ultrasonic does not care what the wheels are doing -- but the
        POSE it gets projected through was integrated from those slipping
        wheels, so the hit lands in the wrong cell."""
        if self._last_slip.get("slipping"):
            self._ahead_verdict = None
            return
        dist_cm = drive_tel.get("front_distance_cm")
        try:
            dist_cm = float(dist_cm)
        except (TypeError, ValueError):
            dist_cm = None
        if dist_cm is None or dist_cm <= 0.0:
            # No measurement is not "clear": the verdict has to be built from
            # readings, so a gap in them starts it over.
            self._ahead_verdict = None
            return

        # Frozen readings gate everything: a stuck sensor must not be allowed
        # to erase obstacles any more than it is allowed to invent them.
        if dist_cm == self._dist_seen_value and self._dist_seen_pose is not None:
            px, py = self._dist_seen_pose
            if math.hypot(wx - px, wy - py) > SENSOR_FROZEN_TRAVEL_M:
                self._ahead_verdict = None
                return
        else:
            self._dist_seen_value = dist_cm
            self._dist_seen_pose = (wx, wy)

        if dist_cm > OBSTACLE_DISTANCE_CM:
            # Nothing within range, so the whole span out to the range limit is
            # empty. Past that the reading is not a measurement of anything in
            # particular, just "far", so it carves nothing.
            self._carve_free(wx, wy, wth,
                             SENSOR_FORWARD_OFFSET_M + OBSTACLE_DISTANCE_CM / 100.0,
                             hit_cell=None)
            self._judge_ahead(None, steady, wx, wy, wth, dist_cm)
            return

        reach = SENSOR_FORWARD_OFFSET_M + dist_cm / 100.0
        # Carve against the face itself, not the deeper blamed cell: a face
        # projected just short of a boundary may be the next cell's obstacle,
        # and carving that cell free on it would erase what is really there.
        self._carve_free(wx, wy, wth, reach,
                         hit_cell=self._project(wx, wy, wth, reach))

        cell = self._project(wx, wy, wth, reach + OBSTACLE_HIT_DEPTH_M)
        self._check_suspect(cell, wx, wy, wth)
        self._judge_ahead(cell, steady, wx, wy, wth, dist_cm)

    def _project(self, wx, wy, wth, reach) -> Tuple[int, int]:
        """The cell `reach` metres ahead of the kart's center, along wth."""
        rf, cf = cop.world_to_cell(self.origin, self.cell_length,
                                   wx + math.cos(wth) * reach,
                                   wy + math.sin(wth) * reach)
        return (round(rf), round(cf))

    def _cell_ahead(self, wx, wy, wth) -> Optional[Tuple[int, int]]:
        """The neighbour of the kart's cell that it is facing, or None when
        the heading is not within OBSTACLE_ALIGN_TOLERANCE_DEG of a grid axis
        (then it is not facing any one cell)."""
        heading = world_theta_to_grid_heading(wth)
        axis = (round(heading / 90.0) * 90.0) % 360.0
        if abs((heading - axis + 180.0) % 360.0 - 180.0) > OBSTACLE_ALIGN_TOLERANCE_DEG:
            return None
        r, c = self._nearest_cell(wx, wy)
        for dr, dc, grid_heading in DIRECTIONS:
            if grid_heading == axis:
                return (r + dr, c + dc)
        return None

    def _judge_ahead(self, cell, steady, wx, wy, wth, dist_cm):
        """The only place a reading BLOCKS a cell: the kart is steady in
        (r, c), facing a grid axis, and the hit lands in the very next cell
        along it. `cell` is the blamed cell of this reading, or None when
        nothing was in range.

        The verdict -- that cell blocked, or that cell clear because the beam
        went past it -- has to hold for OBSTACLE_CONFIRM_S of continuous
        steadiness before anything acts on it. Blocked marks it; either way
        it settles a pending suspect for that cell (see _hold_for_suspect)."""
        ahead = self._cell_ahead(wx, wy, wth) if steady else None
        if ahead is None or not self.view.in_bounds(ahead):
            self._ahead_verdict = None
            return
        if cell == ahead:
            blocked = True
        elif cell is None or cell != self._nearest_cell(wx, wy):
            blocked = False
        else:
            # Hit inside the kart's own cell: too close to say anything about
            # the next one.
            self._ahead_verdict = None
            return

        now = time.monotonic()
        verdict = (ahead, blocked)
        if self._ahead_verdict is None or self._ahead_verdict[0] != verdict:
            self._ahead_verdict = (verdict, now)
            return
        if now - self._ahead_verdict[1] < OBSTACLE_CONFIRM_S:
            return

        if blocked:
            self._discover(ahead, wx, wy, wth, dist_cm)
        if ahead == self._suspect and self._suspect_verdict is None:
            self._suspect_verdict = "blocked" if blocked else "clear"

    def _discover(self, cell, wx, wy, wth, dist_cm):
        """Block `cell` in the live maze and the Coppelia scene, once."""
        if not self._obstacle_scaned_is_valid(wx, wy, wth, cell):
            return

        self._live_revision += 1
        self.obstacles_found = len(self.view.obstacles)
        self._clear_looks.pop(cell, None)
        print(f"[WARN] obstaculo detectado em {cell} ({dist_cm:.0f} cm) -- "
              f"maze ao vivo atualizado")
        try:
            cop.add_maze_obstacle(self.sim, self.maze_tag, self.origin,
                                  self.cell_length, cell)
        except Exception as e:                      # noqa: BLE001
            print(f"[WARN] nao deu pra desenhar o obstaculo no Coppelia ({e})")

        if cell in self.plan_path:
            self.replan_requested = True

    # ---- suspects: stop short, then let the steady check decide ------------
    def _check_suspect(self, cell, wx, wy, wth):
        """A hit on a cell the running leg is about to enter: stop the kart
        in the cell before it, so the steady check can look at it from there.

        Only once the kart is on the run's heading. While it is still turning
        onto it the beam sweeps across cells at an angle, and a hit there says
        nothing about the corridor the kart is going to drive."""
        leg = self.leg
        if leg is None or self._suspect is not None or cell in self._dismissed:
            return
        if abs(math.degrees(wrap(wth - leg.target_theta))) > OBSTACLE_ALIGN_TOLERANCE_DEG:
            return
        first = self.plan_index + 1
        route = self.plan_path[first:first + leg.n_cells]
        if cell not in route:
            return
        origin = self._nearest_cell(wx, wy)
        # Same gates as marking (_obstacle_scaned_is_valid), minus the mark.
        if (cell == origin or cell == self.goal_cell or self.view.is_wall(cell)
                or not self._has_line_of_sight(origin, cell)):
            return
        self._stop_short_of(cell, first + route.index(cell) - 1, wx, wy)

    def _stop_short_of(self, suspect, approach_index, wx, wy):
        """End the running leg on plan_path[approach_index], the cell right
        before `suspect`.

        Still behind that cell: the leg is cut short in flight and the kart
        drives on to its centre (Leg.retarget) -- one smooth stop, facing the
        suspect, already where the steady check needs it. Already inside it:
        stop right there, since aiming a goto at a centre the kart has passed
        would turn it around to reach it."""
        approach = self.plan_path[approach_index]
        self._suspect = suspect
        self._suspect_verdict = None
        self._suspect_deadline = None

        if (approach_index > self.plan_index
                and self._nearest_cell(wx, wy) != approach):
            target_world, odom_target = self._leg_target(approach)
            self.leg.retarget(self.link, approach, wx, wy,
                              target_world=target_world, odom_target=odom_target)
            self.status = f"{self.leg.from_cell} -> {approach} (suspeita em {suspect})"
            print(f"[WARN] possivel obstaculo em {suspect} -- parando antes, em {approach}")
            return

        self.link.halt()
        self._advance_plan(approach_index - self.plan_index)
        self.leg = None
        print(f"[WARN] possivel obstaculo em {suspect} -- parando em {approach}")

    def _hold_for_suspect(self) -> bool:
        """Keep the kart parked until the steady check settles the suspect.
        True once it is settled (or timed out) and the run may go on."""
        now = time.monotonic()
        if self._suspect_deadline is None:
            self._suspect_deadline = now + OBSTACLE_SUSPECT_TIMEOUT_S
        verdict = self._suspect_verdict
        if verdict is None and now < self._suspect_deadline:
            self.status = f"parado: confirmando possivel obstaculo em {self._suspect}"
            return False

        cell, self._suspect = self._suspect, None
        if verdict == "blocked" and self.view.is_wall(cell):
            # _discover already logged it and asked for the replan.
            return True
        # Not confirmed: drive on, and do not stop for it again on the way.
        self._dismissed.add(cell)
        why = "livre" if verdict == "clear" else "sem leitura conclusiva"
        print(f"[INFO] {cell}: {why} -- seguindo")
        return True

    def _advance_plan(self, cells):
        """The kart is now `cells` further along plan_path."""
        first = self.plan_index + 1
        self.visited.extend(self.plan_path[first:first + cells])
        self.plan_index += cells
        self._cells_since_sweep += cells
        self._cells_since_line_fit += cells
        self._cells_since_camera += cells
        if self._cells_since_correction is not None:
            self._cells_since_correction += cells

    def _carve_free(self, wx, wy, wth, length, hit_cell):
        """Un-discover the cells this reading just proved empty.

        Walks outward from the kart along its heading, stopping at `hit_cell`
        (where the beam STOPPED -- the opposite of empty) and at the first cell
        the .maze file itself walls off, since nothing beyond that was measured.

        A cell must read clear SENSOR_CLEAR_CONFIRMATIONS frames in a row before
        it is actually dropped. Pose drift makes the projected ray wander by a
        cell now and then, and one stray frame must not unblock something real
        -- while an obstacle that is genuinely gone reads clear on every frame
        and clears the bar in a fraction of a second."""
        crossed = set()
        for cell in self._cells_along(wx, wy, wth, length):
            if cell == hit_cell or self.view.is_original_wall(cell):
                break
            crossed.add(cell)
            if cell not in self.view.obstacles:
                continue
            looks = self._clear_looks.get(cell, 0) + 1
            self._clear_looks[cell] = looks
            if looks >= SENSOR_CLEAR_CONFIRMATIONS:
                self._unmark_obstacle(cell)

        # The streak has to be consecutive to mean anything, so a cell the beam
        # is no longer crossing starts over instead of banking progress from
        # the last time the kart happened to be pointed at it.
        for cell in list(self._clear_looks):
            if cell not in crossed:
                del self._clear_looks[cell]

    def _cells_along(self, wx, wy, wth, length):
        """The cells a beam of `length` crosses, in order, kart outward."""
        cx, cy = math.cos(wth), math.sin(wth)
        steps = max(1, int(length / (self.cell_length * 0.25)))
        out = []
        for i in range(steps + 1):
            t = length * i / steps
            rf, cf = cop.world_to_cell(self.origin, self.cell_length,
                                       wx + cx * t, wy + cy * t)
            cell = (round(rf), round(cf))
            if not out or out[-1] != cell:
                out.append(cell)
        return out

    def _unmark_obstacle(self, cell):
        """Drop one discovery from the live maze and the Coppelia scene."""
        if not self.view.clear_obstacle(cell):
            return
        self._clear_looks.pop(cell, None)
        self._live_revision += 1
        self.obstacles_found = len(self.view.obstacles)
        self._remove_obstacle_box(cell)
        print(f"[INFO] {cell} livre de novo -- maze ao vivo atualizado")

    def _start_recenter(self, wx, wy, wth):
        """Begin a physical recentring session at a cell boundary.

        The pose is passed in because the session FREEZES its target range from
        it -- a target recomputed from the moving belief would retreat exactly
        as fast as the kart advanced. See runner/recenter.py.
        """
        vlog("chegada", f"em {self._nearest_cell(wx, wy)}, crenca {fmt_pose(wx, wy, wth)} "
                        f"-- recentragem (sonar da frente)")
        self.recenter = Recenter(self.range_fix, self.link, wx, wy, wth)

    def _poll_recenter(self, drive_tel, wx, wy, wth):
        """Drive the session forward one frame.

        On success the kart now sits where the belief already said it was, so
        nothing further is needed -- the two were reconciled by moving the kart
        rather than by editing the pose.

        On "giveup" the kart could not be moved there, so the estimated anchor
        correction is applied instead. That fallback matters: a kart that
        physically cannot close the gap (wheels against a wall, a surface it
        cannot grip) would otherwise keep both a wrong pose AND a wrong
        position. Moving the belief is always available, even when moving the
        kart is not.
        """
        outcome = self.recenter.poll(drive_tel)
        if outcome == "pending":
            self.status = f"recentrando: {self.recenter.status}"
            return

        summary = self.recenter.summary()
        vlog("chegada", f"recentragem: {outcome} -- {summary}")
        if outcome == "giveup":
            print(f"[WARN] recentragem: {summary} -- corrigindo so a crenca")
            self._apply_range_fix(drive_tel, wx, wy, wth)
        elif self.recenter.moved():
            print(f"[INFO] recentragem: {summary}")

        if self._arrival is not None:
            self._arrival["recenter"] = (self.recenter.first_error_m,
                                         self.recenter.last_error_m,
                                         self.recenter.attempts)
        self.recenter = None
        # Longitudinal axis is now as good as the sensor can make it, so hand
        # over to the lateral one: the side sonars, or (without them, or as
        # their fallback) the sweep / closest obstacle reference. Chained here
        # rather than in `_advance` so it only runs at a boundary that
        # actually completed its recentring, never mid-leg.
        self._start_lateral(wx, wy, wth)

    # ---- side sonars (runner/side_sonar.py) ----------------------------------
    def _start_lateral(self, wx, wy, wth):
        """The lateral correction of this boundary: all the sonars when on
        (no turn; the turning reference only as their fallback, see
        _poll_side_sonar), else the sweep / closest obstacle reference."""
        if SIDE_SONAR_ENABLED and self.link is not None:
            turn = self._next_leg_turn(wth)
            if (is_fast() and FAST_MEASURE_AFTER_TURN_ONLY and SIDE_SONAR_TURN_MEASURE
                    and turn is not None and abs(turn) >= SONAR_PRELEG_MIN_TURN_DEG):
                tight = self._tight_turn(wx, wy, wth, turn)
                if tight is None:
                    vlog("rapido", f"a proxima perna vira {abs(turn):.0f} deg: sem medida "
                                   f"na chegada, so depois do giro")
                    self._sonar_fresh = False
                    return False
                vlog("rapido", f"a proxima perna vira {abs(turn):.0f} deg numa celula "
                               f"apertada (o envelope encosta em {tight}): mede na chegada")
            vlog("chegada", "sonares (frente + laterais), sem giro")
            self.side_sonar = SonarFix(self.view, self.origin, self.cell_length,
                                       self.link, wx, wy, wth,
                                       turn_speed=self.turn_speed,
                                       service=getattr(self, "sonar_service", None))
            self._arm_sonar(self.side_sonar)
            return True
        vlog("chegada", "sonares laterais desligados -> varredura / referencia lateral")
        return self._start_sweep(wx, wy, wth)

    # ---- heading + lateral from fitted sonar lines (runner/line_fit.py) -----
    def _start_line_fit(self, frm, to, reverse, wx, wy, wth) -> bool:
        """When due (every MULTI_SENSOR_LINE_FIT_HEADING_CORRECTION_EVERY_N_CELLS
        cells), the leg frm -> to goes straight on from the kart's heading, the
        body clears -f*L .. +f*L along it and the map gives the side sonars a
        wall at every stop: the leg starts with the three-stop session
        instead. Not possible here: it stays due for the next boundary."""
        if (not MULTI_SENSOR_LINE_FIT_HEADING_CORRECTION_FEATURE
                or not SIDE_SONAR_ENABLED or self.link is None):
            return False
        if self._line_fit_for == (frm, to):
            return False
        self._line_fit_for = (frm, to)
        if (self._cells_since_line_fit < MULTI_SENSOR_LINE_FIT_HEADING_CORRECTION_EVERY_N_CELLS
                and not getattr(self, "_heading_check_due", False)
                and not self._fusion_due("reta")):
            return False

        def no(why):
            vlog("linha", f"{frm} -> {to}: nao roda aqui ({why}) -- continua devida")
            return False

        if reverse:
            return no("perna de re")
        leg_th = grid_heading_to_world_theta(run_heading(frm, to))
        off = abs(math.degrees(wrap(leg_th - wth)))
        if off > LINE_FIT_MAX_START_OFF_AXIS_DEG:
            return no(f"a perna comeca com giro de {off:.0f} deg")
        if PREPLANNED_LINE_FIT_HEADING_FIX:
            return self._start_preplanned_line_fit(frm, to, wx, wy, wth, no)
        sides, why, block = line_fit_readiness(self.view, self.origin, self.cell_length,
                                               wx, wy, wth, to=to, frm=frm)
        if block is not None:
            detail = "; ".join(f"{t}: {w}" for t, w in why.items())
            return no(block + (f" ({detail})" if detail else ""))
        vlog("linha", f"{frm} -> {to}: tres paradas ao longo da perna, laterais {sides}, "
                      f"crenca {fmt_pose(wx, wy, wth)}")
        print(f"[INFO] reta dos sonares em {frm}: tres paradas antes da perna para {to}")
        self.line_fit = LineFitHeadingFix(self.view, self.origin, self.cell_length,
                                          self.link, wx, wy, wth)
        return True

    def _start_preplanned_line_fit(self, frm, to, wx, wy, wth, no) -> bool:
        """PREPLANNED_LINE_FIT_HEADING_FIX: the session runs on the leg's next
        cell, driven from here in place of the goto to its centre -- ~L/2 to
        just inside it, then f*L per stop up to the measurable end of its box
        (line_fit.preplanned_stops). The kart arrives there with the fit
        made; _poll_line_fit hands the cell to its arrival chain."""
        into = tuple(self.plan_path[self.plan_index + 1])
        if self.view.is_wall(into):
            return no(f"{into} bloqueada")
        moves, sides, why, block = preplanned_stops(self.view, self.origin,
                                                    self.cell_length, wx, wy, wth, into)
        if block is not None:
            detail = "; ".join(f"{t}: {w}" for t, w in why.items())
            return no(f"na celula seguinte {into}: {block}"
                      + (f" ({detail})" if detail else ""))
        vlog("linha", f"{frm} -> {to}: reta pre-planejada em {into}, {len(moves)} paradas "
                      f"({', '.join(f'{m * 100:+.1f}' for m in moves)} cm), laterais {sides}, "
                      f"crenca {fmt_pose(wx, wy, wth)}")
        print(f"[INFO] reta dos sonares pre-planejada: {frm} -> {into} em "
              f"{len(moves)} paradas, sem goto ao centro")
        self.line_fit = LineFitHeadingFix(self.view, self.origin, self.cell_length,
                                          self.link, wx, wy, wth,
                                          moves=moves, cell=into)
        self._line_fit_into = into
        self._line_fit_leg = (frm, to)
        return True

    def _finish_preplanned_line_fit(self, fix, wx, wy, wth):
        """The preplanned session took the leg's place: the kart is in the
        session cell (or, cut short, still before it). Arrive there like a
        leg would, from the (corrected) pose."""
        into, self._line_fit_into = getattr(self, "_line_fit_into", None), None
        self._waiting_to_step = False
        self._step_released = False
        self._line_fit_for = None
        self._preleg_for = None
        self._last_leg_reversed = False
        pose = self.last_world_pose or (wx, wy, wth)
        here = self._nearest_cell(pose[0], pose[1])
        if here == into:
            self._advance_plan(1)
            self._cells_since_line_fit = 0
            self._dismissed.clear()
        else:
            # Not again for this leg (whatever cut it short may still be
            # there): it stays due, the leg's goto goes on from here.
            self._line_fit_for = getattr(self, "_line_fit_leg", None)
            print(f"[WARN] reta pre-planejada terminou em {here}, nao em {into} -- "
                  f"a perna sai dali")
        self._begin_arrival(MEASURE, *pose)

    def _poll_line_fit(self, drive_tel, wx, wy, wth):
        """Drive the session; once over, apply heading, lateral and
        longitudinal in ONE re-anchor at the current odometry sample (the
        leg's goto then drives the kart onto the corrected line)."""
        fix = self.line_fit
        if fix.poll(drive_tel, wx, wy, wth) == "pending":
            self.status = f"reta dos sonares: {fix.status}"
            return
        self.line_fit = None
        self._cells_since_line_fit = 0
        self._heading_check_due = False
        self.line_fits_done += 1
        self._sonar_fresh = True
        # Read where the kart now is only if the session got to its last stop.
        self._side_cm = (fix.stops[-1].medians if len(fix.stops) == len(fix.moves)
                         else None)
        summary = fix.summary()
        self.last_line_fit_summary = summary
        res = fix.result
        dth = dx = dy = 0.0
        applied = []
        rows = []
        if res is not None:
            th0 = fix.stops[0].pose[2]
            rows = self._line_fit_rows(fix, res, th0)
            left = (-math.sin(th0), math.cos(th0))
            fwd = (math.cos(th0), math.sin(th0))
            if res.heading is not None and abs(math.degrees(res.heading)) >= LINE_FIT_MIN_HEADING_DEG:
                dth = LINE_FIT_GAIN * res.heading
                applied.append(f"heading {math.degrees(dth):+.2f} deg")
            if (LINE_FIT_APPLY_LATERAL and res.lateral is not None
                    and abs(res.lateral) >= LINE_FIT_MIN_CORRECTION_M):
                dx += res.lateral * left[0]
                dy += res.lateral * left[1]
                applied.append(f"lateral {res.lateral * 100:+.1f} cm")
            if (LINE_FIT_APPLY_LONGITUDINAL and res.longitudinal is not None
                    and abs(res.longitudinal) >= LINE_FIT_MIN_CORRECTION_M):
                dx += res.longitudinal * fwd[0]
                dy += res.longitudinal * fwd[1]
                applied.append(f"longitudinal {res.longitudinal * 100:+.1f} cm")
        if applied or rows:
            odom, _wheel = self.link.latest()
            rel = self.mirror.relative(odom, self.odom_ref)
            dx, dy, dth = self._apply_correction(pm.Measurement(
                "reta", rows, (dx, dy, dth), rel=rel, base=(wx, wy, wth)), wx, wy, wth)
        if dx or dy or dth:
            corrected = (wx + dx, wy + dy, wth + dth)
            self.mirror.apply_world_pose(*corrected)
            self.last_world_pose = corrected
            self._update_kart_view(*corrected)
            if res.lateral is not None:
                self._cells_since_sweep = 0
                self._cancel_next_best("reta dos sonares corrigiu a pose")
        print(f"[INFO] reta dos sonares #{self.line_fits_done}: {summary} -> "
              f"{'aplicado: ' + ', '.join(applied) if applied else 'nada aplicado'}")
        vlog("linha", f"aplicado: {', '.join(applied) or 'nada'}; kart andou "
                      f"{fix.moved_m * 100:+.1f} cm "
                      f"{'(chegada na celula seguinte)' if fix.preplanned else '(a perna segue dali)'}")
        log = getattr(self, "arrival_log", None)
        if log is not None:
            cell = self._nearest_cell(wx, wy)
            fmt = lambda v, k: "" if v is None else f"{v * k:.2f}"
            log.record({"t": time.strftime("%H:%M:%S"), "kind": "reta dos sonares",
                        "cell": f"{cell[0]}_{cell[1]}",
                        "lf_heading_deg": fmt(None if res is None else res.heading,
                                              180.0 / math.pi),
                        "lf_lat_cm": fmt(None if res is None else res.lateral, 100.0),
                        "lf_long_cm": fmt(None if res is None else res.longitudinal, 100.0),
                        "lf_summary": summary})
        if fix.preplanned:
            self._finish_preplanned_line_fit(fix, wx, wy, wth)

    def _start_preleg(self, frm, to, reverse, wx, wy, wth) -> bool:
        """Right before the leg frm -> to: make its turn HERE, in steps, with
        all the sonars read after each step (SIDE_SONAR_TURN_MEASURE), or --
        when it needs no turn -- read them once if the kart moved or turned
        since they were last read. True when a session started."""
        if not SIDE_SONAR_ENABLED or self.link is None:
            return False
        if self._preleg_for == (frm, to):
            return False
        facing = grid_heading_to_world_theta(run_heading(frm, to))
        if reverse:
            facing += math.pi
        turn = abs(math.degrees(wrap(facing - wth)))
        turn_to = (wrap(facing) if SIDE_SONAR_TURN_MEASURE
                   and turn >= SONAR_PRELEG_MIN_TURN_DEG else None)
        why = (f"perna {frm} -> {to}{' de re' if reverse else ''}: virar para "
               f"{math.degrees(wrap(facing)):+.0f} deg, faltam {turn:.1f} deg")
        if turn_to is None and self._sonar_fresh:
            vlog("pre-perna", f"{why}; giro fica para o goto (< "
                              f"{SONAR_PRELEG_MIN_TURN_DEG:.0f} deg) e a medida e "
                              f"recente -- sem sessao")
            return False
        measure_first = not self._sonar_fresh
        first_why = "nao (medida recente)" if self._sonar_fresh else "sim"
        if (measure_first and is_fast() and FAST_MEASURE_AFTER_TURN_ONLY
                and turn_to is not None):
            # The measurement after the turn sees both axes -- unless the cell
            # is tight: then the belief the turn is checked from is measured.
            tight = self._tight_turn(wx, wy, wth, math.degrees(wrap(facing - wth)))
            if tight is None:
                measure_first = False
                first_why = "nao (rapido: so depois do giro)"
            else:
                first_why = f"sim (rapido, celula apertada: envelope encosta em {tight})"
        vlog("pre-perna", f"{why}; {'gira aqui em passos medindo' if turn_to is not None else 'sem giro'}"
                          f", medir antes={first_why}")
        self._preleg_for = (frm, to)
        self.side_sonar = SonarFix(self.view, self.origin, self.cell_length,
                                   self.link, wx, wy, wth, turn_to=turn_to,
                                   turn_speed=self.turn_speed,
                                   measure_first=measure_first,
                                   purpose=PRE_LEG,
                                   service=getattr(self, "sonar_service", None))
        self._arm_sonar(self.side_sonar)
        return True

    def _tight_turn(self, wx, wy, wth, turn_deg: float):
        """FAST_MEASURE_BEFORE_TIGHT_TURN: the wall cell some pose of the
        envelope would touch making the first step of a `turn_deg` turn
        here, or None (clear, or the rule off)."""
        if not FAST_MEASURE_BEFORE_TIGHT_TURN:
            return None
        step = math.copysign(min(abs(turn_deg), SONAR_MAX_TURN_STEP_DEG), turn_deg)
        return envelope_turn_hits(self.view, self.origin, self.cell_length, wx, wy, wth,
                                  math.radians(step))

    def _next_leg_turn_deg(self, wth: float):
        """Degrees the kart must turn to start the next leg from here (reverse
        legs face backwards), or None when there is no next leg."""
        turn = self._next_leg_turn(wth)
        return None if turn is None else abs(turn)

    def _next_leg_turn(self, wth: float):
        """Signed degrees (+ = ccw) of that turn, or None."""
        if not self.plan_path or self.plan_index + 1 >= len(self.plan_path):
            return None
        end = straight_run_end(self.plan_path, self.plan_index, self._leg_max_cells)
        frm, to = self.plan_path[self.plan_index], self.plan_path[end]
        h = run_heading(frm, to)
        if h is None:
            return None
        facing = grid_heading_to_world_theta(h)
        if self._reverse_leg(end, wth, log=False):
            facing += math.pi
        return math.degrees(wrap(facing - wth))

    def _poll_side_sonar(self, drive_tel, wx, wy, wth):
        """Drive the side-sonar session one frame; once over, apply its
        anchor shift. The lateral axis of the next leg corrected: the interval
        of the turning reference restarts and a NEXT_BEST cell postponed
        earlier is dropped. Not corrected: the turning reference runs as the
        fallback (SIDE_SONAR_FALLBACK), on its own interval and NEXT_BEST
        rules."""
        fix = self.side_sonar
        if fix.poll(drive_tel, wx, wy, wth) == "pending":
            self.status = f"sonares: {fix.status}"
            return
        self.side_sonar = None
        self._sonar_fresh = True
        self._side_cm = getattr(fix, "last_side_cm", None)
        summary = fix.summary()
        self.last_side_sonar_summary = summary
        if self._arrival is not None:
            self._arrival["sonar_after_camera" if fix.purpose == AFTER_CAMERA
                          else "side_sonar"] = fix
        elif fix.purpose == PRE_LEG and self.arrival_log is not None:
            cell = self._nearest_cell(wx, wy)
            self.arrival_log.record(self._sonar_row(fix, {
                "t": time.strftime("%H:%M:%S"), "kind": PRE_LEG,
                "cell": f"{cell[0]}_{cell[1]}"}))
        dx = dy = dth = 0.0
        if fix.anchor_shift is not None or fix.rows:
            lx, ly = fix.anchor_shift or (0.0, 0.0)
            dx, dy, dth = self._apply_correction(pm.Measurement(
                "sonares", list(fix.rows), (lx, ly, 0.0), note=fix.purpose), wx, wy, wth)
        if fix.anchor_shift is not None or (dx or dy or dth):
            self._note_big("sonares laterais", math.hypot(dx, dy))
            wx, wy, wth = wx + dx, wy + dy, wth + dth
            self.mirror.apply_world_pose(wx, wy, wth)
            self.last_world_pose = (wx, wy, wth)
            self._update_kart_view(wx, wy, wth)
        if fix.succeeded:
            self.side_sonar_done += 1
        shift = fix.anchor_shift
        if fix.purpose == AFTER_CAMERA:
            self._judge_camera(fix)
        vlog("sonares", f"{fix.purpose}: lateral_ok={fix.lateral_ok} "
                        f"longitudinal_ok={fix.longitudinal_ok} girou={fix.turned} "
                        f"ancora {'nada' if shift is None else f'({shift[0] * 100:+.1f}, {shift[1] * 100:+.1f}) cm'}"
                        + (f", recusado: {fix.refused}" if fix.refused else ""))
        # A7: se o sonar aplicou mais de 3 cm, ativar verificacao de seguranca
        # (2026-11-30: side_shift ate 10.7 cm passou sem verificacao).
        if shift is not None and self.safety_check is None:
            shift_norm = math.hypot(*shift)
            if shift_norm > 0.03:
                vlog("sonares", f"ancora grande {shift_norm * 100:.1f} cm -> checagem de "
                                f"seguranca")
                self._start_safety_check()
                if self._arrival is not None:
                    self._arrival["big_shift"] = shift_norm
        if fix.lateral_ok:
            vlog("sonares", "lateral corrigido -> zera o intervalo da referencia com giro "
                            "e cancela NEXT_BEST pendente")
            self._cells_since_sweep = 0
            self._cancel_next_best("sonares laterais corrigiram a pose")
            print(f"[INFO] sonares ({fix.purpose}) #{self.side_sonar_done}: {summary}")
            return
        print(f"[INFO] sonares ({fix.purpose}): {summary}")
        if fix.purpose == AFTER_CAMERA:
            return          # judged in _judge_camera; no fallback from here
        if fix.purpose == PRE_LEG:
            vlog("sonares", "pre-perna sem lateral: sem fallback (a chegada ja teve o dela)")
            return          # the arrival already had its chance at the fallback
        vlog("sonares", f"lateral nao corrigido -> fallback com giro: "
                        f"{'sim' if SIDE_SONAR_FALLBACK else 'desligado'}")
        if SIDE_SONAR_FALLBACK:
            self._start_sweep(wx, wy, wth)

    def _judge_camera(self, fix):
        """Did the sonars, measuring right after a camera correction, undo
        it? `undone` is the share of the camera's world shift the sonar
        correction points back along (1 = all of it, < 0 = it confirms)."""
        cx, cy = getattr(self, "_camera_check_shift", (0.0, 0.0))
        sx, sy = fix.anchor_shift or (0.0, 0.0)
        norm2 = cx * cx + cy * cy
        if norm2 < CAMERA_V2_CHECK_MIN_SHIFT_M ** 2:
            verdict, undone = "camera quase nao moveu a crenca", None
        elif not (fix.lateral_ok or fix.longitudinal_ok):
            verdict, undone = "sonares sem leitura para conferir", None
        else:
            undone = -(sx * cx + sy * cy) / norm2
            if undone >= CAMERA_V2_UNDONE_FRACTION:
                self._camera_undone += 1
                verdict = (f"CAMERA INSERIU ERRO: o sonar desfez {undone * 100:.0f}% do "
                           f"que ela aplicou ({math.sqrt(norm2) * 100:.1f} cm) "
                           f"[{self._camera_undone}x nesta corrida]")
            else:
                verdict = (f"sonar compativel com a camera (desfez {undone * 100:.0f}% "
                           f"de {math.sqrt(norm2) * 100:.1f} cm)")
        level = "WARN" if verdict.startswith("CAMERA INSERIU") else "INFO"
        print(f"[{level}] conferencia camera x sonar: {verdict}")
        vlog("camera", f"conferencia: camera ({cx * 100:+.1f}, {cy * 100:+.1f}) cm, sonar "
                       f"({sx * 100:+.1f}, {sy * 100:+.1f}) cm -> {verdict}")
        if self._arrival is not None:
            self._arrival["cam_check"] = (math.sqrt(norm2), undone, verdict)
        if (CAMERA_V2_DISTRUST_AFTER and not self._camera_distrusted
                and self._camera_undone >= CAMERA_V2_DISTRUST_AFTER):
            self._camera_distrusted = True
            print(f"[WARN] a camera inseriu erro {self._camera_undone}x -- correcao da "
                  f"camera DESLIGADA pelo resto da corrida (CAMERA_V2_DISTRUST_AFTER)")

    def _unsafe_text(self) -> str:
        tag, cm = self.turning_unsafe
        return f"sonar {'esquerdo' if tag == 'left' else 'direito'} {cm:.1f} cm"

    def _straight_leg(self, frm, to, reverse, wth) -> bool:
        """TURNING_IS_UNSAFE: enter the mode when a side sonar of the last
        measurement (taken HERE, facing the leg: _sonar_fresh) read at or
        under TURNING_IS_UNSAFE_SIDE_CM; leave it only when a fresh
        measurement has every side over it. In the mode the leg is one cell
        driven straight (Leg straight=True) -- unless it is a reverse leg
        (straight already) or the kart is too far off the leg's axis."""
        if not TURNING_IS_UNSAFE_FEATURE:
            return False
        was = getattr(self, "turning_unsafe", None)
        self.turning_unsafe = was
        side_cm = (getattr(self, "_side_cm", None)
                   if getattr(self, "_sonar_fresh", False) else None)
        if side_cm is None:
            if was is not None:
                vlog("inseguro", f"{frm} -> {to}: sem leitura lateral recente -- "
                                 f"continua TURNING_IS_UNSAFE ({self._unsafe_text()})")
        else:
            now = turning_unsafe(side_cm)
            fmt = lambda v: "-" if v is None else f"{v:.1f}"
            sides = f"E {fmt(side_cm.get('left'))} D {fmt(side_cm.get('right'))} cm"
            self.turning_unsafe = now
            if now is not None and was is None:
                print(f"[WARN] TURNING_IS_UNSAFE em {frm}: {self._unsafe_text()} "
                      f"(<= {TURNING_IS_UNSAFE_SIDE_CM:.1f}) -- pernas retas ate os "
                      f"sonares passarem da margem")
            elif now is None and was is not None:
                print(f"[INFO] TURNING_IS_UNSAFE terminou em {frm}: {sides} "
                      f"(> {TURNING_IS_UNSAFE_SIDE_CM:.1f}) -- volta ao goto")
            vlog("inseguro", f"{frm} -> {to}: laterais {sides}, "
                             f"{'INSEGURO' if now else 'ok'}")
        if self.turning_unsafe is None:
            return False
        if reverse:
            vlog("inseguro", f"{frm} -> {to}: perna de re (ja e reta)")
            return False
        leg_th = grid_heading_to_world_theta(run_heading(frm, to))
        off = abs(math.degrees(wrap(leg_th - wth)))
        if off > TURNING_IS_UNSAFE_MAX_OFF_AXIS_DEG:
            print(f"[WARN] TURNING_IS_UNSAFE em {frm}, mas o kart esta {off:.0f} deg fora "
                  f"do eixo da perna (> {TURNING_IS_UNSAFE_MAX_OFF_AXIS_DEG:.0f}) -- "
                  f"usando goto assim mesmo")
            return False
        return True

    def _reverse_leg(self, end: int, wth: float, log: bool = True) -> bool:
        """REVERSE_INSTEAD_OF_180: drive plan_path[plan_index] ->
        plan_path[end] backwards? Only when it leaves straight back from the
        kart's heading, the leg after it starts with a +-90 deg turn, and the
        last leg was not reversed already."""
        frm, to = self.plan_path[self.plan_index], self.plan_path[end]

        def no(why):
            if log:
                vlog("re", f"{frm} -> {to}: frente, {why}")
            return False

        if not REVERSE_INSTEAD_OF_180:
            return False
        h = run_heading(frm, to)
        if h is None:
            return no("sem rumo")
        leg_th = grid_heading_to_world_theta(h)
        back = abs(math.degrees(wrap(leg_th - wth)))
        if back < 135.0:
            return no(f"nao e meia-volta (perna a {back:.0f} deg do rumo atual)")
        if self._last_leg_reversed:
            return no("a perna anterior ja foi de re")
        if end + 1 >= len(self.plan_path):
            return no("ultima perna do caminho (nada vira 90 depois)")
        nh = heading_between(self.plan_path[end], self.plan_path[end + 1])
        if nh is None:
            return no("sem rumo da perna seguinte")
        turn = abs(math.degrees(wrap(grid_heading_to_world_theta(nh) - leg_th)))
        if abs(turn - 90.0) >= 1.0:
            return no(f"a perna seguinte vira {turn:.0f} deg, nao 90")
        if log:
            vlog("re", f"{frm} -> {to}: DE RE (meia-volta de {back:.0f} deg, a seguinte "
                       f"{to} -> {self.plan_path[end + 1]} vira 90)")
        return True

    def _start_sweep(self, wx, wy, wth):
        """Begin an angular sweep at a cell boundary, if one is due AND the map
        says there is something to measure against.

        Deliberately AFTER recentring rather than instead of it: recentring is
        closed-loop on the sensor and fixes the longitudinal axis properly, so
        the sweep arrives with only the axis it is actually good at left to
        measure. Running it first would have it fit a longitudinal error that
        was about to be driven out anyway.

        Two gates, and the second one matters more than it looks:

        `SWEEP_EVERY_N_LEGS` is a floor on the interval -- in cells driven,
        since a leg can now span several (see _advance_plan) -- not a target. Driving
        it purely on a leg count was measured to be fragile on tcc.maze -- WHICH
        cells the count lands on decides the outcome, so a cadence of 2 came out
        WORSE than 3 (12.8 cm vs 4.8 cm worst lateral error) purely by landing
        on cells with no geometry. Aliasing against the maze layout is not a
        property to tune against.

        So the second gate asks the map, from the BELIEVED pose, whether a sweep
        here would collect enough samples to fit at all -- a raycast-only probe,
        no rotations spent. Skipping the hopeless boundaries and sweeping every
        other one reaches the same accuracy as sweeping unconditionally while
        attempting it 13 times instead of 16 on this path.

        With CLOSEST_OBSTACLE_AS_REFERENCE on, the same interval gate leads to
        the closest-side-wall correction instead (_start_side_ref), and the
        sweep never runs.
        """
        if self._cells_since_sweep < SWEEP_EVERY_N_LEGS:
            vlog("lateral", f"referencia com giro nao devida ({self._cells_since_sweep} de "
                            f"{SWEEP_EVERY_N_LEGS} celula(s))")
            return False
        if CLOSEST_OBSTACLE_AS_REFERENCE:
            return self._start_side_ref(wx, wy, wth)
        if not self._sweep_worth_trying(wx, wy, wth):
            # Leave the counter standing: the next boundary with geometry should
            # sweep immediately rather than wait out another full interval.
            return False
        self._cells_since_sweep = 0
        self.sweep = Sweep(self.view, self.origin, self.cell_length,
                           self.link, wx, wy, wth)
        return True

    def _sweep_worth_trying(self, wx, wy, wth) -> bool:
        """Would a sweep here collect enough samples to fit? Map only.

        Predicted against the BELIEVED pose and the original walls, which is the
        only information available before spending the rotations. It can be
        wrong in both directions -- the kart is not exactly where it is believed
        to be -- but it is right about the thing that matters: a boundary in open
        space where the map foresees nothing in range will not become fittable
        just because the kart turns around in it.
        """
        angles = plan_angles(self.view, self.origin, self.cell_length,
                             wx, wy, wth)
        usable = 0
        for offset in angles:
            predicted, _hit = predict_range(
                self.view, self.origin, self.cell_length,
                wx, wy, wth + math.radians(offset),
                RANGE_FIX_MAX_PREDICTED_M)
            if predicted is None:
                continue
            if is_trusted_reading(predicted * 100.0):
                usable += 1
        return usable >= SCAN_FIT_MIN_SAMPLES

    def _poll_sweep(self, drive_tel, wx, wy, wth):
        """Drive the sweep forward one frame, and apply what it found.

        What gets applied, and what does not:

        * LATERAL moves the anchor. It is the component no other corrector in
          the stack can observe (a forward ray cannot see sideways -- see
          recenter.py). The sweep has usually also driven the KART back onto
          the centre line by now (sweep.py, "Lateral recentring"), but that
          move was tracked by odometry like any other, so the belief still
          carries the fitted error and still needs this shift either way.
        * LONGITUDINAL is applied only when `scan_fit` reports it as
          observable. In an open corridor it is not, and the number the search
          returns there is arbitrary -- measured at -16 cm against a true
          +2 cm on tcc.maze. `Recenter` has already closed that axis against
          the sensor anyway, so skipping it costs nothing.
        """
        outcome = self.sweep.poll(drive_tel, wx, wy, wth)
        if outcome == "pending":
            self.status = f"varredura: {self.sweep.status}"
            return

        summary = self.sweep.summary()
        self.last_sweep_summary = summary
        lateral = self.sweep.applied_lateral
        longitudinal = self.sweep.applied_longitudinal
        if lateral is None:
            print(f"[INFO] varredura: {summary}")
            self.sweep = None
            return

        # Both components are expressed against the heading the sweep froze, so
        # they rotate into the world frame through that heading, not the current
        # one (the kart has turned since, and turned back).
        th = self.sweep.pth
        c, s = math.cos(th), math.sin(th)
        along = longitudinal or 0.0
        # lateral is +left of the heading; the left normal of (c, s) is (-s, c).
        dx = c * along - s * lateral
        dy = s * along + c * lateral
        rows = [pm.Row(pm.left(th), lateral, FUSION_SIGMA_SWEEP_M, "lat")]
        if longitudinal is not None:
            rows.append(pm.Row(pm.fwd(th), longitudinal, FUSION_SIGMA_SWEEP_M, "long"))
        dx, dy, _dth = self._apply_correction(pm.Measurement(
            "varredura", rows, (dx, dy, 0.0)), wx, wy, wth)
        self.sweeps_done += 1
        self._note_big("varredura", abs(lateral))
        gated = "" if longitudinal is not None else " (long nao observavel)"
        print(f"[INFO] varredura #{self.sweeps_done}: {summary}{gated}")

        # Re-place both views now, as the range fix does, so the correction is
        # visible at the boundary instead of appearing as a jump next frame.
        cx, cy = wx + dx, wy + dy
        self.mirror.apply_world_pose(cx, cy, wth)
        self.last_world_pose = (cx, cy, wth)
        self._update_kart_view(cx, cy, wth)
        self.sweep = None

    # ---- closest obstacle as lateral reference (replaces the sweep) -------
    def _start_side_ref(self, wx, wy, wth) -> bool:
        """Begin a lateral correction against the closest side wall, if either
        side has one the sensor can read (see runner/closest_obstacle.py).

        No usable side: nothing to do here, and the interval counter is left
        standing so the very next boundary tries again. The counter only
        restarts when a correction actually took a reading (_poll_side_ref).

        With NEXT_BEST_CLOSEST_AS_REFERENCE, a cell with no BETTER reference
        first looks ahead on the plan for one; if found, the correction is
        postponed to that cell (legs drop to one cell until then) and run
        there facing it."""
        force = None
        scheduled = False
        if self._next_best is not None:
            index, cell, side = self._next_best
            if self.plan_index < index:
                vlog("lateral", f"referencia adiada para {cell}: ainda nao chegou")
                return False          # not there yet: on, one cell at a time
            self._end_next_best()
            if self.plan_index == index and self.plan_path[index] == cell:
                force, scheduled = side, True
        elif (NEXT_BEST_CLOSEST_AS_REFERENCE
              and better_side(side_refs(self.view, self.origin, self.cell_length,
                                        wx, wy, wth), 0) is None
              and self._schedule_next_best()):
            return False

        keep = self._next_leg_heading()
        if force is None and keep is not None:
            # Prefer the side the next leg turns to: the turn out IS the
            # leg's turn, and the session stays facing it -- no extra turn.
            turn = wrap(keep - snap_to_axis(wth))
            if abs(abs(turn) - math.pi / 2) < math.radians(1.0):
                side = 1 if turn > 0 else -1
                refs = side_refs(self.view, self.origin, self.cell_length, wx, wy, wth)
                if refs[side].usable:
                    force = side
        fix = ClosestObstacleFix(self.view, self.origin, self.cell_length,
                                 self.link, wx, wy, wth,
                                 last_turn=self._last_side_turn,
                                 turn_speed=self.turn_speed,
                                 force_side=force,
                                 keep_heading=keep)
        vlog("lateral", f"referencia com giro: lados {fix.sides}, forcado {force}, "
                        f"manter rumo {None if keep is None else round(math.degrees(keep))}, "
                        f"adiada={scheduled}" + (f", recusada: {fix.refused}" if fix.refused else ""))
        if fix.refused is not None:
            self.last_sweep_summary = fix.summary()
            print(f"[INFO] referencia lateral: {fix.summary()} -- tento na proxima")
            return False
        self._last_side_turn = fix.last_side
        self.side_ref = fix
        self._side_ref_scheduled = scheduled
        return True

    def _next_leg_heading(self) -> Optional[float]:
        """World heading of the leg that leaves this boundary, for
        CLOSEST_OBSTACLE_KEEPS_NEXT_HEADING; None at the goal or when off."""
        if (not CLOSEST_OBSTACLE_KEEPS_NEXT_HEADING or not self.plan_path
                or self.plan_index + 1 >= len(self.plan_path)):
            return None
        h = heading_between(self.plan_path[self.plan_index],
                            self.plan_path[self.plan_index + 1])
        return None if h is None else grid_heading_to_world_theta(h)

    def _schedule_next_best(self) -> bool:
        """Look up to MAX_NEXT_BEST_CELLS ahead for a cell with a better side
        reference; if there is one, drive there one cell at a time."""
        found = find_next_best(self.view, self.origin, self.cell_length,
                               self.plan_path, self.plan_index,
                               MAX_NEXT_BEST_CELLS, self._last_side_turn)
        if found is None:
            return False
        index, side = found
        cell = self.plan_path[index]
        self._next_best = (index, cell, side)
        self._leg_max_cells_saved = self._leg_max_cells
        self._leg_max_cells = 1
        self.last_sweep_summary = (f"referencia lateral adiada para {cell} "
                                   f"({side * 90:+d} deg, parede melhor)")
        print(f"[INFO] {self.last_sweep_summary} -- uma celula por vez ate la")
        return True

    def _end_next_best(self):
        """Drop the postponed reference and give LEG_MAX_CELLS back."""
        if self._next_best is None:
            return
        self._next_best = None
        self._leg_max_cells = self._leg_max_cells_saved

    def _cancel_next_best(self, why):
        if self._next_best is not None:
            print(f"[INFO] referencia lateral adiada para {self._next_best[1]} "
                  f"cancelada ({why})")
            self._end_next_best()

    def _poll_side_ref(self, drive_tel, wx, wy, wth):
        """Drive the correction forward one frame. Once the session is over --
        back on the leg heading, or facing the NEXT leg's when that is the side
        it turned to (CLOSEST_OBSTACLE_KEEPS_NEXT_HEADING) -- apply the anchor
        shift it measured, AFTER the physical move, which odometry tracked and
        so did not fix the belief by itself."""
        outcome = self.side_ref.poll(drive_tel, wx, wy, wth)
        if outcome == "pending":
            self.status = f"referencia lateral: {self.side_ref.status}"
            return

        fix, self.side_ref = self.side_ref, None
        summary = fix.summary()
        self.last_sweep_summary = summary
        # A postponed correction restarts the interval once it has run, read
        # or not: the kart drove there for it, and looking ahead again right
        # away would only keep the legs at one cell.
        if self._side_ref_scheduled:
            self._side_ref_scheduled = False
            self._cells_since_sweep = 0
        if not fix.succeeded:
            print(f"[INFO] referencia lateral: {summary} -- tento na proxima")
            return
        self._cells_since_sweep = 0
        self.sweeps_done += 1
        print(f"[INFO] referencia lateral #{self.sweeps_done}: {summary}")
        if fix.anchor_shift is None and not fix.rows:
            return

        lx, ly = fix.anchor_shift or (0.0, 0.0)
        dx, dy, _dth = self._apply_correction(pm.Measurement(
            "referencia lateral", list(fix.rows), (lx, ly, 0.0)), wx, wy, wth)
        if fix.anchor_shift is None and not (dx or dy):
            return
        self._note_big("referencia lateral", math.hypot(dx, dy))
        # Re-place both views now, as the sweep and the range fix do.
        cx, cy = wx + dx, wy + dy
        self.mirror.apply_world_pose(cx, cy, wth)
        self.last_world_pose = (cx, cy, wth)
        self._update_kart_view(cx, cy, wth)

    def _apply_range_fix(self, drive_tel, wx, wy, wth):
        """Pull the believed pose along its heading to match what the front
        sensor sees, when the map predicts a wall the beam should be hitting.

        This is the only correction to TRANSLATION anywhere in the stack.
        Heading is already ground truth (the kart closes it on the MPU6050
        gyro), but `d_center` comes from the encoders alone, so wheel slip
        accumulates in x/y without bound -- nothing else observes it.

        Only the longitudinal component is touched. One range reading observes
        one degree of freedom, and pointed down a corridor that DOF is the
        distance to the wall ahead; it says nothing about lateral offset within
        the corridor. So the correction is applied strictly along the heading.
        Recovering the lateral DOF needs a multi-heading profile (rotate,
        sample, repeat), which is a separate and much larger feature.

        Skipped while `slip.slipping` is set: the reading would be compared
        against a pose integrated from the very wheels that are slipping, so
        the residual would mix the error being measured with the error being
        corrected.
        """
        if self.mirror is None:
            return
        slip = drive_tel.get("slip") or {}
        correction = self.range_fix.evaluate(
            wx, wy, wth, drive_tel.get("front_distance_cm"),
            slipping=bool(slip.get("slipping")))
        rf = self.range_fix
        small = (correction is None and rf.last_residual_m is not None
                 and rf.rejected_reason == "residual dentro do ruido")
        if correction is None and not small:
            return

        # `correction` is already signed to be ADDED along the heading (moving
        # forward shortens the predicted range, so it comes out as -residual --
        # see range_fix's module docstring). Inside the deadband it is a row
        # for the estimator only (the error IS small).
        row = pm.Row(pm.fwd(wth), -rf.last_residual_m,
                     pm.front_sigma(rf.last_measured_m, FUSION_SIGMA_RANGE_FIX_M,
                                    FUSION_SIGMA_FRONT_PER_M), "long")
        legacy = 0.0 if correction is None else correction
        dx, dy, _dth = self._apply_correction(pm.Measurement(
            "range-fix", [row], (math.cos(wth) * legacy, math.sin(wth) * legacy, 0.0)),
            wx, wy, wth)
        if correction is None and not (dx or dy):
            return
        correction = pm.world_to_local(wth, dx, dy)[0]
        print(f"[INFO] range-fix: {correction:+.3f} m "
              f"(previsto {self.range_fix.last_predicted_m:.2f} m, "
              f"medido {self.range_fix.last_measured_m:.2f} m)")

        # Re-place both views immediately, so the jump happens visibly at the
        # cell boundary instead of appearing as an unexplained discontinuity on
        # the next telemetry frame.
        cx, cy = wx + dx, wy + dy
        self.mirror.apply_world_pose(cx, cy, wth)
        self.last_world_pose = (cx, cy, wth)
        self._update_kart_view(cx, cy, wth)

    # ---- belief corrections (plan_todo.md steps 0-1) -----------------------
    def _apply_correction(self, meas, wx, wy, wth):
        """THE one place the belief's anchor moves. Returns the world
        (dx, dy, dth) applied: the module's own correction (`meas.legacy`) with
        POSE_FUSION_ENABLED off -- exactly the old behaviour -- or the
        estimator's update of `meas.rows` with it on. Either way the estimator
        sees the rows (shadow when off) and the correction is logged."""
        est = getattr(self, "pose_estimator", None)
        upd = est.update(meas) if (est is not None and meas.rows) else None
        fused = POSE_FUSION_ENABLED and upd is not None
        dx, dy, dth = upd.delta if fused else meas.legacy
        if dx or dy or dth:
            if not dth and meas.rel is None and meas.base is None:
                self.mirror.shift_anchor(dx, dy)
            else:
                rel = meas.rel
                if rel is None:
                    odom, _wheel = self.link.latest()
                    rel = self.mirror.relative(odom, self.odom_ref)
                bx, by, bth = (meas.base if meas.base is not None
                               else self.mirror.world_pose_of(rel))
                self.mirror.reanchor(rel, (bx + dx, by + dy, bth + dth))
                # M1: heading correction rotates the SimMirror anchor — mark
                # a pending reset of the kart's internal odometry. It fires in
                # step() once the kart is stopped (no active goal), because
                # zeroing odometry mid-goto breaks the drive controller's
                # remaining-distance computation.
                if dth and self.link is not None and hasattr(self.link, "reset_odometry"):
                    self._pending_reset_odom = True
        if est is not None and self.link is not None and self.odom_ref is not None:
            odom, _wheel = self.link.latest()
            if odom is not None:
                est.rebase(self.mirror.world_pose(odom, self.odom_ref))
        if upd is not None:
            vlog("fusao", f"{upd.describe()} [{'aplicado' if fused else 'sombra'}; "
                          f"{est.describe()}]")
        mem = getattr(self, "error_memory", None)
        # The memory learns from what was APPLIED: the accepted rows when
        # fused; the module's rows when it corrected by itself (a shadow-only
        # measurement, legacy zero, fixed nothing).
        if mem is not None and meas.rows and (fused or not meas.legacy_is_zero):
            used = ([r.row for r in upd.rows if r.accepted] if fused
                    else list(meas.rows))
            mem.observe(used)
        log = getattr(self, "correction_log", None)
        if log is not None:
            log.record(source=meas.source, cell=self._nearest_cell(wx, wy), heading=wth,
                       mode="fusao" if fused else "legado", note=meas.note, update=upd,
                       legacy=meas.legacy, applied=(dx, dy, dth),
                       travel_m=est.travel_m if est is not None else 0.0,
                       turned_rad=est.turned_rad if est is not None else 0.0)
        return dx, dy, dth

    def _in_motion_fit(self, leg, wx, wy, wth):
        """IN_MOTION_SONAR_FIT: the side sonars recorded while this leg drove,
        fitted to the walls of the cells it crossed (runner/motion_fit.py).
        Rows only -- applied when POSE_FUSION_ENABLED. Returns the belief."""
        svc = getattr(self, "sonar_service", None)
        t0 = getattr(self, "_leg_t0", None)
        if svc is None or t0 is None or self.mirror is None or self.odom_ref is None:
            return wx, wy, wth
        frames = [(self.mirror.world_pose(f.pose, self.odom_ref), f.values)
                  for f in svc.frames_since(t0) if f.pose is not None and f.moving]
        axis = snap_to_axis(leg.target_theta + (math.pi if leg.reverse else 0.0))
        cells, cur = [leg.from_cell], leg.from_cell
        dr = (leg.to_cell[0] > cur[0]) - (leg.to_cell[0] < cur[0])
        dc = (leg.to_cell[1] > cur[1]) - (leg.to_cell[1] < cur[1])
        while cur != leg.to_cell and len(cells) < 64:
            cur = (cur[0] + dr, cur[1] + dc)
            cells.append(cur)
        fit = motion_fit_leg(self.view, self.origin, self.cell_length, frames, cells, axis)
        vlog("movimento", f"{leg.from_cell} -> {leg.to_cell}: {fit.summary()}")
        if fit.suspect is not None:
            self._heading_check_due = True
            est = getattr(self, "pose_estimator", None)
            if est is not None:
                est.inflate(sigma_th_deg=IN_MOTION_SUSPECT_INFLATE * abs(math.degrees(fit.suspect)))
            print(f"[WARN] em movimento {leg.from_cell} -> {leg.to_cell}: uma reta so diz rumo "
                  f"{math.degrees(fit.suspect):+.1f} deg -- nao aplicado, reta dos sonares devida")
        rows = fit.rows()
        if not rows:
            return wx, wy, wth
        dx, dy, dth = self._apply_correction(pm.Measurement(
            "em movimento", rows, (0.0, 0.0, 0.0), base=(wx, wy, wth)), wx, wy, wth)
        if not (dx or dy or dth):
            return wx, wy, wth
        # The line fit's counter is NOT reset here: the in-motion heading is
        # whole-cm-limited (~1-3 deg) and it measured every ~0.6 m, so the
        # stop-based fit never came due (2026-11-26: 2 in 26 m). It is
        # scheduled by its own count and, with POSE_FUSION_ADAPTIVE_CADENCE,
        # by the heading sigma.
        wx, wy, wth = wx + dx, wy + dy, wth + dth
        self.mirror.apply_world_pose(wx, wy, wth)
        self.last_world_pose = (wx, wy, wth)
        self._update_kart_view(wx, wy, wth)
        return wx, wy, wth

    def _learn_shortfall(self, leg, wx, wy):
        """How far short of its COMMANDED target (along the leg) an arrived
        leg stopped -- the target already carries the extension, so this is
        the controller's own shortfall whether or not it is being compensated."""
        mem = getattr(self, "error_memory", None)
        if mem is None or leg.target_world is None:
            return
        tx, ty = leg.target_world
        th = leg.target_theta
        along = (tx - wx) * math.cos(th) + (ty - wy) * math.sin(th)
        mode = "re" if leg.reverse else ("reto" if leg.straight else
                                         ("relativo" if leg.relative else "goto"))
        mem.observe_shortfall(mode, along)

    def _apply_memory_feed_forward(self, wx, wy, wth):
        """ERROR_MEMORY_APPLY: add to the belief the heading/scale error the
        memory expects from the motion since the last arrival. Returns the
        belief after it."""
        mem = getattr(self, "error_memory", None)
        if mem is None or not mem.apply or self.mirror is None:
            return wx, wy, wth
        px, py = mem.pending_xy
        if (math.hypot(px, py) < ERROR_MEMORY_MIN_APPLY_M
                and abs(math.degrees(mem.pending_th)) < ERROR_MEMORY_MIN_APPLY_DEG):
            return wx, wy, wth
        dx, dy, dth = mem.take_pending()
        dx, dy, dth = self._apply_correction(pm.Measurement(
            "memoria", [], (dx, dy, dth), note="extrapolado"), wx, wy, wth)
        vlog("memoria", f"crenca extrapolada ({dx * 100:+.1f}, {dy * 100:+.1f}) cm "
                        f"{math.degrees(dth):+.2f} deg")
        wx, wy, wth = wx + dx, wy + dy, wth + dth
        self.mirror.apply_world_pose(wx, wy, wth)
        self.last_world_pose = (wx, wy, wth)
        self._update_kart_view(wx, wy, wth)
        return wx, wy, wth

    def _arm_sonar(self, fix):
        """SONAR_CONE_MODEL: the session checks big residuals against the
        cone, and (POSE_FUSION) gates them by the belief's sigma along each
        beam instead of the fixed limits only (runner/sonar_cone.py)."""
        fix.cone = SONAR_CONE_MODEL
        est = getattr(self, "pose_estimator", None)
        if SONAR_CONE_MODEL and POSE_FUSION_ENABLED and est is not None:
            fix.belief_sigma = lambda beam: est.sigma_along(pm.fwd(beam))
        return fix

    def _fusion_due(self, kind) -> bool:
        """POSE_FUSION_ADAPTIVE_CADENCE: the line fit is due early when the
        heading sigma passed FUSION_LINE_FIT_SIGMA_DEG, the camera when the
        position sigma passed FUSION_CAMERA_SIGMA_M."""
        est = getattr(self, "pose_estimator", None)
        if not (POSE_FUSION_ENABLED and POSE_FUSION_ADAPTIVE_CADENCE) or est is None:
            return False
        if kind == "reta":
            due = est.sigma_th_deg > FUSION_LINE_FIT_SIGMA_DEG
        else:
            due = est.sigma_xy_m > FUSION_CAMERA_SIGMA_M
        if due:
            vlog("fusao", f"{kind} devida pela incerteza ({est.describe()})")
        return due

    def _line_fit_rows(self, fix, res, th0):
        """The line fit's result as estimator rows: heading (sigma from the
        lines' rms over the run), lateral at the last stop, longitudinal."""
        rows = []
        good = [sd for sd in res.sides if sd.usable]
        if res.heading is not None and good:
            p0, p1 = fix.stops[0].pose, fix.stops[-1].pose
            span = max(math.hypot(p1[0] - p0[0], p1[1] - p0[1]), 0.05)
            n = max(len(fix.stops), 2)
            rms = max(max(sd.rms or 0.0 for sd in good), 0.003)
            sig = rms * math.sqrt(12.0 / n) / span / math.sqrt(len(good))
            sig = max(sig, math.radians(FUSION_SIGMA_LINE_TH_MIN_DEG))
            rows.append(pm.Row(pm.HEADING, res.heading, sig, "th"))
        if LINE_FIT_APPLY_LATERAL and res.lateral is not None:
            rows.append(pm.Row(pm.left(th0), res.lateral, FUSION_SIGMA_LINE_LAT_M, "lat"))
        if LINE_FIT_APPLY_LONGITUDINAL and res.longitudinal is not None:
            rows.append(pm.Row(pm.fwd(th0), res.longitudinal, FUSION_SIGMA_LINE_LONG_M,
                               "long"))
        return rows

    def _apply_camera_rows(self, source, rel, th, a, b, psi, base):
        """A camera step (a along the capture heading, b to its left, psi) as
        estimator rows, applied at the capture sample. Returns the (a, b, psi)
        actually applied, in the same frame, for the callers' bookkeeping."""
        # Only the components the camera actually moved: a zero here is "not
        # applied" (unobservable, capped, gated), not "measured zero".
        rows = []
        if a:
            rows.append(pm.Row(pm.fwd(th), a, FUSION_SIGMA_CAMERA_M, "long"))
        if b:
            rows.append(pm.Row(pm.left(th), b, FUSION_SIGMA_CAMERA_M, "lat"))
        if psi:
            rows.append(pm.Row(pm.HEADING, psi, math.radians(FUSION_SIGMA_CAMERA_DEG), "th"))
        lx, ly = pm.local_to_world(th, a, b)
        wx, wy, wth = base
        dx, dy, dth = self._apply_correction(pm.Measurement(
            source, rows, (lx, ly, psi), rel=rel, base=base), wx, wy, wth)
        along, lateral = pm.world_to_local(th, dx, dy)
        return along, lateral, dth

    def _update_kart_view(self, wx, wy, wth):
        rf, cf = cop.world_to_cell(self.origin, self.cell_length, wx, wy)
        px, py = self.view.center_f(rf, cf)
        self.kart_view.set_offset(px, py)
        self.kart_view.set_rotation(world_theta_to_grid_heading(wth))

    def _leg_target(self, to_cell, mode=None):
        """The absolute destination for a leg ending on `to_cell`, in the two
        frames `Leg` needs it in: (world_xy, odom_xyth_deg).

        The world pair is the cell's exact center (`cell_to_world` of an integer
        cell IS the center -- see its docstring and `world_to_cell`, its exact
        inverse). The odom triple is that same point expressed in the kart's
        odometry frame, which is the only frame the kart's `goto` understands.

        Recomputed per leg rather than cached with the plan, because the
        transform depends on `mirror.initial`, and `range_fix` moves that
        anchor mid-run (`shift_anchor`). A target converted once, before a
        correction landed, would aim at where the cell center USED to be
        believed to be -- quietly re-introducing exactly the error the
        correction just removed.

        Returns (None, None) when the conversion is not available yet (no
        telemetry reference), which makes `Leg` fall back to the relative
        turn-then-drive hop rather than aim at an unknown point.
        """
        tx, ty, _ = cop.cell_to_world(self.origin, self.cell_length, to_cell)
        if self.mirror is None or self.odom_ref is None:
            return None, None
        # The heading is commanded too: goto's third phase settles it gyro-
        # closed when a gyro is present, which beats this side's open-loop
        # turn chunks at the same job. `to_cell` may be several cells down a
        # straight run, so it is the run's heading, not a neighbour's.
        heading = run_heading(self.plan_path[self.plan_index], to_cell)
        wth_target = grid_heading_to_world_theta(heading)
        # ERROR_MEMORY_APPLY: aim past the centre by what this leg mode
        # systematically stops short (runner/error_memory.py).
        mem = getattr(self, "error_memory", None)
        ext = mem.shortfall(mode) if (mem is not None and mode is not None) else 0.0
        if mode is not None:
            self._leg_ext = ext
        if ext:
            tx, ty = tx + ext * math.cos(wth_target), ty + ext * math.sin(wth_target)
        ox, oy, oth = self.mirror.odom_target(self.odom_ref, tx, ty, wth_target)
        return (tx, ty), (ox, oy, oth)

    # ---- camera pose fix: the SMALL corrections, after the big ones -------
    #
    # Two scales of correction share every cell boundary:
    #
    #   big    Recenter (longitudinal) and, when due, the closest obstacle
    #          reference or the sweep (lateral). Sonar-based, turn the kart,
    #          move it physically, resolve centimetres -- and measured on the
    #          real tcc.maze good for ~3 full 12-15 cell runs before the
    #          error left over builds up enough to matter.
    #   small  The camera: millimetres, from images, without moving the kart.
    #          It mops up what the sonar correctors leave behind (their 1 cm
    #          quantisation, the 2-3 cm thresholds below which they do not act,
    #          the heading error of their own +-90 deg turns).
    #
    # So the camera runs LAST, once every sonar session of the boundary is
    # over: what it measures is the pose the next leg actually starts from,
    # turns included. And it only applies what is small
    # (CAMERA_FIX_SMALL_*). A camera reading bigger than that is the big
    # correctors' job, not something to apply from one look: the belief is
    # left alone and the next big correction is made due right away
    # (CAMERA_FIX_ESCALATES).
    def _camera_ready(self) -> bool:
        return (self.camera_calib is not None and self.camera_stream is not None
                and self.mirror is not None and self.odom_ref is not None)

    def _make_camera_fix(self, purpose: str) -> CameraFix:
        # The wall model is rebuilt per fix so it carries the discoveries made
        # so far -- only ever as vetoes, never as evidence (see wall_world.py).
        world = build_wall_world(self.view, self.origin, self.cell_length,
                                 inset=self.camera_calib.wall_inset_m,
                                 box_height=self.camera_calib.box_height_m)
        dump = os.path.join(_LOG_DIR, "camera") if CAMERA_FIX_DEBUG_DUMP else None
        return CameraFix(self.camera_calib, self.camera_geoms, self.camera,
                         self.camera_stream, self.link, world, self.odom_ref,
                         purpose=purpose, dump_dir=dump)

    def camera_fix_dry_run(self) -> bool:
        """`camfix`: one measurement at the current pose, nothing applied --
        for checking the camera on the bench without letting it touch a run."""
        if self.phase != "live" or not self._camera_ready():
            print("[ERROR] camfix: so ao vivo, com a camera configurada")
            return False
        if any(s is not None for s in (self.leg, self.recenter, self.sweep,
                                       self.side_ref, self.side_sonar, self.camera_fix,
                                       self.center_move, self.safety_check)):
            print("[ERROR] camfix: espere o kart parar (perna/correcao em curso)")
            return False
        self.camera_fix = (self._make_camera_v2("manual", act=False) if CAMERA_V2_ENABLED
                           else self._make_camera_fix("manual"))
        return True

    def _replace_views(self, wx, wy, wth):
        """Re-place both views right after a correction, so it shows at the
        boundary instead of as a jump on the next telemetry frame."""
        self.mirror.apply_world_pose(wx, wy, wth)
        self.last_world_pose = (wx, wy, wth)
        self._update_kart_view(wx, wy, wth)

    def _next_turn_deg(self, wth: float) -> float:
        """In-place turn the next leg starts with, from the current heading."""
        if not self.plan_path or self.plan_index + 1 >= len(self.plan_path):
            return 0.0
        nxt = grid_heading_to_world_theta(heading_between(
            self.plan_path[self.plan_index], self.plan_path[self.plan_index + 1]))
        return math.degrees(abs(wrap(nxt - wth)))

    def _begin_arrival(self, kind: str, wx, wy, wth):
        """Open the correction chain of one boundary. Recenter first, always;
        the big lateral corrector and the camera follow (_continue_arrival).
        Before the first leg (START) only the camera runs: the operator has
        just placed the kart, and there is no drift yet for the sonar to
        find. ERROR_MEMORY_APPLY: the belief first gets the error the memory
        expects from the motion since the last arrival."""
        wx, wy, wth = self._apply_memory_feed_forward(wx, wy, wth)
        self._arrival = {"kind": kind, "cell": self._nearest_cell(wx, wy),
                         "t0": time.monotonic()}
        if kind == START:
            self._arrival["camera_started"] = True
            if not self._camera_ready():
                self._arrival = None
            elif CAMERA_V2_ENABLED:
                if not (CAMERA_V2_AT_START and self._start_camera_v2(START, wx, wy, wth)):
                    self._arrival = None
            else:
                self.camera_fix = self._make_camera_fix(START)
            return
        if is_fast() and FAST_SKIP_RECENTER:
            # The front sonar corrects the belief in the sonar session and the
            # next leg's absolute goto closes the gap: no physical recentring.
            vlog("rapido", f"em {self._nearest_cell(wx, wy)}: sem recentragem fisica")
            self._start_lateral(wx, wy, wth)
            self._continue_arrival()
            return
        self._start_recenter(wx, wy, wth)

    def _continue_arrival(self):
        """Hand the boundary to the camera once every sonar session of it is
        over -- called after each of them polls. Once per boundary."""
        arr = self._arrival
        if (arr is None or arr.get("camera_started") or self.recenter is not None
                or self.side_sonar is not None
                or self.sweep is not None or self.side_ref is not None):
            return
        arr["camera_started"] = True
        if not self._camera_ready():
            return
        if CAMERA_V2_ENABLED:
            pose = getattr(self, "last_world_pose", None)
            if pose is not None and not self._start_camera_v2(MEASURE, *pose):
                # Not measuring here: the quick look forward instead.
                self._start_safety_check()
        else:
            self.camera_fix = self._make_camera_fix(MEASURE)

    # ---- camera safety check (runner/camera_safety.py) -----------------------
    #
    # At every boundary the scheduled fix does not run at: one look forward
    # with the head where it already is. Past the safety margin, the full fix
    # runs right there -- due or not, cancelling a postponed one, and
    # restarting the interval like any other fix.
    def _start_safety_check(self):
        if not CAMERA_SAFETY_ENABLED or not self._camera_ready():
            return
        world = build_wall_world(self.view, self.origin, self.cell_length,
                                 inset=self.camera_calib.wall_inset_m,
                                 box_height=self.camera_calib.box_height_m)
        self.safety_check = CameraSafetyCheck(self.camera_calib, self.camera,
                                              self.camera_stream, self.link, world,
                                              self.odom_ref)

    def _poll_safety_check(self, drive_tel, odom, wx, wy, wth):
        check = self.safety_check
        if check.poll(drive_tel, odom, wx, wy, wth) == "pending":
            self.status = f"checagem da camera: {check.status}"
            return
        self.safety_check = None
        res = check.result
        self.safety_checks_done += 1
        self.last_safety_summary = res.summary()
        if self._arrival is not None:
            self._arrival["safety"] = res
        since = self._cells_since_correction
        forced = (not res.triggers and res.outcome == SAFETY_INCONCLUSIVE
                  and CAMERA_SAFETY_FORCE_AFTER_CELLS > 0
                  and (since is None or since >= CAMERA_SAFETY_FORCE_AFTER_CELLS))
        if not res.triggers and not forced:
            print(f"[INFO] checagem da camera ({res.duration_s:.1f} s): {res.summary()}")
            return
        self.safety_triggers += 1
        self._cancel_camera_next("checagem de seguranca")
        cell = self._nearest_cell(wx, wy)
        face, _q = best_heading(self.view, cell, self._here_headings(wth))
        if face is None:
            face = snap_to_axis(wth)
        if forced:
            ago = "nenhuma ainda" if since is None else f"a ultima ha {since} celula(s)"
            print(f"[WARN] checagem da camera inconclusiva e sem correcao recente ({ago}) -- "
                  f"{res.summary()} -- forcando a correcao da camera em {cell} virado para "
                  f"{heading_deg(face)} deg")
            self.last_camera_summary = f"checagem inconclusiva: correcao forcada em {cell}"
        else:
            print(f"[WARN] checagem da camera: FORA da margem de seguranca -- {res.summary()} "
                  f"-- rodando a correcao da camera em {cell} virado para "
                  f"{heading_deg(face)} deg")
            self.last_camera_summary = f"checagem fora da margem: corrigindo em {cell}"
        if self._arrival is not None:
            self._arrival["safety_forced"] = forced
        locked = self._camera_turn_lock(wth)
        if locked is not None:
            print(f"[INFO] camera v2 (seguranca) travada em {cell}: {locked}")
            return
        if CAMERA_V2_LOCK_ON_TURN:
            face = snap_to_axis(wth)
        self.camera_fix = self._make_camera_v2(SAFETY, face_theta=face)

    def _note_big(self, kind: str, shift_m: float):
        """Record what the big lateral corrector did at this boundary."""
        if self._arrival is not None:
            self._arrival["big"] = kind
            self._arrival["big_shift"] = shift_m

    def _lateral_offset_after(self, res, cell) -> float:
        """Lateral offset of the CORRECTED pose from the cell centre, along the
        left normal of the capture heading."""
        fit = res.fit
        x0, y0, th0 = res.capture_pose
        c, s = math.cos(th0), math.sin(th0)
        a = fit.longitudinal or 0.0
        b = fit.lateral or 0.0
        px, py = x0 + c * a - s * b, y0 + s * a + c * b
        cx, cy, _ = cop.cell_to_world(self.origin, self.cell_length, cell)
        return (px - cx) * -s + (py - cy) * c

    # ---- camera pose fix v2 (runner/camera_fix_v2.py) -----------------------
    #
    # Scheduled like NEXT_BEST_CLOSEST_AS_REFERENCE: due every
    # CAMERA_V2_EVERY_N_CELLS cells, it runs at the current boundary if the
    # cell suits it facing the kart's heading or the next leg's
    # (runner/camera_cells.py); otherwise the first suitable cell within
    # CAMERA_V2_MAX_NEXT_BEST_CELLS on the plan is chosen and the legs are cut
    # so one ends there. Nothing suitable ahead: it runs HERE anyway,
    # facing the least bad of the two headings -- a measurement in a poor
    # place beats letting the error grow for another interval.
    def _make_camera_v2(self, purpose: str, act: bool = True,
                        face_theta: Optional[float] = None) -> CameraFixV2:
        self._camera_world_shift = (0.0, 0.0)
        world = build_wall_world(self.view, self.origin, self.cell_length,
                                 inset=self.camera_calib.wall_inset_m,
                                 box_height=self.camera_calib.box_height_m)
        dump = os.path.join(_LOG_DIR, "camera") if CAMERA_FIX_DEBUG_DUMP else None
        return CameraFixV2(self.camera_calib, self.camera, self.camera_stream,
                           self.link, world, self.odom_ref, purpose=purpose, act=act,
                           on_step=self._apply_camera_v2_step,
                           turn_speed=self.turn_speed, face_theta=face_theta,
                           dump_dir=dump)

    def _here_headings(self, wth):
        """Headings the kart can measure from at this boundary without an extra
        turn: the one it is facing, then the next leg's."""
        out = [snap_to_axis(wth)]
        if self.plan_path:
            for th in path_headings(self.plan_path, self.plan_index):
                if all(abs(math.remainder(th - o, 2 * math.pi)) > 1e-6 for o in out):
                    out.append(th)
        return out

    def _camera_turn_lock(self, wth) -> Optional[str]:
        """Why the camera fix may not run here (CAMERA_V2_LOCK_ON_TURN): the
        next leg starts with a turn. None when it may."""
        if (not CAMERA_V2_LOCK_ON_TURN or not self.plan_path
                or self.plan_index + 1 >= len(self.plan_path)):
            return None
        end = straight_run_end(self.plan_path, self.plan_index, self._leg_max_cells)
        frm, to = self.plan_path[self.plan_index], self.plan_path[end]
        facing = grid_heading_to_world_theta(run_heading(frm, to))
        if self._reverse_leg(end, wth, log=False):
            facing += math.pi
        turn = abs(math.degrees(wrap(facing - wth)))
        if turn < CAMERA_V2_LOCK_TURN_DEG:
            return None
        return f"a proxima perna {frm} -> {to} comeca com giro de {turn:.0f} deg"

    def _camera_headings(self, wth):
        """Headings the camera may face here: only the kart's own when locked."""
        return [snap_to_axis(wth)] if CAMERA_V2_LOCK_ON_TURN else self._here_headings(wth)

    def _start_camera_v2(self, purpose: str, wx, wy, wth) -> bool:
        """Start the v2 fix here if it is due (or at the start) and this cell
        suits it, postpone it to a suitable cell ahead, or -- due and nothing
        suitable ahead -- run it here anyway. True when it started."""
        cell = self._nearest_cell(wx, wy)
        face, why = None, ""
        if self._camera_distrusted:
            vlog("camera", "desligada (inseriu erro que os sonares desfizeram)")
            return False
        if self._camera_next is not None:
            index, target, theta = self._camera_next
            if self.plan_index < index:
                return False                    # not there yet: the leg ends there
            self._camera_next = None
            if self.plan_index == index and self.plan_path[index] == target:
                face, why = theta, "celula boa escolhida antes"
        elif (purpose != START and self._cells_since_camera < CAMERA_V2_EVERY_N_CELLS
              and not self._fusion_due("camera")):
            return False
        locked = self._camera_turn_lock(wth)
        if locked is not None:
            self.last_camera_summary = f"travada em {cell}: {locked} -- continua devida"
            print(f"[INFO] camera v2 ({purpose}) {self.last_camera_summary}")
            vlog("camera", f"travada em {cell}: {locked}")
            return False
        if CAMERA_V2_LOCK_ON_TURN and face is not None:
            face = snap_to_axis(wth)            # never a turn to face something else
        if face is None:
            theta, quality = best_heading(self.view, cell, self._camera_headings(wth))
            if quality is None:
                return False
            if quality.ok:
                face, why = theta, "celula boa"
            elif purpose == START:
                self.last_camera_summary = (f"inicio: {cell} ruim para a camera "
                                            f"({quality.reason}); primeira medida em "
                                            f"{CAMERA_V2_EVERY_N_CELLS} celulas")
                print(f"[INFO] camera v2 {self.last_camera_summary}")
                return False
            else:
                found = find_camera_cell(self.view, self.plan_path, self.plan_index,
                                         CAMERA_V2_MAX_NEXT_BEST_CELLS,
                                         straight_only=CAMERA_V2_LOCK_ON_TURN)
                if found is not None:
                    index, th = found
                    self._camera_next = (index, self.plan_path[index], th)
                    self.last_camera_summary = (
                        f"devida; adiada para {self.plan_path[index]} virado para "
                        f"{heading_deg(th)} deg ({cell}: {quality.reason})")
                    print(f"[INFO] camera v2 {self.last_camera_summary} "
                          f"-- a perna termina la, sem parar antes")
                    return False
                face = theta
                why = (f"sem celula boa nas proximas {CAMERA_V2_MAX_NEXT_BEST_CELLS}, "
                       f"medindo assim mesmo: {quality.reason}")
        turn = math.degrees(math.remainder(face - wth, 2 * math.pi))
        vlog("camera", f"{purpose}: mede em {cell} virado para {heading_deg(face)} deg "
                       f"({why}), giro antes {turn:+.1f} deg")
        self.last_camera_summary = (f"medindo em {cell} virado para {heading_deg(face)} deg "
                                    f"({why})")
        print(f"[INFO] camera v2 ({purpose}): {self.last_camera_summary}"
              + (f" -- girando {turn:+.0f} deg antes" if abs(turn) >= 1.0 else ""))
        self.camera_fix = self._make_camera_v2(purpose, face_theta=face)
        return True

    def _cancel_camera_next(self, why):
        if self._camera_next is not None:
            print(f"[INFO] camera v2 adiada para {self._camera_next[1]} cancelada ({why}) "
                  f"-- continua devida")
            self._camera_next = None

    def _apply_camera_v2_step(self, rel, capture_pose, a, psi, b=0.0):
        """Re-anchor the belief by `a` along the capture heading, `b` to its
        left and `psi` of heading (CameraFixV2 then turns the kart back onto
        the axis, or toward the centre line when `b` moved it off)."""
        x0, y0, th0 = self.mirror.world_pose_of(rel)
        a, b, psi = self._apply_camera_rows("camera v2", rel, capture_pose[2], a, b, psi,
                                            (x0, y0, th0))
        c, s = math.cos(capture_pose[2]), math.sin(capture_pose[2])
        corrected = (x0 + c * a - s * b, y0 + s * a + c * b, th0 + psi)
        cx, cy = self._camera_world_shift
        self._camera_world_shift = (cx + c * a - s * b, cy + s * a + c * b)
        if self._arrival is not None:
            pa, pb, ppsi = self._arrival.get("applied", (0.0, 0.0, 0.0))
            self._arrival["applied"] = (pa + a, pb + b, ppsi + psi)
        self._replace_views(*corrected)

    def _poll_camera_v2(self, drive_tel, odom, wx, wy, wth):
        fix = self.camera_fix
        outcome = fix.poll(drive_tel, odom, wx, wy, wth)
        if outcome == "pending":
            self.status = f"camera v2: {fix.status}"
            return
        self.camera_fix = None
        res = fix.result
        self.last_camera_summary = res.summary()
        if fix.purpose == "manual":
            print(f"[INFO] camfix v2 (so medida, nada aplicado): {res.summary()}")
            for line in fix.group_lines():
                print(f"       {line}")
            return
        # Ran (whatever came of it): the interval restarts, as after a
        # postponed closest obstacle reference.
        self._cells_since_camera = 0
        if self._arrival is not None:
            self._arrival["camera_v2"] = res
        applied = bool(res.applied_long or res.applied_yaw or res.applied_lat
                       or res.turned_deg)
        if applied:
            self.camera_fixes_done += 1
        if applied or res.outcome in (V2_ACCEPTED, V2_CORRECTED):
            self._cells_since_correction = 0
        print(f"[INFO] camera v2 ({fix.purpose}): {res.summary()}")
        if (applied and CAMERA_V2_SONAR_CHECK and SIDE_SONAR_ENABLED
                and self.link is not None):
            # Every camera correction is checked by all the sonars right away:
            # what they correct next is compared with what the camera applied.
            sx, sy = self._camera_world_shift
            vlog("camera", f"aplicou ({sx * 100:+.1f}, {sy * 100:+.1f}) cm, girou "
                           f"{res.turned_deg:+.1f} deg -> varredura dos sonares para conferir")
            self._camera_check_shift = (sx, sy)
            self.side_sonar = SonarFix(self.view, self.origin, self.cell_length,
                                       self.link, wx, wy, wth,
                                       turn_speed=self.turn_speed, purpose=AFTER_CAMERA,
                                       service=getattr(self, "sonar_service", None))
            self._arm_sonar(self.side_sonar)

    def _poll_camera_fix(self, drive_tel, odom, wx, wy, wth):
        fix = self.camera_fix
        if isinstance(fix, CameraFixV2):
            self._poll_camera_v2(drive_tel, odom, wx, wy, wth)
            return
        outcome = fix.poll(drive_tel, odom, wx, wy, wth)
        if outcome == "pending":
            self.status = f"camera: {fix.status}"
            return
        self.camera_fix = None
        res = fix.result
        self.last_camera_summary = res.summary()
        if fix.purpose == "manual":
            print(f"[INFO] camfix (so medida, nada aplicado): {res.summary()}")
            return

        arrival = self._arrival if self._arrival is not None else {}
        cell = arrival.get("cell", self._nearest_cell(wx, wy))
        arrival["verify" if fix.purpose == VERIFY else "camera"] = res
        fit = res.fit
        offset = (self._lateral_offset_after(res, cell)
                  if fit is not None and fit.lateral is not None else 0.0)
        at_goal = not self.plan_path or self.plan_index + 1 >= len(self.plan_path)
        decision = plan_after_camera(fit, offset, fix.purpose,
                                     self._next_turn_deg(wth), at_goal)
        print(f"[INFO] camera ({fix.purpose}): {res.summary()}")
        if decision.applies:
            print(f"[INFO] camera: passo aplicado long {decision.longitudinal * 100:+.1f} cm, "
                  f"lat {decision.lateral * 100:+.1f} cm, "
                  f"yaw {math.degrees(decision.yaw):+.2f} deg")
        wx, wy, wth = self._apply_camera_fix(res, decision.longitudinal,
                                             decision.lateral, decision.yaw, odom)
        if decision.applies or (decision.escalate and any(decision.fallback)):
            self.camera_fixes_done += 1          # boundaries corrected, not calls

        if decision.escalate:
            arrival["escalated"] = True
            started = False
            if CAMERA_FIX_ESCALATES:
                # Due NOW: the boundary is still open (the camera is part of
                # it), so the big corrector can run right here.
                self._cells_since_sweep = max(self._cells_since_sweep,
                                              SWEEP_EVERY_N_LEGS)
                started = self._start_sweep(wx, wy, wth)
            if started:
                print("[INFO] camera: translacao grande demais para a camera -- "
                      "correcao grande agora")
                return
            # No big corrector here (no usable side wall, or a better one
            # scheduled ahead): the camera's own range, clamped, rather than a
            # known error left standing until the next boundary.
            lng, lat = decision.fallback
            print(f"[INFO] camera: translacao grande e sem correcao grande aqui -- "
                  f"aplicando so {lat * 100:+.1f} cm lat / {lng * 100:+.1f} cm long")
            self._apply_camera_fix(res, lng, lat, 0.0, odom)
            return

        if decision.move:
            self.center_move = CenterMove(self.link, self.mirror, self.odom_ref,
                                          self.view, self.origin, self.cell_length,
                                          cell, snap_to_axis(wth),
                                          mode=CAMERA_FIX_MOVE_MODE)
            arrival["moved"] = True
            arrival["move_mode"] = self.center_move.mode
            print(f"[INFO] camera: kart a {offset * 100:+.1f} cm do eixo -- "
                  f"centralizando ({self.center_move.mode})")

    def _apply_camera_fix(self, res, a, b, psi, odom):
        """Re-anchor the belief by (a along, b left, psi) in the capture
        heading's frame -- the amounts arrival_policy decided. Returns the
        corrected pose.

        Through `reanchor`, not `shift_anchor`: the yaw is corrected too, and a
        heading change must rotate every FUTURE relative motion about the
        CAPTURE point -- the pose all three components were measured at. It
        composes: a second call (the escalation fallback) re-anchors from the
        pose the first one left, at the same capture sample.
        """
        if res.capture_pose is not None and (a or b or psi):
            psi *= CAMERA_FIX_YAW_GAIN
            x0, y0, th0 = self.mirror.world_pose_of(res.capture_rel)
            a, b, psi = self._apply_camera_rows("camera v1", res.capture_rel,
                                                res.capture_pose[2], a, b, psi,
                                                (x0, y0, th0))
            if self._arrival is not None:
                pa, pb, ppsi = self._arrival.get("applied", (0.0, 0.0, 0.0))
                self._arrival["applied"] = (pa + a, pb + b, ppsi + psi)
        if odom is None:
            return self.last_world_pose
        wx, wy, wth = self.mirror.world_pose(odom, self.odom_ref)
        self._replace_views(wx, wy, wth)
        return wx, wy, wth

    def _poll_center_move(self, drive_tel, wx, wy, wth):
        outcome = self.center_move.poll(drive_tel, wx, wy)
        if outcome == "pending":
            self.status = f"centralizando: {self.center_move.status}"
            return
        status = self.center_move.status
        self.center_move = None
        if self._arrival is not None:
            self._arrival["move_blocked"] = outcome == "blocked"
        if outcome == "blocked":
            print(f"[WARN] centralizacao: {status}")
        elif CAMERA_FIX_REVERIFY and self._camera_ready():
            self.camera_fix = self._make_camera_fix(VERIFY)

    @staticmethod
    def _sonar_row(side, row):
        """The sonar session's CSV columns, added to `row`."""
        shift = side.anchor_shift
        row.update(side_ok="1" if side.lateral_ok else "0",
                   side_used="+".join(f"{label.split()[0]}:{r.tag}"
                                      for label, r in side.used),
                   side_shift_cm=_cm(math.hypot(*shift) if shift else None),
                   side_summary=side.summary())
        return row

    def _save_memory(self):
        try:
            self.error_memory.save()
        except OSError as e:
            print(f"[WARN] memoria de erros nao salva: {e}")

    def _finalize_arrival(self):
        if getattr(self, "error_memory", None) is not None:
            self._save_memory()
        """Close the boundary: one CSV row with what every corrector did and
        the camera's estimate of how far from the cell centre the kart was
        after the sonar correctors -- the residual the camera exists for."""
        arr, self._arrival = self._arrival, None
        if arr is None or self.arrival_log is None:
            return
        cell = arr["cell"]
        cx, cy, _ = cop.cell_to_world(self.origin, self.cell_length, cell)
        row = {"t": time.strftime("%H:%M:%S"), "kind": arr["kind"],
               "cell": f"{cell[0]}_{cell[1]}",
               "duration_s": f"{time.monotonic() - arr['t0']:.1f}",
               "big_used": arr.get("big", ""),
               "big_shift_cm": _cm(arr.get("big_shift")),
               "cam_escalated": "1" if arr.get("escalated") else "",
               "moved": "1" if arr.get("moved") else "",
               "move_mode": arr.get("move_mode", ""),
               "move_blocked": "1" if arr.get("move_blocked") else ""}
        first, last, moves = arr.get("recenter", (None, None, ""))
        row.update(recenter_first_cm=_cm(first), recenter_last_cm=_cm(last),
                   recenter_moves=moves)
        side = arr.get("side_sonar")
        if side is not None:
            self._sonar_row(side, row)
        check = arr.get("cam_check")
        if check is not None:
            norm, undone, verdict = check
            row.update(cam_shift_cm=_cm(norm),
                       cam_sonar_undo_pct="" if undone is None else f"{undone * 100:.0f}",
                       cam_sonar_check=verdict)
        applied = arr.get("applied")
        if applied is not None:
            row.update(cam_applied_long_cm=_cm(applied[0]),
                       cam_applied_lat_cm=_cm(applied[1]),
                       cam_applied_yaw_deg=_deg(applied[2]))
        res = arr.get("camera")
        if res is not None:
            row.update(cam_outcome=res.outcome, cam_reason=res.reason)
        v2 = arr.get("camera_v2")
        if v2 is not None:
            row.update(cam_outcome=v2.outcome, cam_reason=v2.summary())
            if v2.iterations:
                last = v2.iterations[-1]
                row.update(cam_long_cm=_cm(last.long), cam_lat_cm=_cm(last.lat),
                           cam_yaw_deg=_deg(last.yaw), cam_std_long_cm=_cm(last.std[1]),
                           cam_std_yaw_deg=_deg(last.std[0]), cam_hits=last.n_points,
                           cam_rms_px=f"{last.rms_px:.2f}")
        if res is not None and res.fit is not None and res.capture_pose is not None:
            fit = res.fit
            x0, y0, th0 = res.capture_pose
            row.update(heading_deg=f"{math.degrees(th0):.1f}",
                       cam_views="+".join(fit.views), cam_hits=fit.n_hits,
                       cam_rms_px=f"{fit.rms_px:.2f}" if math.isfinite(fit.rms_px) else "",
                       cam_long_cm=_cm(fit.longitudinal), cam_lat_cm=_cm(fit.lateral),
                       cam_yaw_deg=_deg(fit.yaw), cam_std_long_cm=_cm(fit.std[0]),
                       cam_std_lat_cm=_cm(fit.std[1]), cam_std_yaw_deg=_deg(fit.std[2]))
            ax = snap_to_axis(th0)
            ca, sa = math.cos(ax), math.sin(ax)
            c, s = math.cos(th0), math.sin(th0)
            a, b = fit.longitudinal, fit.lateral
            px = x0 + c * (a or 0.0) - s * (b or 0.0)
            py = y0 + s * (a or 0.0) + c * (b or 0.0)
            along = (px - cx) * ca + (py - cy) * sa
            across = (px - cx) * -sa + (py - cy) * ca
            err_long = along if a is not None else None
            err_lat = across if b is not None else None
            row["err_long_cm"] = _cm(err_long)
            row["err_lat_cm"] = _cm(err_lat)
            if err_long is not None and err_lat is not None:
                row["err_xy_cm"] = _cm(math.hypot(err_long, err_lat))
        verify = arr.get("verify")
        if verify is not None:
            row["verify_outcome"] = verify.outcome
            if verify.fit is not None:
                row["verify_lat_cm"] = _cm(verify.fit.lateral)
                row["verify_yaw_deg"] = _deg(verify.fit.yaw)
        safety = arr.get("safety")
        if safety is not None:
            row.update(safety_outcome=safety.outcome, safety_reason=safety.reason,
                       safety_fit_px=(f"{safety.fit_px:.2f}"
                                      if math.isfinite(safety.fit_px) else ""),
                       safety_matched_pct=(f"{safety.matched * 100:.0f}"
                                           if math.isfinite(safety.matched) else ""),
                       safety_yaw_deg=_deg(safety.yaw), safety_long_cm=_cm(safety.long),
                       safety_lat_cm=_cm(safety.lat),
                       safety_duration_s=f"{safety.duration_s:.1f}")
        self.arrival_log.record(row)

    def _advance(self, drive_tel, wx, wy, wth, odom=None):
        # Any session that may move or turn the kart: the sonars must be read
        # again before the next leg (_start_preleg).
        if any(getattr(self, name, None) is not None
               for name in ("recenter", "sweep", "side_ref", "camera_fix",
                            "center_move")):
            self._sonar_fresh = False
        # The camera fix and the centring move own the kart (and the head)
        # while they run, exactly like the sonar sessions below.
        if self.camera_fix is not None:
            self._poll_camera_fix(drive_tel, odom, wx, wy, wth)
            return
        if self.safety_check is not None:
            self._poll_safety_check(drive_tel, odom, wx, wy, wth)
            return
        if self.center_move is not None:
            self._poll_center_move(drive_tel, wx, wy, wth)
            return
        # A recentring session owns the kart while it runs: it is issuing its
        # own drive_distance commands, so the next leg must not be started on
        # top of them. Checked before anything else for that reason.
        # Each sonar session, once over, hands the boundary on to the camera
        # (_continue_arrival) -- the camera always looks last.
        if self.recenter is not None:
            self._poll_recenter(drive_tel, wx, wy, wth)
            self._continue_arrival()
            return
        # Same exclusivity as recentring, and for the same reason: a sweep is
        # issuing its own turns, so no leg may start on top of them.
        if self.line_fit is not None:
            self._poll_line_fit(drive_tel, wx, wy, wth)
            return
        if self.side_sonar is not None:
            self._poll_side_sonar(drive_tel, wx, wy, wth)
            self._continue_arrival()
            return
        if self.sweep is not None:
            self._poll_sweep(drive_tel, wx, wy, wth)
            self._continue_arrival()
            return
        if self.side_ref is not None:
            self._poll_side_ref(drive_tel, wx, wy, wth)
            self._continue_arrival()
            return

        # Stopped short of a suspect: parked until the steady check settles
        # it, and only then the usual arrival work (recentre -> sweep). Before
        # the replan on purpose -- a confirmed obstacle is what asks for it.
        if self.leg is None and self._suspect is not None:
            if self._hold_for_suspect():
                self._begin_arrival(MEASURE, wx, wy, wth)
            return

        if self.leg is None:
            # Every correction of the last boundary has finished by now (each
            # returned above while it ran), so this is where it is logged.
            if self._arrival is not None:
                self._finalize_arrival()
            if self._needs_start_fix:
                # Before the first leg: correct the operator's placement.
                self._needs_start_fix = False
                self._begin_arrival(START, wx, wy, wth)
                if self.camera_fix is not None:
                    return
            if (self.replan_requested
                    or self._rl_recovered(self._nearest_cell(wx, wy))):
                self._replan_live(self._nearest_cell(wx, wy))
                if self.state != "running":
                    return
            if not self.plan_path or self.plan_index + 1 >= len(self.plan_path):
                if (self.state != "idle" and self.arrival_log is not None
                        and self.arrival_log.rows):
                    print(f"[INFO] chegadas: {self.arrival_log.summary()}")
                self.state = "idle"
                reached = self.plan_path[-1] if self.plan_path else "?"
                self.status = f"GOAL alcancado em {reached}"
                return
            frm = self.plan_path[self.plan_index]
            # A straight stretch is one leg: one goto to the far centre, no
            # stop on the cells in between (see LEG_MAX_CELLS; 1 while a
            # postponed side reference is still ahead).
            end = straight_run_end(self.plan_path, self.plan_index, self._leg_max_cells)
            if self._camera_next is not None:
                # The camera only needs the kart AT its chosen cell: cut the leg
                # there instead of stopping at every cell on the way -- each
                # extra stop is a Recenter (and a side reference, when due)
                # that simple-features would not have made.
                end = min(end, max(self.plan_index + 1, self._camera_next[0]))
            to = self.plan_path[end]

            # Gate AFTER recentring/sweep (they returned above) and the replan,
            # so the operator releases the leg that will really be driven, from
            # the corrected pose. The goal check above is before this on
            # purpose: nothing to confirm once the run is over.
            if self.should_wait and not self._step_released:
                self._waiting_to_step = True
                self.status = f"[PASSO] em {frm} -- aperte ENTER para ir a {to}"
                return
            # Every turn and every leg start gets a sonar measurement: the
            # leg's turn is made here, measured, and the leg starts after.
            reverse = self._reverse_leg(end, wth)
            if self._start_line_fit(frm, to, reverse, wx, wy, wth):
                return
            if self._start_preleg(frm, to, reverse, wx, wy, wth):
                return
            self._waiting_to_step = False
            self._step_released = False

            straight = self._straight_leg(frm, to, reverse, wth)
            if straight and end != self.plan_index + 1:
                end = self.plan_index + 1          # one cell: re-check at the next
                to = self.plan_path[end]

            target_world, odom_target = self._leg_target(
                to, "re" if reverse else ("reto" if straight else "goto"))
            self._sonar_fresh = False
            self._preleg_for = None
            self._line_fit_for = None
            self._leg_t0 = time.monotonic()
            self.leg = Leg(frm, to, wth, self.cell_length,
                           self.turn_speed, self.drive_speed,
                           target_world=target_world,
                           odom_target=odom_target,
                           reverse=reverse,
                           straight=straight)
            if straight:
                print(f"[INFO] {frm} -> {to} RETO (TURNING_IS_UNSAFE: "
                      f"{self._unsafe_text()}) -- sem goto, sem giro")
            if reverse:
                print(f"[INFO] {frm} -> {to} de re (a proxima perna vira 90 deg)")
            vlog("perna", f"{frm} -> {to} ({self.leg.n_cells} celula(s), limite "
                          f"{self._leg_max_cells}) crenca {fmt_pose(wx, wy, wth)}; "
                          f"fase inicial {self.leg.phase}, giro {self.leg._turn_delta:+.1f} deg, "
                          f"alvo {None if target_world is None else tuple(round(v, 3) for v in target_world)}"
                          f"{' DE RE' if reverse else ''}{' RETO' if straight else ''}")

            self.status = (f"{frm} -> {to}" + (" (de re)" if reverse else "")
                           + (" (reto: TURNING_IS_UNSAFE)" if straight else ""))
            if self._on_bfs_fallback:
                self.status += "   [BFS: o RL entrou em loop]"

            return

        outcome = self.leg.poll(self.link, drive_tel, wx, wy)
        if outcome == "pending":
            return
        # Reversed or not, it is the last leg now: never two reverse in a row.
        self._last_leg_reversed = self.leg.reverse
        seen = self.leg._seen_active
        vlog("perna", f"{self.leg.from_cell} -> {self.leg.to_cell}: {outcome}, faltou "
                      f"{(self.leg.shortfall or 0.0) * 100:.1f} cm, goal_active visto={seen}, "
                      f"{time.monotonic() - getattr(self, '_leg_t0', time.monotonic()):.1f} s, "
                      f"crenca {fmt_pose(wx, wy, wth)}")
        if outcome == "blocked" and not seen:
            # Judged without ever seeing the move start: whatever the kart is
            # doing now was not accounted for. Stop it before replanning.
            print("[WARN] perna julgada sem ver goal_active -- parando o kart antes de "
                  "replanejar")
            self.link.halt()
        
        if outcome == "arrived":
            self._learn_shortfall(self.leg, wx, wy)
            if IN_MOTION_SONAR_FIT:
                wx, wy, wth = self._in_motion_fit(self.leg, wx, wy, wth)
            self._advance_plan(self.leg.n_cells)
            self.leg = None
            # The kart has driven past whatever it decided to ignore.
            self._dismissed.clear()
            # Cut short in front of a suspect: the hold at the top of this
            # method takes over, and recentres once the suspect is settled.
            if self._suspect is not None:
                return
            # Correct HERE, between legs: the kart is stationary, the odometry
            # has settled, and the next leg is only built once the chain
            # (Recenter -> [sweep | side reference] -> camera) finishes -- so
            # it starts from the corrected position.
            self._begin_arrival(MEASURE, wx, wy, wth)
            return

        # "blocked" -- a holding state, not a dead end: _reconsider_live() will
        # keep re-planning, so this recovers by itself either way. A recorded
        # obstacle gets routed around on the next try; one the sensor never saw
        # (a stall, a slipped wheel) just gets retried until it goes.
        reason = "obstaculo a frente" if self.leg.guard_seen else "parou antes do previsto"
        self.status = (f"[INTERROMPIDO] {self.leg.from_cell} -> {self.leg.to_cell} "
                       f"({reason}, faltou {self.leg.shortfall:.2f} m). "
                       f"Replanejando sozinho...")
        print(f"[WARN] {self.status}")
        self.state = "blocked"
        if getattr(self, "pose_estimator", None) is not None:
            self.pose_estimator.inflate(FUSION_BLOCKED_INFLATE_M)
        guard_seen = self.leg.guard_seen
        self.leg = None
        # A leg that came up short is the case where the pose is MOST suspect --
        # the kart stopped somewhere nobody planned -- and it used to be the one
        # case that got no correction at all, after which `_reconsider_live`
        # replanned from that uncorrected pose.
        #
        # Only when the front guard did NOT trip, though. A guard stop means
        # something unmapped is in the beam, so the reading describes THAT, not
        # the mapped wall the correction raycasts against; range_fix's own
        # MAX_CORRECTION ceiling would mostly reject it, and "mostly" is not a
        # guarantee worth leaning on.
        if not guard_seen:
            self._apply_range_fix(drive_tel, wx, wy, wth)

    # ---- rendering ---------------------------------------------------------
    def hud_lines(self):
        video_line = (f"video: {self.camera.video_status()}   "
                      f"cam pan={self.camera.pan_pct}% tilt={self.camera.tilt_pct}%   "
                      f"(arrows=cam, C=centraliza, P=politica RL)", 14, styles.HUDColors.text_dim)
        if self.phase == "setup":
            return [
                (self.status, 18, styles.HUDColors.text),
                video_line,
                ("L-click start   R-click goal   digite 'ok' quando o kart "
                 "REAL estiver posicionado", 16, styles.HUDColors.text_dim),
            ]
        color = {"running": styles.HUDColors.text,
                "idle": styles.HUDColors.text_ok,
                "ready": (styles.HUDColors.text if self.plan_path
                          else styles.HUDColors.text_fail),
                "waiting": styles.HUDColors.text_fail,
                "blocked": styles.HUDColors.text_fail}.get(
            self.state, styles.HUDColors.text)
        second = ""
        if self.last_world_pose is not None:
            x, y, th = self.last_world_pose
            second = f"kart em ({x:+.2f}, {y:+.2f})  heading={math.degrees(th):+.0f} deg"
        if self.obstacles_found:
            second += f"   |  {self.obstacles_found} obstaculo(s) no maze ao vivo"
        third = "L-click novo start   R-click novo goal"
        if self.state == "idle":
            third = "clique numa celula = novo goal (start = onde o kart esta)"
        elif self.state == "ready":
            third = "clique = outro goal   |  digite 'ok' para seguir"
        if self._waiting_to_step:
            third += "   |  ENTER = proximo passo"
        if self.state in ("blocked", "waiting"):
            third += "   (replanejando sozinho; 'resume' esquece tudo de uma vez)"

        # The range fix moves the kart's believed position on its own. Showing
        # what it did -- and, just as importantly, why it declined -- keeps it
        # from being an invisible process nudging the pose behind the operator's
        # back. Slip is on the same line because it is the main reason the fix
        # holds off.
        if self.recenter is not None:
            fix_line = f"recentrando: {self.recenter.status}"
        elif self.side_sonar is not None:
            fix_line = f"sonares: {self.side_sonar.status}"
        elif self.line_fit is not None:
            fix_line = f"reta dos sonares: {self.line_fit.status}"
        elif self.sweep is not None:
            fix_line = f"varredura: {self.sweep.status}"
        elif self.side_ref is not None:
            fix_line = f"referencia lateral: {self.side_ref.status}"
        elif self.last_sweep_summary:
            # The sweep is the only thing correcting the lateral axis, and it
            # runs every few legs rather than continuously, so its last result
            # stays on screen until the next one replaces it.
            fix_line = f"varredura ({self.sweeps_done}x): {self.last_sweep_summary}"
        else:
            fix_line = self.range_fix.status_line()
        if self.line_fit is None and self.last_line_fit_summary:
            fix_line += (f"   |  reta dos sonares ({self.line_fits_done}x): "
                         f"{self.last_line_fit_summary}")
        if self.side_sonar is None and self.last_side_sonar_summary:
            fix_line += (f"   |  sonares ({self.side_sonar_done}x): "
                         f"{self.last_side_sonar_summary}")
        est = getattr(self, "pose_estimator", None)
        if est is not None:
            fix_line += (f"   |  incerteza ({'fusao' if POSE_FUSION_ENABLED else 'sombra'}): "
                         f"{est.describe()}")
        if self._last_slip.get("slipping"):
            fix_line += (f"   |  DERRAPANDO "
                         f"(res {self._last_slip.get('residual_dps', 0):+.0f} deg/s)")
        elif self._last_slip.get("events"):
            fix_line += f"   |  {self._last_slip['events']} derrapagem(ns)"

        lines = [
            (self.status, 18, color),
            video_line,
            (second, 16, styles.HUDColors.text_dim),
            (fix_line, 14, styles.HUDColors.text_dim),
        ]
        # The camera has a line of its own: it runs at every boundary next to
        # (not instead of) the sonar correctors on the line above.
        if self.camera_calib is not None:
            if self.camera_fix is not None:
                cam = f"camera: {self.camera_fix.status}"
            elif self.safety_check is not None:
                cam = f"camera, checagem: {self.safety_check.status}"
            elif self.center_move is not None:
                cam = f"camera, centralizando: {self.center_move.status}"
            else:
                cam = (f"camera ({self.camera_fixes_done}x): "
                       f"{self.last_camera_summary or 'aguardando a primeira medida'}")
                if self.last_safety_summary:
                    cam += (f"  |  checagem ({self.safety_triggers}/{self.safety_checks_done} "
                            f"fora): {self.last_safety_summary}")
            lines.append((cam, 14, styles.HUDColors.text_dim))
        lines.append((third, 16, styles.HUDColors.panel_line))
        return lines

    def render(self,track_gui_keys=False,track_guys_str=None):
        pr.begin_drawing()
        pr.clear_background(styles.HUDColors.background)

        self.view.render()
        if self.plan_path:
            self.view.render_cells(self.plan_path, styles.HUDColors.path_cell)
        if self.visited:
            self.view.render_cells(self.visited, styles.HUDColors.trail_cell, 0.25)

        if self.show_policy:
            self._render_policy()

        if self.phase == "setup" and self.plan_path:
            px, py = self.view.center_f(*self.plan_path[0])
            self.kart_view.set_offset(px, py)
            self.kart_view.set_rotation(self._preview_heading)
            self.kart_view.render()
        
        elif self.phase == "live" and self.last_world_pose is not None:
            self.kart_view.render()
            self._render_uncertainty()

        _hud_lines = self.hud_lines()
        # _hud_lines.append((" "*10,10,pr.WHITE))
        _fmt_str = "Command: "
        if track_gui_keys:
            _fmt_str += track_guys_str
            
        _fmt_current_cmd = (_fmt_str,22,pr.WHITE)
        _hud_lines.append(_fmt_current_cmd)
        self.hud.render(_hud_lines)
        
        pr.end_drawing()

    def _render_uncertainty(self):
        """The estimator's 2-sigma position ellipse around the belief, and a
        +-2 sigma heading wedge (runner/pose_estimator.py)."""
        est = getattr(self, "pose_estimator", None)
        if est is None or self.last_world_pose is None:
            return
        wx, wy, wth = self.last_world_pose

        def px(x, y):
            rf, cf = cop.world_to_cell(self.origin, self.cell_length, x, y)
            return pr.Vector2(*self.view.center_f(rf, cf))

        a, b, ang = est.ellipse(2.0)
        ca, sa = math.cos(ang), math.sin(ang)
        pts = []
        for i in range(33):
            t = 2.0 * math.pi * i / 32
            ex, ey = a * math.cos(t), b * math.sin(t)
            pts.append(px(wx + ca * ex - sa * ey, wy + sa * ex + ca * ey))
        color = styles.HUDColors.policy_arrow
        for p0, p1 in zip(pts, pts[1:]):
            pr.draw_line_v(p0, p1, color)
        reach = 0.6 * self.cell_length
        dth = math.radians(2.0 * est.sigma_th_deg)
        c0 = px(wx, wy)
        for t in (wth - dth, wth + dth):
            pr.draw_line_v(c0, px(wx + reach * math.cos(t), wy + reach * math.sin(t)), color)

    # ---- policy overlay (P) ----------------------------------------------
    def toggle_policy(self) -> bool:
        """P: shows/hides the RL agent's greedy action in every cell. Only an
        RLSolver has a policy; with BFS it stays off."""
        if not hasattr(self.solver, "policy_field"):
            print("[INFO] politica (P): so com --rl")
            return False
        self.show_policy = not self.show_policy
        print(f"[INFO] politica {'ligada' if self.show_policy else 'desligada'}")
        return self.show_policy

    def _policy_kart(self):
        """(cell, direction it entered with) of the kart, for the L arrows."""
        if self.phase == "live" and self.last_world_pose is not None:
            wx, wy, wth = self.last_world_pose
            cell = self._nearest_cell(wx, wy)
            d_in = came_from(self.visited, cell)
            if d_in is None:
                d_in = heading_dir(world_theta_to_grid_heading(wth))
            return cell, d_in
        cell = self.plan_path[0] if self.plan_path else self.start_cell
        return cell, heading_dir(self._preview_heading)

    def _render_policy(self):
        try:
            field = self.solver.policy_field(self.view, self.goal_cell)
        except Exception as e:                      # noqa: BLE001
            print(f"[RL][ERROR] politica: {e} -- desligada")
            self.show_policy = False
            return
        if not field:
            return
        kart_cell, kart_in = self._policy_kart()
        incoming = incoming_dirs(field, kart_cell, kart_in)
        side = float(self.view.cell)
        shapes = {}
        color = styles.HUDColors.policy_arrow
        for cell, d_out in field.items():
            d_in = incoming.get(cell)
            key = (d_out, d_in)
            tris = shapes.get(key)
            if tris is None:
                tris = shapes[key] = arrow_shape(d_out, d_in, side)
            cx, cy = self.view.center_f(*cell)
            for a, b, c in tris:
                pr.draw_triangle(pr.Vector2(cx + a[0], cy + a[1]),
                                 pr.Vector2(cx + b[0], cy + b[1]),
                                 pr.Vector2(cx + c[0], cy + c[1]), color)

    def stop(self):
        if (self.camera_stream is not None
                and self.camera_stream is not getattr(self.camera, "_stream", None)):
            self.camera_stream.stop()
        self.camera.stop()
        if getattr(self, "sonar_service", None) is not None:
            self.sonar_service.stop()
        if self.link is not None:
            self.link.stop()
        if self.arrival_log is not None and self.arrival_log.rows:
            print(f"[INFO] chegadas: {self.arrival_log.summary()}")
        if getattr(self, "error_memory", None) is not None:
            self._save_memory()
            print(f"[INFO] {self.error_memory.describe()}")
        if getattr(self, "pose_estimator", None) is not None and self.pose_estimator.adaptive:
            print(f"[INFO] {self.pose_estimator.trust_line()}")
