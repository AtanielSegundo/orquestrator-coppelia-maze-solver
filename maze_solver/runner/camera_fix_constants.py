"""
Constants of the camera pose fix: v1 (runner/camera_fix.py,
runner/camera_fit.py), v2 (runner/camera_fix_v2.py, runner/edge_match.py,
runner/camera_cells.py) and the safety check (runner/camera_safety.py), plus
the camera hardware defaults the calibration starts from
(runner/camera_setup.py). Everything else the runner tunes is in
runner/constants.py.
"""
from runner.constants import SCAN_FIT_MAX_LATERAL_M

# ---------------------------------------------------------------------------
# Camera pose fix (runner/camera_fix.py, runner/camera_fit.py)
#
# The camera sees where each wall stands on the floor (the floor-contact
# profile, camera_link/contact_profile.py); that moves in the image when the
# kart moves sideways or turns, and the pan servo turns the CAMERA instead of
# the kart to look at the side walls. It resolves millimetres where the sonar
# resolves centimetres.
#
# It works WITH the sonar correctors, not instead of them. At every boundary:
#
#     Recenter -> [closest obstacle reference | sweep, when due] -> camera
#
# The sonar correctors keep their own schedule and make the BIG corrections
# (centimetres, physical moves); on the real tcc.maze, CLOSEST_OBSTACLE_AS_
# REFERENCE alone holds for about three full 12-15 cell runs before the error
# it leaves behind starts to matter. The camera runs last and makes only the
# SMALL ones (CAMERA_FIX_SMALL_*): what the sonar leaves below its own
# thresholds and quantisation, plus the heading error of every turn made at
# the boundary -- the error that makes those runs drift in the first place.
# ---------------------------------------------------------------------------
CAMERA_FIX_ENABLED = False

# Run one fix right after 'ok', before the first leg: it corrects the
# operator's placement, and doubles as a health check of the calibration (a
# kart placed carefully on the start cell should measure close to zero).
CAMERA_FIX_AT_START = True

# Hold the tilt servo at CAMERA_FIX_TILT_PCT for the whole run instead of
# returning to the level home tilt between fixes. Tilt repeatability then stops
# mattering: the head never leaves the tilt it was calibrated at.
CAMERA_FIX_HOLD_TILT = True

# Calibration file read by default (runner/camera_setup.py), relative to the
# orquestrator directory. Missing is fine: the hardware defaults below are
# used and the HUD says so.
CAMERA_CALIB_DEFAULT_PATH = "camera_link/camera_calib.json"

# -- Hardware: Raspberry Pi Camera rev 1.3 (OV5647) --------------------------
# Server/proc_camera.py asks Picamera2 for a 400x300 video stream. libcamera
# serves that from the OV5647's 640x480 mode, which reads a 2560x1920 window
# of the sensor (binned) and the ISP scales it to 400x300. Pixel pitch is
# 1.4 um and the lens is the stock 3.6 mm, so one stream pixel is
# 2560*1.4/400 = 8.96 um of sensor and
#
#     f = 3.6 mm / 8.96 um = 401.8 px   (HFOV 52.9 deg, VFOV 41 deg)
#
# which matches the datasheet's 53.5 x 41.4 deg for the full sensor. The mode
# table is the kart's own (`rpicam-hello --list-cameras`): 640x480 reads
# (16, 0)/2560x1920. Were Picamera2 to pick the 1296x972 mode instead (the whole
# 2592 px width), f would be 397 px -- 1.2% off, inside what intrinsics
# calibration corrects anyway. These are
# the defaults until `camera_calibrate.py intrinsics` measures the real lens;
# the stock lens is close to distortion-free at this resolution.
#
# The kart's module is a clone sold as "OV5647 5MP, 3.6 mm, 60 deg". The 3.6 mm
# is what is used here; the 60 deg fits neither axis (60 deg horizontal would be
# f = 346 px, 60 deg diagonal f = 433 px, while 3.6 mm gives 53 x 41 deg, 64
# diagonal), so it is taken as a rounded marketing figure. The lens is a screw
# mount whose focus also shifts f a little -- measure it, and do not turn the
# lens after calibrating.
CAMERA_STREAM_SIZE = (400, 300)
CAMERA_FOCAL_MM = 3.6
CAMERA_PIXEL_UM = 1.4
CAMERA_SENSOR_CROP_PX = 2560

# -- Mount ------------------------------------------------------------------
# Lens position relative to the kart's odometry centre (the (0, 0) the pose
# tracks): 13 cm ahead, on the centre line, 10 cm above the floor -- the same
# direction as the sonar. Measured at the fix tilt.
CAMERA_LENS_FORWARD_M = 0.13
CAMERA_LENS_LATERAL_M = 0.0
CAMERA_LENS_HEIGHT_M = 0.10

# Distance from the pan servo's axis to the lens, along the optical axis. A
# side view moves the lens sideways by arm*sin(pan) -- 1.8 cm at 45 deg with
# 2.5 cm -- which is the size of the error being measured, so it is modelled.
# MEASURE IT: ruler from the pan shaft to the lens.
CAMERA_PAN_ARM_M = 0.025

# -- Servo head -------------------------------------------------------------
# One CMD_SERVO unit is one servo degree: Server/servo.py drives
# 500 + (angle + 10) / 0.09 us, i.e. 11.1 us per unit on a 2000 us / 180 deg
# servo. Home values are CameraMirror's (camera level and centred).
CAMERA_PAN_HOME_PCT = 50
CAMERA_TILT_HOME_PCT = 37
CAMERA_SERVO_DEG_PER_PCT = 1.0

# Direction conventions. Check both on the bench with the overlay tool -- a
# wrong sign shows as a mirrored or inverted model, not as a subtle error.
# Tilt measured on the real kart (2026-11-04): 37 is level, 62 looks down at
# the floor and 12 looks UP at the ceiling, so a HIGHER tilt is down -- the
# opposite of the arrow keys' "DOWN lowers tilt" in main.py.
CAMERA_PAN_LEFT_IS_HIGHER = True
CAMERA_TILT_DOWN_IS_LOWER = False

# Tilt held during fixes. Level, the floor contacts nearer than ~0.33 m fall
# below the image, and those are the ones with the best resolution: with the
# lens only 10 cm up, a contact moves f*h/r^2 px per metre -- 4 px/cm at
# 0.3 m but 0.5 px/cm at 0.9 m. Pitched 25 deg down (62 = 37 + 25) the image
# spans the floor from ~0.10 m ahead of the lens to past the range limit.
CAMERA_FIX_TILT_PCT = 62

# Views, as (name, pan in degrees relative to home, + = left). The side views
# look straight at the current cell's own side walls, which is where lateral
# offset shows best (a wall's contact row moves directly with it); the forward
# view defines yaw. HFOV is ~53 deg, so +-45 covers +-72 deg around the leg.
CAMERA_FIX_VIEWS = (("direita" , -45.0), 
                    ("frente"  , 0.0)  , 
                    ("esquerda", 45.0))

# Rows at the bottom of each view excluded from the profile (kart body, sonar
# module). Per view in the calibration file once measured.
CAMERA_FIX_IGNORE_BOTTOM_PX = 20

# Every view is approached from the same side (from this many units below the
# lowest pan), so servo backlash lands each view in the same place every time.
CAMERA_FIX_PREPOSITION_PCT = 6

# -- Timing -----------------------------------------------------------------
# Same reasoning as RECENTER_SETTLE_S: let the chassis stop rocking.
CAMERA_FIX_KART_SETTLE_S = 0.30
# Head ringing after a pan move. Re-measure on the bench.
CAMERA_FIX_SERVO_SETTLE_S = 0.50
# Capture -> JPEG -> WiFi -> decode. A frame is only used if it was DECODED at
# least this long after the head settled, so it was taken after it too.
CAMERA_FIX_FRAME_LATENCY_S = 0.20
# Wait for the kart to report the servo command (servo telemetry) at most
# this long; a server that does not publish it just skips the wait.
CAMERA_FIX_SERVO_ACK_TIMEOUT_S = 1.0
# A view that has not produced its frames by then is skipped.
CAMERA_FIX_VIEW_TIMEOUT_S = 2.5

# Frames combined per view (median profile): one blurred frame cannot move it.
# TODO: 4 IS TOO MUCH? TRY OTHER VALUES
CAMERA_FIX_FRAMES_PER_VIEW = 4

# -- Profile and model ------------------------------------------------------
# Beyond this floor range (from the point under the lens) a contact carries
# almost no information at this camera height (see CAMERA_FIX_TILT_PCT), and
# the map stops being a trustworthy description of the room.
CAMERA_FIX_MAX_FLOOR_RANGE_M = 0.90
CAMERA_FIX_COLUMN_STEP_PX = 4
CAMERA_FIX_ROW_STEP_PX = 2
CAMERA_FIX_MIN_RUN_PX = 3
# Bearing resolution of the visibility raycast: 0.15 deg is 2.4 mm at 0.9 m
# and 0.8 mm at 0.3 m, under a pixel everywhere in range.
CAMERA_FIX_BEARING_STEP_DEG = 0.15

# Wall/floor colour model (camera_link/floor_segmenter.py). The margin is how
# far from a PREDICTED boundary a pixel must be to train on, larger than what
# the pose error moves a boundary: ~4 px per cm near the kart, and f*tan(yaw)
# sideways for a heading error -- 21 px at 3 deg, which is what a turn leaves
# (the 12 px it was sized at for translation alone let vertical wall edges
# into the wrong class in the closed loop).
CAMERA_SEG_COMPONENTS = 2
CAMERA_SEG_L_WEIGHT = 1.0 / 3.0
CAMERA_SEG_LABEL_MARGIN_PX = 24
# Self-training rounds after the seed (floor_segmenter.FloorSegmenter.train):
# the model's own confident pixels (|LLR| > 2) retrain it, so the labels come
# from colour and the map only says where the maze is.
CAMERA_SEG_REFINE_ITERS = 2
CAMERA_SEG_MIN_PIXELS = 300
CAMERA_SEG_MIN_ACCURACY = 0.85

# -- Cost -------------------------------------------------------------------
# Residual per column = gap between the measured and the predicted contact
# intervals, in units of PIXEL_SIGMA; Huber beyond HUBER_K, flat beyond
# TRUNCATE_K so a person or a bag in view is a bounded outlier.
CAMERA_FIX_PIXEL_SIGMA_PX = 1.5
CAMERA_FIX_HUBER_K = 2.0
CAMERA_FIX_TRUNCATE_K = 6.0
# Neighbouring columns see the same wall edge, so their errors are not
# independent. The cost and the information are divided by this.
CAMERA_FIX_COLUMN_CORRELATION = 3.0
# Systematic row error assumed per VIEW (px), on top of the column noise:
# a whole view's boundary can sit a pixel high or low (segmentation, JPEG's
# half-resolution chroma, tilt repeatability). Propagated into the reported
# std (camera_fit._bias_cov), so a geometry where one view's offset can be
# traded for lateral or yaw is reported unobservable instead of confidently
# wrong. 0.7 px: the median per-view offset measured in the closed loop after
# the segmentation fixes, which ranged 0.2 - 1.0 px.
CAMERA_FIX_VIEW_BIAS_PX = 0.7

# -- Search -----------------------------------------------------------------
# Window: under half a cell, like SCAN_FIT_MAX_SHIFT_M -- a larger error is a
# lost pose, and a wider window mostly finds the next cell's walls.
CAMERA_FIX_SEARCH_HALF_M = 0.10
CAMERA_FIX_SEARCH_HALF_YAW_DEG = 8.0
CAMERA_FIX_COARSE_STEP_M = 0.02
CAMERA_FIX_COARSE_STEP_YAW_DEG = 1.0
# The coarse grid scores with the pixel sigma multiplied by this. Near a side
# wall a contact moves ~4 px per cm of lateral, so a 2 cm step moves it ~8 px:
# at the real sigma every candidate but the exact one is past the truncation,
# the cost is a spike the grid steps over, and the coarse optimum is whichever
# wrong candidate happens to clip fewest columns. Measured on the synthetic
# corridor: at scale 1 the coarse stage missed a 3 cm / 2 deg offset outright;
# widened, the basin is several grid steps wide and the fine stage (real sigma)
# then resolves it.
CAMERA_FIX_COARSE_SIGMA_SCALE = 4.0
# Local minima of the coarse stage finished independently by Levenberg-
# Marquardt; the cheapest result wins (see camera_fit.CameraFitter._basins).
CAMERA_FIX_FINE_STARTS = 3
# LM iterations per sigma level (coarse-scaled, 2x, real).
CAMERA_FIX_LM_ITERATIONS = 12
# Prior on the kart's yaw error. Honest, not tight: turns err by 1-5 deg (see
# SWEEP_EVERY_N_LEGS), and against a single wall seen face-on lateral and yaw
# trade off -- a tight prior would turn real yaw error into a confident wrong
# lateral.
CAMERA_FIX_YAW_PRIOR_DEG = 3.0
# Weak prior on translation, so a direction the data cannot see (longitudinal
# in a corridor) settles at zero instead of wherever the search started.
CAMERA_FIX_TRANSLATION_PRIOR_M = 0.08
# Side views' pan is uncertain by about this much (servo repeatability); the
# fit absorbs it per view instead of reading it as kart yaw. 0 disables.
CAMERA_FIX_PAN_NUISANCE_SIGMA_DEG = 1.0
CAMERA_FIX_PAN_NUISANCE_HALF_DEG = 2.0

# -- Gates ------------------------------------------------------------------
CAMERA_FIX_MIN_HITS_PER_VIEW = 12
CAMERA_FIX_MIN_HITS_TOTAL = 30
CAMERA_FIX_MIN_INLIER_FRACTION = 0.6
CAMERA_FIX_MAX_RMS_PX = 2.0
# Marginal standard deviation above which an axis is reported unobservable.
CAMERA_FIX_MAX_STD_LAT_M = 0.008
CAMERA_FIX_MAX_STD_LONG_M = 0.010
CAMERA_FIX_MAX_STD_YAW_DEG = 0.6
CAMERA_FIX_MAX_LATERAL_M = SCAN_FIT_MAX_LATERAL_M
CAMERA_FIX_MAX_LONG_M = 0.10
CAMERA_FIX_MAX_YAW_DEG = 7.0
# A second lateral hypothesis at least this far away must cost clearly more
# (in noise units) than the best one, or lateral is ambiguous.
CAMERA_FIX_AMBIGUITY_SEPARATION_M = 0.03
CAMERA_FIX_AMBIGUITY_MIN_DELTA = 4.5
# The fit must explain the image this much better than the uncorrected pose.
CAMERA_FIX_MIN_IMPROVEMENT = 0.8
# Below these -- or below twice the component's own standard deviation, when
# that is larger -- the pose is "confirmed": nothing is applied. A dead-band,
# so a well-centred kart is not re-anchored by noise at every cell; small
# because fine corrections are the whole job now (see CAMERA_FIX_SMALL_*).
CAMERA_FIX_CONFIRM_M = 0.004
CAMERA_FIX_CONFIRM_YAW_DEG = 0.25
CAMERA_FIX_YAW_GAIN = 1.0

# -- Small vs big (runner/arrival_policy.py) ---------------------------------
# The largest correction the camera applies from one fix.
#
# Translation is shared with the sonar correctors. A camera reading beyond
# these is not applied; with CAMERA_FIX_ESCALATES the closest obstacle
# reference / sweep runs right away, at this same boundary -- the tool that
# moves the kart physically and has been proven on the real maze. Only when it
# cannot run here (no usable side wall, a better one scheduled ahead) does the
# camera apply its reading clamped to these, so a known error is not left
# standing and a wrong fit cannot move the belief by more than this.
#
# 3 cm sits where the two meet: the closest obstacle reference only moves the
# kart above CLOSEST_OBSTACLE_MINIMAL_DELTA_CM (3 cm) and only re-anchors
# above RANGE_FIX_MIN_CORRECTION_M (2 cm), so everything under 3 cm is left
# to the camera.
#
# Yaw is the camera's alone -- no sonar corrector observes heading -- so it is
# never escalated, only clamped to CAMERA_FIX_SMALL_YAW_DEG per fix. 3 deg is
# about one turn's worth of error (1-5 deg/turn, see SWEEP_EVERY_N_LEGS); a
# larger accumulated error is worked down over successive boundaries. That is
# also why the search window (CAMERA_FIX_SEARCH_HALF_YAW_DEG) and the
# plausibility gate (CAMERA_FIX_MAX_YAW_DEG) reach past it: a heading 5 deg off
# has to be MEASURABLE to be worked down at all -- measured in the closed loop,
# with a 6 deg window an accurate -5.5 deg reading was refused on the window
# edge, and from then on nothing could correct the heading.
CAMERA_FIX_SMALL_LATERAL_M = 0.03
CAMERA_FIX_SMALL_LONG_M = 0.03
CAMERA_FIX_SMALL_YAW_DEG = 3.0
CAMERA_FIX_ESCALATES = True

# -- Step mode (replaces the gates and the small-vs-big table above) ---------
# The camera only ever NUDGES the belief: every fix applies a bounded fraction
# of its estimate, whatever the fit's confidence, and never escalates. The
# reference swapping (closest obstacle reference / sweep) already removes the
# gross errors; inside the 2 cm radius around the cell centre the kart is
# still well localised, so a step of at most CAMERA_FIX_STEP_M can never push
# a well-placed kart out of it on its own, and a consistent reading is worked
# down over successive boundaries. Full precision is traded for that bound.
#
# With step mode on, the fit's quality gates (observability, inliers, window
# edge, ambiguity, magnitude, improvement) are only reported, not enforced;
# a fit is refused only when there is no data at all (no usable view, too few
# contacts). False restores the gated behaviour above.
CAMERA_FIX_STEP_MODE = True
# Fraction of the estimate applied per fix, per axis.
CAMERA_FIX_STEP_GAIN_LONG = 0.5
CAMERA_FIX_STEP_GAIN_LAT = 0.5
CAMERA_FIX_STEP_GAIN_YAW = 0.5
# Largest step per fix: translation (norm of long+lat) and yaw. Both halved
# (1 cm -> 0.5 cm, 2 deg -> 1 deg) after bench runs on the real kart
# (2026-11-05). Trade-off: in tests/test_camera_closed_loop.py (3 deg/turn) a
# 1 deg yaw cap let the departure from the centre line reach ~2.5 cm, where
# 2 deg kept it under 2 cm (that test was tuned with 1 cm / 2 deg).
CAMERA_FIX_STEP_M = 0.005
CAMERA_FIX_STEP_YAW_DEG = 1.0
# Sign of the applied yaw step: +1 corrects in the direction measured (what
# the simulated closed loop wants); -1 turns a +theta reading into a -theta
# correction, for trying an inverted sign on the real kart.
CAMERA_FIX_STEP_YAW_SIGN = -1.0

# -- Abort ------------------------------------------------------------------
# The kart is presumed still from capture to the end of the fix.
CAMERA_FIX_KART_MOVED_M = 0.005
CAMERA_FIX_KART_MOVED_DEG = 0.5

# -- Physical centring after a fix (runner/center_move.py) -------------------
# Smallest corrected lateral offset from the cell centre worth driving out.
CAMERA_FIX_LATERAL_MOVE_M = 0.03
# When to drive it out:
#   "always"        every fix over the threshold
#   "before_turns"  only when the next leg starts with a turn of 45 deg or more,
#                   or at the goal -- a straight next leg already removes the
#                   offset with its own absolute goto (~6 deg turn1 for 3 cm
#                   over 30 cm), while centring in place costs two turns
#   "never"
# "never" now that the camera only applies small corrections: physical moves
# for large offsets are the closest obstacle reference's (it drives toward or
# away from the side wall), and an offset under CAMERA_FIX_SMALL_LATERAL_M is
# removed by the next leg's absolute goto anyway.
CAMERA_FIX_MOVE_POLICY = "never"
# How: "goto" sends the absolute goto to the centre straight away, which for a
# mostly-lateral offset is turn ~90, creep, turn ~90 back -- the very turns
# that create heading error. "backoff" first reverses CAMERA_FIX_BACKOFF_M
# (gyro-held heading), so the goto approaches the centre at ~15 deg instead.
CAMERA_FIX_MOVE_MODE = "backoff"
CAMERA_FIX_BACKOFF_M = 0.12
# Arrival tolerance of the centring goto, like Leg.ARRIVE_TOLERANCE_M.
CAMERA_FIX_MOVE_ARRIVE_M = 0.03
# After the centring move, look again (belief only, never a second move).
CAMERA_FIX_REVERIFY = True

# -- Diagnostics ------------------------------------------------------------
# Per-view PNGs (frame, measured contacts, model before/after) and the per-
# arrival CSV, under maze_solver/logs/.
CAMERA_FIX_DEBUG_DUMP = True


# ---------------------------------------------------------------------------
# Camera pose fix v2 (runner/camera_fix_v2.py, runner/edge_match.py,
# runner/camera_cells.py)
#
# Replaces the per-boundary v1 fix above when CAMERA_V2_ENABLED. The head
# looks UP (box tops) and DOWN (floor contacts) at the centre pan, then at the
# right pan, then at the left pan. Every box edge seen is compared with the
# same edge in the maze ray caster's image at the believed pose: per point,
# how far the real edge sits from the simulated one along the edge normal.
#
# Grouping: the centre pan's points split into the LEFT and RIGHT half planes
# of the image; each side pan is one group; upper and lower edges stay apart.
# A shift common to the two halves (and to the two side pans) is yaw; halves
# moving apart / together (and the side pans moving opposite ways) is a
# longitudinal offset. The numbers come from each point's sensitivity to yaw,
# longitudinal and lateral, computed from the simulation itself.
#
# Then a STEP: the yaw is corrected by TURNING the kart (belief re-anchored to
# the measured heading, then a turn back onto the grid axis), the longitudinal
# only by re-anchoring the belief; lateral is estimated as a nuisance and left
# to the closest obstacle reference. Measure again, until under the acceptance
# thresholds or out of iterations.
#
# Slow (6 views per iteration, plus turns), so it is SCHEDULED like
# NEXT_BEST_CLOSEST_AS_REFERENCE: due every CAMERA_V2_EVERY_N_CELLS cells, run
# at a cell whose geometry suits it -- the current one if it does, else the
# first on the plan within CAMERA_V2_MAX_NEXT_BEST_CELLS (legs are cut so one
# ends exactly there -- no extra stop before it). Nothing suitable ahead: it
# runs at the current boundary anyway, facing the least bad heading.
# ---------------------------------------------------------------------------
CAMERA_V2_ENABLED = True
CAMERA_V2_AT_START = True

# Head positions. Pans are the calibration's pan views; tilts are named
# TiltCalibration entries -- "baixo" is the held tilt (CAMERA_FIX_TILT_PCT),
# "cima" this many units. Visiting order is the order below, every time, so
# servo hysteresis lands each view where `extrinsics` calibrated it.
# 8: on the real kart, 15 left the top of the box two cells ahead (~32 deg up
# from the lens) at the very top of the frame -- the tilt servo turns only
# ~0.5 deg per unit up there. Until `extrinsics` measures it, this tilt's pitch
# is derived with `tilt_deg_per_pct`, which is far off; the search of
# `extrinsics` (--span-tilt) is wide for that reason.
CAMERA_V2_TILT_UP_PCT = 8
CAMERA_V2_PAN_ORDER = ("frente", "direita", "esquerda")
CAMERA_V2_TILT_ORDER = ("cima", "baixo")
# The STRAIGHT head pose (pan home, this tilt): measured on the real kart
# (2026-11-10), 32 looks straight ahead. The fix measures from it too -- first,
# on the pans below. Its pitch starts at CAMERA_V2_TILT_STRAIGHT_PITCH_DEG until
# `camera_calibrate.py extrinsics` measures it (it is one more tilt there).
# With 30 cm boxes in 30 cm cells, a box one cell past the next fills the whole
# straight frame (no floor, no room above: nothing to segment) -- seen on the
# real kart at (3,6) facing 180 -- so the safety check looks DOWN instead
# (CAMERA_SAFETY_TILT). () here drops the straight view from the fix.
CAMERA_V2_TILT_STRAIGHT = "reto"
CAMERA_V2_TILT_STRAIGHT_PCT = 32
CAMERA_V2_TILT_STRAIGHT_PITCH_DEG = 0.0
CAMERA_V2_STRAIGHT_PANS = ("frente",)
# The pan whose points split into half planes (the one facing the leg).
CAMERA_V2_SPLIT_PAN = "frente"

# -- Scheduling (runner/camera_cells.py) ------------------------------------
CAMERA_V2_EVERY_N_CELLS = 4
CAMERA_V2_MAX_NEXT_BEST_CELLS = 4
# A good cell, judged from the heading the kart arrives with: the cell ahead
# open (the camera needs distance), at least this many original walls among
# front-left / front-right one cell ahead and the three cells two ahead, and
# -- with REQUIRE_CORRIDOR -- walls on both sides of the kart's cell or of the
# cell ahead.
CAMERA_V2_MIN_FRONT_OBSTACLES = 2
CAMERA_V2_REQUIRE_CORRIDOR = True

# -- Edges and matching (runner/edge_match.py) ------------------------------
# One simulated edge point every this many pixels along each edge.
CAMERA_V2_EDGE_STEP_PX = 3
# Edge points this close to the image border are not used.
CAMERA_V2_EDGE_BORDER_PX = 6
# Edges of boxes further than this from the lens are not used (small, and the
# segmentation of a far box is unreliable).
CAMERA_V2_MAX_EDGE_RANGE_M = 2.0
# How far along the normal the real edge is searched for, px. Covers ~4 deg of
# yaw at f ~ 380 px; a larger error is the closest obstacle reference's.
CAMERA_V2_SEARCH_PX = 30
# Robust loss on the per-point offsets: Huber beyond this, ignored beyond
# CAMERA_V2_OUTLIER_K times it.
CAMERA_V2_HUBER_PX = 2.0
CAMERA_V2_OUTLIER_K = 3.0
# Neighbouring points see the same edge; the information is divided by this.
CAMERA_V2_POINT_CORRELATION = 3.0
CAMERA_V2_MIN_POINTS_PER_GROUP = 15
CAMERA_V2_MIN_POINTS = 60
# A group whose points the fitted pose leaves this far off (median, px) is an
# outlier (a person, a bag, a misread colour) and the fit is redone without it.
CAMERA_V2_GROUP_MAX_RESIDUAL_PX = 4.0
# Gauss-Newton passes per measurement: render at the estimate, re-match.
CAMERA_V2_INNER_ITERATIONS = 3
# Colour model: walls vs EVERYTHING ELSE (floor, the room above the boxes).
CAMERA_V2_SEG_COMPONENTS = 3

# -- Priors -----------------------------------------------------------------
CAMERA_V2_YAW_PRIOR_DEG = 10.0
CAMERA_V2_LONG_PRIOR_M = 0.05
# 8 cm: the real kart sat 8 cm left of the centre line at (3,6), 2026-11-10.
CAMERA_V2_LAT_PRIOR_M = 0.08
# Side pans' servo repeatability, shared by both tilts of that pan.
# 2 deg: the pan servo lands in ~10 deg jumps (feature sweep on the real kart);
# even with the fixed visiting order a side view can land a degree or two off.
CAMERA_V2_PAN_NUISANCE_SIGMA_DEG = 2.0
# A pitch error shared by every view (calibration drift, kart not level).
CAMERA_V2_PITCH_NUISANCE_SIGMA_DEG = 1.0
# Coarse yaw grid tried before the fine fit: +- this, in these steps. It is
# what the fix can SEE: beyond it the nearest real edge is another box's.
# 2 deg steps (~13 px) leave the right basin within reach of the fit.
CAMERA_V2_COARSE_YAW_DEG = 16.0
CAMERA_V2_COARSE_YAW_STEP_DEG = 2.0
# ...searched JOINTLY with long and lat (edge_match.projected_grid, by
# projection only -- ~0.1 s for one view, ~0.7 s for all): yaw alone with the
# lateral at 0 read a kart 8 cm to the left as +12..+16 deg of yaw on the real
# kart (2026-11-10) and the fit failed. +-10 cm lateral: the real kart was 8.
CAMERA_V2_COARSE_LONG_M = 0.06
CAMERA_V2_COARSE_LAT_M = 0.10
CAMERA_V2_COARSE_XY_STEP_M = 0.02
# Truncation of the grid's per-point squared distance, px.
CAMERA_V2_COARSE_TRUNC_PX = 8.0
# An axis whose standard deviation is above this is not stepped. STRICT since
# 2026-11-12, the values of the original with-camera fix (CAMERA_FIX_MAX_STD_*):
# that night's real run had the camera apply lat +8.5 cm (std ~1 cm, inside the
# old 1.5 cm gate) on top of a fresh side-sonar pair reading, and the very
# next sonar reading disagreed by 9.5 cm on both sides -- the camera put the
# error in, the sonar measured it.
CAMERA_V2_MAX_STD_YAW_DEG = 0.6
CAMERA_V2_MAX_STD_LONG_M = 0.010
CAMERA_V2_MAX_STD_LAT_M = 0.008
# The fit must explain the edges this well (inliers, px) or nothing of it is
# applied -- CAMERA_FIX_MAX_RMS_PX of the original fix.
CAMERA_V2_MAX_RMS_PX = 2.0
# Only SMALL corrections are the camera's (the original fix's
# CAMERA_FIX_SMALL_*): an axis reading more than this is NOT applied at all --
# not clamped either -- since the sonars (front + sides, every boundary) make
# the big corrections, and a big camera reading has proved more often wrong
# than right (yaw -6..-11 deg at every run that night, with the legs and the
# sonars on the axis).
CAMERA_V2_MAX_APPLY_YAW_DEG = 3.0
CAMERA_V2_MAX_APPLY_LONG_M = 0.03
CAMERA_V2_MAX_APPLY_LAT_M = 0.03

# -- The measure -> step loop (runner/camera_fix_v2.py) ----------------------
# The job is not precision: it is to stop the residual error the reference
# swapping leaves from ACCUMULATING over a long run until the kart grazes a
# wall. So two measurements at most, and "good enough" accepted early.
CAMERA_V2_MAX_ITERATIONS = 2
# Accepted (no more measurements) when both are under these.
CAMERA_V2_ACCEPT_YAW_DEG = 1.0
CAMERA_V2_ACCEPT_LONG_M = 0.01
CAMERA_V2_ACCEPT_LAT_M = 0.01
# The accepted reading is still APPLIED (re-anchor, turn back onto the axis)
# instead of being left standing: under 1 deg / 1 cm is "no need to look
# again", not "nothing to correct". False: accepted means nothing applied.
CAMERA_V2_APPLY_WHEN_ACCEPTED = True

# NO extrapolation (2026-11-12; was 1.25, "10 % past the reading"): a step is
# the reading itself, never more, and never past the small limits above.
CAMERA_V2_OVERSHOOT = 1.0
CAMERA_V2_YAW_GAIN  = CAMERA_V2_OVERSHOOT
CAMERA_V2_LONG_GAIN = CAMERA_V2_OVERSHOOT
CAMERA_V2_MAX_YAW_STEP_DEG = CAMERA_V2_MAX_APPLY_YAW_DEG
CAMERA_V2_MAX_LONG_STEP_M = CAMERA_V2_MAX_APPLY_LONG_M
# LATERAL (2026-11-10, real kart at (3,6) sat 8 cm left of the centre line,
# heading fine): applied to the belief too, so the next leg's absolute goto
# aims at the REAL cell centre. The kart is also turned toward a point of the
# centre line ahead -- an extrapolation of the lateral into heading, so it is
# kept small now (CAMERA_V2_MAX_STEER_DEG; at most 3 cm of lateral anyway).
CAMERA_V2_APPLY_LAT = True
CAMERA_V2_LAT_GAIN = 1.0
CAMERA_V2_MAX_LAT_STEP_M = CAMERA_V2_MAX_APPLY_LAT_M
CAMERA_V2_STEER_LOOKAHEAD_M = 0.45
CAMERA_V2_MAX_STEER_DEG = 5.0
# Turns smaller than this are not issued (the belief is still corrected; the
# next leg's absolute goto takes the rest).
CAMERA_V2_MIN_TURN_DEG = 0.8
# LOCK (2026-11-12): the fix only runs at a boundary where the next leg starts
# WITHOUT a turn (under CAMERA_V2_LOCK_TURN_DEG from the kart's heading), and
# only facing the kart's own heading -- it never turns to face another one.
# On the real kart at (2,3) it turned +90 to face the next leg, measured from
# a pose ~45 deg off the axis, turned -47.8 and re-anchored the belief from
# there. A due fix at a turning cell stays due for the next straight one (and
# a postponed cell is only ever one the kart goes straight through).
CAMERA_V2_LOCK_ON_TURN = True
CAMERA_V2_LOCK_TURN_DEG = 20.0
# A capture whose believed heading is further than this from a grid axis is
# not measured (the session ends there): the fix's own steer leaves the kart
# at most CAMERA_V2_MAX_STEER_DEG off, so anything past this is a pose the
# fit cannot be trusted from.
CAMERA_V2_MAX_CAPTURE_OFF_AXIS_DEG = 30.0
# After every camera run that applied anything, all the sonars measure again
# (runner/side_sonar.py, purpose "apos camera") and what they correct is
# compared with what the camera applied: a sonar correction undoing at least
# CAMERA_V2_UNDONE_FRACTION of a camera shift of at least
# CAMERA_V2_CHECK_MIN_SHIFT_M means the camera put that error in. After
# CAMERA_V2_DISTRUST_AFTER such runs the camera fix stops running for the rest
# of the run (0: never).
CAMERA_V2_SONAR_CHECK = True
CAMERA_V2_CHECK_MIN_SHIFT_M = 0.01
CAMERA_V2_UNDONE_FRACTION = 0.5
CAMERA_V2_DISTRUST_AFTER = 2
# Sign of the applied yaw step. +1 is what the geometry says; if a real run
# keeps stopping with "yaw divergiu", the sign is the first suspect.
CAMERA_V2_YAW_SIGN = 1.0
# The yaw reading after a step must not grow by more than this (deg), or the
# loop stops: a wrong sign or a wrong match would otherwise be amplified.
CAMERA_V2_DIVERGE_DEG = 0.5

# ---------------------------------------------------------------------------
# Camera safety check (runner/camera_safety.py)
#
# At EVERY cell arrival, after the sonar correctors, one look with the head
# where it already is -- CAMERA_SAFETY_PAN / CAMERA_SAFETY_TILT -- to tell how well the
# simulation at the believed pose fits the frame. Past these margins the full
# camera pose fix (v2) runs right there, due or not. Skipped at a boundary
# where the scheduled fix runs anyway.
#
# The margins are above the fix's own acceptance (CAMERA_V2_ACCEPT_*, 1 deg /
# 1 cm) so a kart the fix would just accept does not start it, and below the
# 2 cm radius inside which the kart still counts as well placed in its cell.
# Only yaw and longitudinal decide (what the fix corrects), and only when
# observable (CAMERA_V2_MAX_STD_*).
# ---------------------------------------------------------------------------
CAMERA_SAFETY_ENABLED = False
# Where the safety check looks from, a v2 (pan, tilt) -- also where the head
# HOLDS between fixes (runner/camera_setup.hold_percents), so the check
# normally needs no servo move. "baixo" (the fix tilt, 62) sees the floor
# contacts even with a box close ahead; "reto" (32) is the straight view.
CAMERA_SAFETY_PAN = "frente"
CAMERA_SAFETY_TILT = "baixo"
CAMERA_SAFETY_YAW_DEG = 1.5
CAMERA_SAFETY_LONG_M  = 0.015
# Lateral triggers too now that the fix corrects it (CAMERA_V2_APPLY_LAT).
CAMERA_SAFETY_LAT_M   = 0.03
# An INCONCLUSIVE check FORCES the full fix when no camera correction (a v2
# run that ended "aceito" or "corrigido", or applied anything) happened in at
# least this many cells -- or ever (2026-11-10: a check that cannot see must
# not let the error grow unwatched). 0 disables it.
CAMERA_SAFETY_FORCE_AFTER_CELLS = 2
# The simulation at the believed pose plainly misfits the frame: mean offset
# of the matched edges above this (px), or fewer than this share of them
# matched. Starts the fix only when the single-view fit itself cannot decide
# (camera_safety.decide). On the real kart at (3,6), 2026-11-10: 12.9 px, 65%,
# ~4 cm back and 4-6 cm left; a placed-by-hand kart in simulation: <4 px, 100%.
CAMERA_SAFETY_MAX_FIT_PX = 6.0
CAMERA_SAFETY_MIN_MATCHED = 0.70
# Frames combined: one view, so fewer than a fix's CAMERA_FIX_FRAMES_PER_VIEW.
CAMERA_SAFETY_FRAMES  = 2