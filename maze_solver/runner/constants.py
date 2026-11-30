from runner.rgb_to_norm import rgb_to_norm

# ---------------------------------------------------------------------------
# Kart Connection
# ---------------------------------------------------------------------------
KART_HOST = "192.168.0.238"
KART_PORT = 8080

CAIXA_COR = rgb_to_norm((178, 131, 97))

GRID_HEADING_LABEL = {
    0.0:   "-> direita/leste (0 deg)",
    90.0:  "^ cima/norte (90 deg)",
    180.0: "<- esquerda/oeste (180 deg)",
    270.0: "v baixo/sul (270 deg)",
}

HELP = """
COMANDOS DO PROMPT
  ok                  confirma o kart REAL posicionado; comeca a rodar
                      (e, parado no goal, confirma o caminho do novo goal)
  start <lin> <col>   antes do 'ok': novo start | ao vivo: novo waypoint
  goal  <lin> <col>   novo goal (antes ou durante a corrida)
                      parado no goal: start = celula do kart, planeja e
                      espera 'ok' (start/goal fazem o mesmo nesse caso)
  resume              esquece TODOS os obstaculos descobertos de uma vez e
                      replaneja
  camfix              mede a pose com a camera ali mesmo, sem aplicar nada
                      (bancada; imagens de debug em maze_solver/logs/camera)
  status              imprime o estado atual
  verbose [on|off]    liga/desliga o log de cada decisao ([DEC ...]);
                      sem argumento, alterna
  fast [on|off]       liga/desliga o FAST_MODE (menos tempo parado na
                      celula); sem argumento, alterna
  help | quit
"""

CONTROLS = """
CONTROLES DA JANELA
  botao esquerdo   equivalente a 'start <lin> <col>' da celula clicada
  botao direito    equivalente a 'goal  <lin> <col>' da celula clicada
                   (parado no goal, qualquer botao escolhe o novo goal)
  setas            move a camera pan/tilt do kart (real + sim)
  C                centraliza a camera (olhando pra frente)
  ESC              sair
"""

COMMANDS = {
    "ok":      (0, 0),
    "start":   (2, 2),
    "goal":    (2, 2),
    "resume":  (0, 0),
    "camfix":  (0, 0),
    "status":  (0, 0),
    "verbose": (0, 1),
    "fast":    (0, 1),
    "quit":    (0, 0),
}

# Verbose decision log (runner/decision_log.py): every decision the runner
# makes, and every command sent to the kart, one "[DEC ...]" line each.
# Also `-v/--verbose` on the command line and `verbose on|off` at the prompt.
VERBOSE = False

# Move start detection (runner/move_start.py): past a session's real-time
# grace, a goal_active that never went True only means "not moving" once the
# telemetry's control_ts is this much newer than when the command was sent
# (the command has certainly been processed by then), waiting at most
# MOVE_START_MAX_EXTRA_S past the grace.
MOVE_START_CONTROL_ADVANCE_S = 0.8
MOVE_START_MAX_EXTRA_S = 2.0

# ---------------------------------------------------------------------------
# Front distance sensor -> live maze
# ---------------------------------------------------------------------------
# A `front_distance_cm` telemetry reading at or below this is a HIT (see
# LiveMazeRunner._scan_obstacle). A hit no longer blocks a cell on its own:
# while the kart moves it only makes the cell a SUSPECT, and only a STEADY
# kart, sitting in the cell right before it and facing it, gets to mark it
# (see the OBSTACLE_* knobs below). The maze's own walls trip this too, which
# is harmless -- they are already walls, so the mark is a no-op.
OBSTACLE_DISTANCE_CM = 105.0

# The sensor measures the NEAR face of whatever reflected, and the thing
# occupies the space behind that face, never in front of it. So the cell an
# obstacle is blamed on is projected this much past the hit point.
#
# Without it a cell-sized box (or a wall) has its face exactly on a cell
# boundary, and the projection is a coin flip between the right cell and the
# OPEN one before it: kart centred in a 0.30 m cell, open cell ahead, wall
# after that -> reading 0.45 - 0.113 = 33.7 cm, rounding to 33 or 34 decides
# whether the open cell gets marked. Sized above the 1 cm quantisation plus a
# few cm of pose error, and well under half a cell, so a hit in the middle of
# a cell still lands in that cell.
OBSTACLE_HIT_DEPTH_M = 0.05

# "Facing the next cell" means the heading is within this of a grid axis.
# Same value as RANGE_FIX_ALIGN_TOLERANCE_DEG, for the same reason: further
# off-axis the beam is as much about the neighbouring row as about the cell
# straight ahead.
OBSTACLE_ALIGN_TOLERANCE_DEG = 12.0

# "Steady": no move in flight (`goal_active` low) and both measured wheel
# speeds under this.
OBSTACLE_STEADY_SPEED_MPS = 0.02

# How long a steady kart must keep reading the SAME verdict about the cell
# ahead -- blocked or clear -- before it is acted on. Any frame that moves,
# turns off-axis or disagrees starts it over. Telemetry repeats its cached
# reading between sensor updates, so this is time and not a frame count:
# it has to span several real readings to filter a single stray echo.
OBSTACLE_CONFIRM_S = 1.0

# How long the runner holds in front of a suspect waiting for that verdict
# before it gives up and drives on. Reached when the steady kart never gets
# a usable reading of the cell (no echo, misaligned, stopped in the wrong
# cell). The suspect is then ignored for the next leg so the kart cannot loop
# stop -> hold -> go -> stop on it; if something really is there, the
# server's own front guard still stops the kart, and the steady check maps it
# from wherever it stopped.
OBSTACLE_SUSPECT_TIMEOUT_S = 4.0

# How far ahead of the kart's tracked CENTER the front sensor actually sits.
# The reading is measured from the sensor, so this is added back before the
# hit point is projected onto the grid; otherwise every obstacle lands about
# half a kart-length too close and can be blamed on the wrong cell.
#
# This is the ACOUSTIC offset: where the HC-SR04 measures from, not where its
# face is. The face sits at SENSOR_FORWARD_OFFSET_NOMINAL_M; the sensor reads
# SONAR_FRONT_BIAS_M longer than the geometry from there predicts, i.e. it
# measures from that much further back. Median front residual: 19/11 log +1.2
# cm (legacy), 2026-11-26 runs 1.8 and 1.3 cm (fused innovations), the
# simulator fitted to 19/11 +1.2 cm. Subtracting it here keeps every user
# consistent: the predicted ranges (range fix, Recenter, sonar sessions, line
# fit) get longer by the bias, and an obstacle projected at offset + reading
# lands on the same physical point. A bench measurement should replace it.
SENSOR_FORWARD_OFFSET_NOMINAL_M = 0.10
SONAR_FRONT_BIAS_M = 0.015
SENSOR_FORWARD_OFFSET_M = SENSOR_FORWARD_OFFSET_NOMINAL_M - SONAR_FRONT_BIAS_M

# The other half of every front reading: whatever the beam passed THROUGH on
# its way to the hit point has to be empty, or it would have stopped earlier.
# Cells discovered blocked that now read as clear are un-discovered, which is
# what lets a run resume by itself once an obstacle is physically taken away.
# A cell is only cleared after this many consecutive clear looks, so one bad
# reading (or one frame of heading jitter) cannot erase a real obstacle.
SENSOR_CLEAR_CONFIRMATIONS = 6

# While waiting for a route to open up, how often to re-run the planner even
# though nothing in the live maze changed. Maze changes retry immediately; this
# is the floor that also covers a leg that came up short for a reason the maze
# never recorded (a stall, a wheel slip), which no amount of waiting reveals.
LIVE_RETRY_INTERVAL_S = 2.0

# An identical front reading that survives this much travel is FROZEN, not
# real: readings are whole cm, so closing even a few cm on something inside
# OBSTACLE_DISTANCE_CM has to change the number. Sized well above odometry
# jitter for a parked kart (which must stay trusted -- it is how a kart
# stopped in front of a real obstacle still maps it), and well under the
# travel needed to shift the projection into the next cell.
SENSOR_FROZEN_TRAVEL_M = 0.03

# ---------------------------------------------------------------------------
# Front sensor validity (see runner/range_fix.is_valid_reading)
#
# The kart reports "no measurement" in several distinguishable ways, and the
# 1-D pose correction must reject every one of them -- taking any as a distance
# corrupts the pose instead of fixing it:
#
#   None  the server's front_distance_cm expired (front_distance_ttl_s passed
#         with nothing valid), or there is no sensor at all. Rendered "-- cm".
#   255   the RPi.GPIO fallback's failed-read sentinel. Not a distance.
#   300   the pigpio reader's max range, reported both for genuinely far/clear
#         AND for a latched sensor fault -- "I see nothing", not "wall at 3 m".
# ---------------------------------------------------------------------------
SENSOR_INVALID_CM = frozenset({255.0, 300.0})

# HC-SR04 blind zone: below this the echo overlaps the trigger burst and the
# number is unreliable.
SENSOR_MIN_RANGE_CM = 3.0

# Anything at or past this is the sensor's max range, i.e. "nothing there".
SENSOR_MAX_RANGE_CM = 300.0

# ---------------------------------------------------------------------------
# 1-D longitudinal pose correction (runner/range_fix.py)
#
# Odometry closes the loop on rotation (gyro yaw is ground truth) but never on
# translation, so wheel slip accumulates in the pose without bound. The maze
# file's walls are a map we already own, so a front reading compared against a
# raycast of that map measures the pose error along the beam directly.
# ---------------------------------------------------------------------------
# Only correct when the heading is within this of a grid axis. Off-axis, the
# ray grazes wall corners and the predicted range becomes hypersensitive to
# heading error -- the residual would then be measuring YAW error while being
# applied as a TRANSLATION, which actively makes the pose worse.
RANGE_FIX_ALIGN_TOLERANCE_DEG = 12.0

# Usable band for the PREDICTED range. Closer than the minimum, the geometry is
# dominated by which part of the wall face the beam catches; further than the
# maximum, a fraction of a degree of heading error moves the prediction more
# than the drift being corrected.
RANGE_FIX_MIN_PREDICTED_M = 0.08
RANGE_FIX_MAX_PREDICTED_M = 1.20

# Trust ceiling on the MEASURED range: beyond this the reading is not used to
# correct anything, neither the belief nor the kart's position.
#
# Separate from the band above, and stricter, because it bounds a different
# thing: that band says where a PREDICTION is geometrically meaningful, this
# says how far the SENSOR itself is believed. An HC-SR04's cone widens with
# distance (~15 degrees), so a far reading may be the first echo off a side
# wall or a chamfer rather than the surface straight ahead -- and the error
# that misattribution introduces grows with range. Close in, the cone is narrow
# enough that the echo almost certainly came from what the ray points at.
#
# It also caps the damage from heading error: at 12 degrees off-axis (the
# alignment tolerance) a 0.45 m reading is off by 0.45*(1/cos(12deg)-1) ~= 10 mm,
# while at 1.20 m the same angle costs ~27 mm -- more than the whole drift
# being corrected.
#
# Sized against the cell geometry, which is what makes 0.45 the useful value
# here rather than 0.30. With 0.25 m cells and the sensor 0.13 m ahead of the
# tracked centre, the wall the beam can actually see sits at:
#
#     2 cells ahead:  2*0.25 - 0.125 - 0.13 = 0.245 m
#     3 cells ahead:  3*0.25 - 0.125 - 0.13 = 0.495 m
#
# A 0.30 ceiling therefore only ever admitted the 2-cell case, and with barely
# 5 cm of headroom before an offset kart's reading fell outside it. 0.45 keeps
# the 2-cell wall comfortably inside and still excludes the 3-cell one, where
# heading error starts to dominate the residual.
RANGE_FIX_MAX_TRUSTED_M = 0.5

# Residual smaller than this is sensor quantisation, not drift: the kart
# reports whole centimetres, so +-1 cm carries no information.
RANGE_FIX_MIN_CORRECTION_M = 0.02

# Residual larger than this is not drift either -- it means the beam hit a
# different wall than the map predicts (wrong cell, an unmapped object in the
# corridor, or a pose already lost beyond what this can repair). Applying it
# would teleport the kart; refusing leaves a merely-drifting pose, which is the
# smaller error. Sized under half a cell so a whole-cell disagreement is always
# rejected.
RANGE_FIX_MAX_CORRECTION_M = 0.20

# ---------------------------------------------------------------------------
# Physical recentring (runner/recenter.py)
#
# Instead of only moving the BELIEF onto the kart (range_fix shifting the
# anchor), drive the KART back onto the position the map predicts. Closed on
# the sensor: command a move, re-measure, repeat -- so convergence does not
# depend on the move being accurate, only on it going mostly the right way.
# ---------------------------------------------------------------------------
# Displacement from the predicted position that triggers a physical move. Below
# this the kart is left alone (and range_fix's own noise floor of 2 cm means
# anything smaller is not measurable anyway, since the kart reports whole cm).
RECENTER_THRESHOLD_M = 0.02

# Cap on a single corrective move. The measurement could be wrong; this bounds
# how far a bad one can drive the kart before it is re-measured.
RECENTER_MAX_STEP_M = 0.20

# Floor on a single corrective move. Below this the kart cannot reliably
# execute the command at all (stiction, the position PID's own tolerance), so
# issuing it would burn an attempt on a move that never completes.
RECENTER_MIN_STEP_M = 0.015

# Speed for corrective moves. Deliberately slower than the normal drive speed:
# these are centimetre-scale, and a slow approach both slips less and keeps the
# encoders inside the rate they can count.
RECENTER_SPEED = 0.12

# Attempts before giving up and falling back to correcting the anchor only. A
# kart that cannot close the gap physically -- wheels against a wall, a surface
# it cannot grip -- must not stall the whole run over 2 cm.
RECENTER_MAX_ATTEMPTS = 6

# Pause after a move before re-measuring. An ultrasonic reading taken while the
# chassis is still rocking is what would make this oscillate instead of
# converge.
RECENTER_SETTLE_S = 0.5

# Max wait for `goal_active` to go True after issuing a move, before assuming
# the move was too brief for telemetry to have caught the pulse. Same guard as
# Leg's START_GRACE_S, and for the same reason: the first frame after a command
# can still be a sample from before the server processed it.
RECENTER_START_GRACE_S = 0.4


# ---------------------------------------------------------------------------
# Angular sweep + 2-DOF pose fit (runner/scan_fit.py, runner/sweep.py)
#
# range_fix and Recenter both close the LONGITUDINAL axis against a single
# forward ray. That ray cannot observe lateral offset at all -- and lateral is
# the component that actually puts the kart into a wall, since a corridor is
# only one cell wide. Readings taken at several HEADINGS do see it: the profile
# of range-versus-angle shifts when the kart moves sideways, which no single
# reading can show.
#
# Every number below was measured against tcc.maze (6x10, 0.30 m cells) with
# 1 cm sensor noise and whole-centimetre quantisation, over the solved path.
# ---------------------------------------------------------------------------
# Half-span of the sweep, and the step between samples.
#
# The span is set by how many samples survive, not by taste. Measured on
# tcc.maze's solved path -- mean usable samples per cell, and cells that reach
# SCAN_FIT_MIN_SAMPLES (of 17):
#
#     +-45 / 15 deg -> 2.5 samples/cell,  7 of 17 usable
#     +-60 / 15 deg -> 3.9 samples/cell,  9 of 17 usable
#     +-75 / 15 deg -> 4.9 samples/cell, 14 of 17 usable
#     +-90 / 15 deg -> 5.9 samples/cell, 14 of 17 usable
#
# +-75 is where the yield stops improving for free: it costs the same 11
# rotations as +-60 at this step and reaches 14 cells instead of 9, while +-90
# adds two more rotations for no extra cells. Accuracy is unchanged by the
# wider span (both +-60 and +-75 measure 0.00 cm median / 0.50 cm p90 lateral
# error with 1 cm sensor noise, zero gross failures), so the wider one is
# strictly better here.
#
# Note what the outermost samples are worth on real hardware, though: at 0.30 m
# cells a side wall 0.15 m away subtends 2.5 cm of range at 75 deg, inside the
# HC-SR04's blind zone (SENSOR_MIN_RANGE_CM), and ultrasonic echo off a flat
# wall is largely specular past ~15 deg of incidence. The simulation's ideal
# raycasts are optimistic about those angles; if the bench shows the wide
# samples returning nothing, drop back to +-60 and expect the lower yield
# rather than chasing it with a finer step.
#
# 15 deg steps over 10: finer steps do raise the count (7.6/cell at +-75/10,
# 15 of 17 cells) but at 31 rotations per sweep instead of 11, and each rotation
# is an open-loop turn whose own error enters the fit through the sample's
# recorded heading.
SWEEP_HALF_SPAN_DEG = 90.0
SWEEP_STEP_DEG = 45.0

# Skip a side the map says is open: a sample that predicts no wall is dropped
# by the fit anyway (scan_fit._residuals), so sweeping into open space spends
# rotations for nothing. A side counts as worth sweeping if the map predicts a
# wall within this range on that side.
SWEEP_SIDE_PROBE_M = 0.45

# Pause after each rotation before reading. Same reasoning as
# RECENTER_SETTLE_S: an ultrasonic reading taken while the chassis is still
# rocking is noise, and here it would be noise fed straight into a least-
# squares fit that assumes the pose was static.
SWEEP_SETTLE_S = 0.30

# Readings averaged at each angle. The sensor quantises to whole centimetres
# and the fit is trying to resolve a few millimetres, so averaging a handful of
# samples at one heading recovers resolution the single reading throws away.
SWEEP_SAMPLES_PER_ANGLE = 6

# Max wait for `goal_active` after a sweep rotation -- same stale-telemetry
# guard as Leg.START_GRACE_S and RECENTER_START_GRACE_S.
SWEEP_START_GRACE_S = 0.4

# Lateral recentring at the end of a sweep (see runner/sweep.py's docstring):
# from the last angle, nearly side-on to the corridor, drive forward/back so the
# kart's centre lands on the cell's centre line, THEN turn back to the leg
# heading. Off, the lateral error is only ever corrected in the belief, as
# before. The move reuses Recenter's limits -- RECENTER_THRESHOLD_M (smallest
# lateral error worth moving for), RECENTER_MIN_STEP_M / RECENTER_MAX_STEP_M
# (move clamp) and RECENTER_SPEED -- since it is the same kind of
# centimetre-scale corrective move.
SWEEP_RECENTER_LATERAL = True

# Smallest angle between the last sweep heading and the leg heading at which
# the move is attempted. A move of d only reaches the lateral axis by
# d*sin(angle): at 45 deg that is already 1.4x the lateral error in travel, as
# much of it along the leg as across it; closer to the leg the move is mostly
# longitudinal and not worth the time. The sweep normally ends at
# SWEEP_HALF_SPAN_DEG (plan_angles finishes on its wider end), so this only
# bites when a border cell has cut the span short.
SWEEP_RECENTER_MIN_ANGLE_DEG = 45.0

# Minimum interval between sweeps, in legs -- a FLOOR, not a target. 1 means
# "every boundary that has geometry to measure against", which is what keeping
# the kart off the walls actually requires.
#
# This was 3, on the reasoning that the absolute goto had made lateral drift
# slow. That reasoning was wrong, and the measurement says so. `goto` closes its
# loop on ODOMETRY, so it cannot see a heading error: if the kart turns 2 degrees
# more than commanded, odometry records the commanded heading, the belief and
# the target agree perfectly, and goto reports success while the real kart walks
# off at an angle. Worst real position error over tcc.maze's 17-cell path, with
# per-rotation heading error, relative legs vs absolute goto:
#
#     1 deg/turn ->  3.8 cm both      3 deg/turn -> 11.3 cm both
#     2 deg/turn ->  7.6 cm both      5 deg/turn -> 18.9 cm both
#
# Identical. Against heading error the goto buys nothing, because each 30 cm leg
# displaces sin(err)*0.30 sideways (0.52 cm per degree) and nothing proprioceptive
# observes it. Only an exteroceptive measurement does -- the sweep.
#
# Worst error with the sweep, by interval (clearance to a wall is 15 cm minus
# half the kart, about 8 cm):
#
#     interval   2 deg    3 deg    5 deg
#     never      7.6 cm  11.3 cm  18.9 cm
#     every 3    5.4 cm   8.1 cm  13.1 cm   <- still hits at 3 deg
#     every 1    3.1 cm   7.2 cm   7.5 cm   <- holds to 5 deg
#
# Hence 1. The cost is bounded by the geometry gate in
# LiveMazeRunner._sweep_worth_trying, which skips boundaries where the map
# foresees too little to fit: 13 attempts instead of 16 on this path, for the
# same accuracy as sweeping unconditionally.
#
# Do not "optimise" this back to an every-N cadence. Measured, a cadence of 2
# was WORSE than 3 (12.8 cm vs 4.8 cm) because of which cells the count lands
# on -- the result aliases against the maze layout, so the knob is not
# monotonic and tuning it is tuning noise.
#
# Counted in CELLS driven, not in Leg objects: every measurement above was
# taken when one leg was one cell, and a leg can now span up to LEG_MAX_CELLS
# (below). Counting legs would quietly stretch the interval up to that many
# times further in distance.
SWEEP_EVERY_N_LEGS = 1

# Longest straight run driven as ONE leg. Consecutive path cells that keep
# the same heading are merged into a single goto -- (r, c) -> (r, c+3) heading
# east is one move to the far cell's centre, with no stop at the two cells in
# between. Longer straight runs are cut into pieces of at most this many
# cells. 1 restores the old cell-by-cell driving.
#
# Starts equal to SWEEP_EVERY_N_LEGS so a full straight run ends where a
# sweep is due, but it is its own knob: tying it to the sweep interval would
# make tuning one silently change the other.
LEG_MAX_CELLS = 1

# ---------------------------------------------------------------------------
# Closest obstacle as lateral reference (runner/closest_obstacle.py)
#
# FEATURE FLAG. True replaces the angular sweep above: at the same boundary
# (every SWEEP_EVERY_N_LEGS cells, after Recenter) the kart turns +-90 to face
# the closest .maze wall on the axis orthogonal to the leg, reads it, drives
# alpha * (measured - expected) toward/away from it, re-reads, shifts the
# anchor by what is left, and turns back. Turns alternate +90 / -90 between
# corrections. No usable wall on either side -> nothing happens and the next
# boundary tries again; the interval only restarts after a real reading.
#
# Reuses the sweep's settle/sampling knobs (SWEEP_SETTLE_S,
# SWEEP_SAMPLES_PER_ANGLE, SWEEP_MAX_LOOKS_PER_ANGLE, SWEEP_START_GRACE_S),
# Recenter's move speed/clamp, and SCAN_FIT_MAX_LATERAL_M as the "wrong wall"
# ceiling on the measured error.
#
# The wall must be READABLE from the cell: expected range between
# SENSOR_MIN_RANGE_CM and RANGE_FIX_MAX_TRUSTED_M. A wall in the ADJACENT
# cell is expected at cell/2 - SENSOR_FORWARD_OFFSET_M: 5 cm at 0.30 m cells
# and 0.10, readable; 2 cm at 0.13, inside the blind zone, so it would not
# qualify. A wall one open cell further (35 cm at 0.10) always does -- see
# NEXT_BEST_CLOSEST_AS_REFERENCE. Turned off, the sweep runs as before.
# ---------------------------------------------------------------------------
CLOSEST_OBSTACLE_AS_REFERENCE = True

# Fraction of the measured error actually driven. 1.0 drives the whole of it;
# below 1 under-corrects on purpose (useful if the move tends to overshoot).
# The anchor correction does not depend on it -- it comes from the re-read.
CLOSEST_OBSTACLE_ALPHA = 1.0

# Only move when alpha * error is larger than this. Below it the move is
# smaller than the sensor's whole-cm resolution can justify (and, like
# RECENTER_MIN_STEP_M, close to what the kart can execute at all).
CLOSEST_OBSTACLE_MINIMAL_DELTA_CM = 3.0

# Visit BOTH sides (+90 and -90) on every correction instead of only the
# preferred one -- each only if it has a readable obstacle; a side with none
# is never turned to. The anchor shift found on the first side is folded into
# the pose the second side is judged from, so the two refine one estimate
# rather than double-counting it. Costs a 180 deg turn (as two 90 deg steps)
# between the sides.
CLOSEST_OBSTACLE_ALWAYS_CHECKS_THE_TWO = False

# When the side the correction turned to IS the next leg's heading, stay
# facing it instead of turning back: turn out, read, (move, re-read), and the
# next leg -- and the camera, if it runs here -- starts with no turn. Saves the
# back-and-forth (A -> B -> A, then the leg's A -> B) at no cost to the
# measurement: the turn out already lands exactly on a grid axis.
CLOSEST_OBSTACLE_KEEPS_NEXT_HEADING = True

# Postpone a due correction to a BETTER reference ahead on the path. Only
# acts with CLOSEST_OBSTACLE_AS_REFERENCE on.
#
# "Better" = a readable .maze wall with exactly ONE empty cell between it and
# the kart's cell, on the axis orthogonal to the heading the kart arrives
# with: e.g. kart at (r, c) heading north, (r, c-1) empty, (r, c-2) wall. At
# 0.30 m cells that reads 0.45 - SENSOR_FORWARD_OFFSET_M (35 cm at 0.10),
# against 5 cm for an adjacent wall, right at the edge of the blind zone.
#
# When the correction is due and the current cell has no better reference,
# the next MAX_NEXT_BEST_CELLS cells of the plan are checked. If one has it,
# legs drop to ONE cell (LEG_MAX_CELLS is overridden) until that cell is
# reached; there the correction runs facing that better wall -- even if it is
# the same turn direction as last time -- then LEG_MAX_CELLS goes back to its
# value and the SWEEP_EVERY_N_LEGS count restarts. Nothing better ahead: the
# correction runs here, as without this flag. A replan drops the plan for it.
NEXT_BEST_CLOSEST_AS_REFERENCE = True
MAX_NEXT_BEST_CELLS = 8

# ---------------------------------------------------------------------------
# Kart body. 22.5 cm long by 15.6 cm wide, the odometry centre taken as the
# middle of that box. In a 0.30 m corridor a centred kart has
# 15 - 7.8 = 7.2 cm on each side: a lateral error past that is the body
# inside a wall, not something a sonar reading can mean.
# ---------------------------------------------------------------------------
KART_LENGTH_M = 0.225
KART_WIDTH_M  = 0.156
# How far the box's centre sits AHEAD of the point the kart turns about (the
# tracked/odometry centre). 0 = turns about the middle of the box; measure it
# if the wheels are not centred along the body.
KART_BOX_FORWARD_M = 0.0

# ---------------------------------------------------------------------------
# Turn clearance (runner/turn_clearance.py)
#
# FEATURE FLAG. Before an in-place turn at a boundary (the sonar session's
# turns into the next leg, and the turning lateral reference's), the body's
# rectangle is swept from the believed pose through the turn against the
# walls around it (file walls, discovered obstacles, the map edge with
# SONAR_BORDER_IS_WALL). If it would touch one, the kart first drives forward
# or back along its heading -- the shortest distance that clears both the
# move and the turn, plus KART_TURN_CLEAR_EXTRA of it -- the sonars measure
# again, the turn is re-checked, and only then made. An offset ACROSS the
# heading cannot be driven out that way: the turn is made anyway, with a
# warning in the session summary.
# ---------------------------------------------------------------------------
KART_TURN_CLEARANCE = True
# Inflates the box all round in the check (the sonar and the belief are not
# exact).
KART_TURN_MARGIN_M = 0.008
# The extra fraction of the clearing distance (10 %).
KART_TURN_CLEAR_EXTRA = 0.10
# Search resolution and the longest clearing move (under half a cell, so the
# kart stays in its cell).
KART_TURN_CLEAR_STEP_M = 0.005
KART_TURN_MAX_CLEAR_MOVE_M = 0.12
# Clearing moves per turn step at most (each followed by a measurement).
KART_TURN_MAX_CLEAR_MOVES = 2

# ---------------------------------------------------------------------------
# TURNING_IS_UNSAFE (runner/turn_clearance.py: turning_unsafe; runner/leg.py:
# straight=True)
#
# FEATURE FLAG. A side sonar reading at or under TURNING_IS_UNSAFE_SIDE_CM
# (RAW reading, the number the log prints; a centred kart reads ~10 cm) means
# the kart is pressed against that wall: the leg's goto would turn in place
# toward the diagonal to the next centre (swinging a corner into the wall)
# and turn again at the end. In this mode the leg is ONE cell, driven
# STRAIGHT along the kart's heading (one drive_distance, no in-place turn),
# judged along the leg only. At the next cell the arrival sonars read again:
# every side over the limit -> back to goto; still close (or no fresh
# reading to prove otherwise) -> straight again.
# Turns the PATH needs (a corner) are still made, by the pre-leg session with
# its clearing moves; the check is made after them, facing the leg.
# ---------------------------------------------------------------------------
TURNING_IS_UNSAFE_FEATURE = True
TURNING_IS_UNSAFE_SIDE_CM = 4.0
# Straight only when the kart faces the leg within this (driving 1 cell this
# far off the axis drifts ~5 cm sideways); further off -> goto, with a warning.
TURNING_IS_UNSAFE_MAX_OFF_AXIS_DEG = 10.0

# ---------------------------------------------------------------------------
# FAST_MODE (runner/fast_mode.py, runner/sonar_service.py, runner/clearance_nb.py)
#
# FEATURE FLAG (also --fast on the command line, `fast on|off` at the prompt).
# Less time stopped at each cell, some precision given up for it:
#   * the sonars are sampled by a background service (SonarService) at every
#     telemetry frame (15 Hz), each frame tagged moving/still from the odometry;
#     a measurement uses the frames taken after the kart has been still for
#     FAST_SETTLE_S -- already buffered when the session asks, usually -- and
#     the median of FAST_SAMPLES of them (instead of SIDE_SONAR_SETTLE_S +
#     SIDE_SONAR_SAMPLES fresh frames);
#   * no physical Recenter at arrival (FAST_SKIP_RECENTER): the front sonar
#     corrects the belief and the next leg's absolute goto closes the gap;
#   * a cell where the next leg turns measures ONCE, after the turn
#     (FAST_MEASURE_AFTER_TURN_ONLY): that measurement sees both axes of the
#     leg about to be driven. No measurement between the steps of a turn, nor
#     after a clearing move.
#   * margin kept by extrapolating the turn: measuring less leaves the belief
#     less certain, so the clearance check sweeps the body over an ENVELOPE of
#     poses around the belief (+-LAT across, +-LONG along, +-DEG heading), and
#     the clearing move is the one that clears the whole envelope (Numba).
# MULTI_SENSOR_LINE_FIT_HEADING_CORRECTION is not affected.
# ---------------------------------------------------------------------------
FAST_MODE = False
FAST_SETTLE_S = 0.10
FAST_SAMPLES = 3
# No still window by then (odometry noise, a creeping kart): the standard
# settle + sampling is used for that measurement.
FAST_STILL_TIMEOUT_S = 0.8
FAST_SAMPLE_TIMEOUT_S = 0.8
# A frame is "still" when, against the previous one, the odometry moved less
# than this and no move is active.
FAST_STILL_POS_M             = 0.0015
FAST_STILL_ROT_DEG           = 0.3
FAST_SKIP_RECENTER           = True
FAST_MEASURE_AFTER_TURN_ONLY = True
FAST_TURN_ENVELOPE_LAT_M     = 0.015
FAST_TURN_ENVELOPE_LONG_M    = 0.020
FAST_TURN_ENVELOPE_DEG       = 3.0
# A turn step that ends this far from what was commanded hit something (or
# slipped): it is ALWAYS measured after, even between planned steps.
FAST_TURN_SHORT_DEG = 10.0
# A cell where the envelope says the next leg's turn would touch a wall is
# "tight": FAST measures there before turning, like the standard mode.
FAST_MEASURE_BEFORE_TIGHT_TURN = True

# ---------------------------------------------------------------------------
# Sonar pose fix: front + side sonars (runner/side_sonar.py)
#
# FEATURE FLAG. The kart has three HC-SR04: front (0 deg), left (+90 deg,
# telemetry `sonar.left`) and right (-90 deg, `sonar.right`). EVERY
# measurement reads all three with the kart still and compares each with the
# map, raytraced from the BELIEVED centre through its beam:
#   lateral       the sides -- with walls on both, the HALF-DIFFERENCE of the
#                 two residuals (the bias both share cancels); else the one
#                 side that counts (the one that measures MORE when falling
#                 back: the sonar degrades close to a wall);
#   longitudinal  the front.
# Both move the belief (anchor shift); nothing is driven.
#
# When:
#   * at every cell arrival, after Recenter, no turn;
#   * before every leg: the leg's turn is made THERE, in steps of at most
#     SONAR_MAX_TURN_STEP_DEG, with a measurement after each step -- a
#     +-90 deg corner reads the axis just driven with the side sonars; when
#     the leg needs no turn, a measurement only if the kart moved or turned
#     since the last one (turning fallback, camera).
#
# The turning corrections (closest obstacle reference / sweep above) become a
# FALLBACK: they only run at a cell where the side sonars could not correct
# the lateral axis (SIDE_SONAR_FALLBACK), and a NEXT_BEST cell postponed
# earlier is dropped as soon as the side sonars correct it on the way there.
# ---------------------------------------------------------------------------
SIDE_SONAR_ENABLED = True

# Sensor face distance from the kart centre, along each beam.
SIDE_SONAR_OFFSET_M = 0.065
# RAW reading (sensor face to wall) with the kart centred in a corridor, both
# sides: measured on the real kart (2026-11-11). The geometry alone says
# cell/2 - SIDE_SONAR_OFFSET_M = 8.5 cm at 0.30 m cells; the difference is a
# constant bias of the sensor/mounting, added to every predicted range.
SIDE_SONAR_CENTERED_RAW_CM = 10.0
# Readings trusted: below MIN the sonar is unreliable (too close), above
# MAX_TRUSTED the cone (+-15 deg) can catch other walls than the one aimed at.
# 300 (no echo) is "clear", never a reading.
SIDE_SONAR_MIN_CM = 3.0
SIDE_SONAR_MAX_TRUSTED_CM = 50.0
SIDE_SONAR_NO_ECHO_CM = 300.0
# Larger residuals are a wrong wall (a discovered obstacle, a box the map does
# not have, the cone catching a corner): just past the body-in-wall limit
# (KART_WIDTH_M above), plus the sonar's noise.
SIDE_SONAR_MAX_ERROR_M = 0.08
# A side used ALONE (no consistent pair) must see the wall on the cell right
# next to the kart's: a wall further off is read through a wider cone and
# near the trust limit, where the reading can be another wall (2026-11-13,
# (3,6): E 47 cm vs 40.9 predicted, two cells off, moved the belief 6.1 cm
# and the kart scraped the next leg). Such a side still counts as half of a
# consistent pair.
SIDE_SONAR_SINGLE_ADJACENT_ONLY = True
# Smaller residuals are left alone (noise is about +-0.3 cm on a hard face).
SIDE_SONAR_MIN_CORRECTION_M = 0.01
# Both sides usable: the lateral offset is the half-difference of the two
# residuals, which cancels what they share (the 2026-11-11 run summed ~2 cm
# short of the map on every pair: ~-1 cm common per side). A common part over
# this means the pair disagrees about the corridor itself -- one side is
# seeing something else -- and the far side alone is used instead.
SIDE_SONAR_PAIR_MAX_COMMON_M = 0.04
# ...and such a consistent pair may correct a belief error up to this, past
# SIDE_SONAR_MAX_ERROR_M (which still bounds a side used ALONE). The two sides
# agreeing on the corridor is the evidence a lone side lacks: on 2026-11-12 a
# camera correction put the belief 9.5 cm off (E +9.5 / D -9.4 cm, common
# 0.05) and every sonar reading was then refused as "parede errada?" for
# three cells.
SIDE_SONAR_PAIR_MAX_ERROR_M = 0.15
# Fraction of the residual applied to the belief.
SIDE_SONAR_GAIN = 1.0
# The kart must face a grid axis within this for the beams to be the
# orthogonal ones.
SIDE_SONAR_ALIGN_TOLERANCE_DEG = 12.0
# Kart settle before reading, then this many fresh telemetry samples (median),
# at most SIDE_SONAR_SAMPLE_TIMEOUT_S.
SIDE_SONAR_SETTLE_S = 0.30
SIDE_SONAR_SAMPLES = 6
SIDE_SONAR_SAMPLE_TIMEOUT_S = 1.5
# Make the next leg's turn at the boundary, measuring after each step, so
# every turn is followed by a measurement (False: the leg's goto turns, and
# the pre-leg measurement only runs when the kart moved since the last one).
SIDE_SONAR_TURN_MEASURE = True
# Turns smaller than this are left to the leg's goto (its gyro-closed turn1).
SONAR_PRELEG_MIN_TURN_DEG = 20.0
# Widest turn step; a 180 deg turn is two, with a measurement in between.
SONAR_MAX_TURN_STEP_DEG = 90.0
# The arena is walled along the map's edge (2026-11-12 runs on
# home_test_2.maze: ~9-12 cm side readings on the edge columns, where the map
# "had no wall"): the edge is a wall for the sonar raytrace.
SONAR_BORDER_IS_WALL = True
# Front sonar: SENSOR_FORWARD_OFFSET_M from the centre, trusted between
# SENSOR_MIN_RANGE_CM and RANGE_FIX_MAX_TRUSTED_M (like the range fix);
# residuals past this are a wrong wall.
SONAR_FRONT_MAX_ERROR_M = 0.10
# Fallback to the turning reference (CLOSEST_OBSTACLE_AS_REFERENCE / sweep):
# only at a cell where the side sonars could not correct the pose, and only
# once SWEEP_EVERY_N_LEGS cells went by without any lateral correction.
# False: the turning reference never runs while the side sonars are on.
SIDE_SONAR_FALLBACK = True

# ---------------------------------------------------------------------------
# Reverse instead of a 180 deg turn (runner/leg.py)
#
# A leg that leaves the cell straight BACK (180 deg from the kart's heading)
# is driven in reverse (drive_distance < 0) instead of turned around -- but
# only when the leg AFTER it starts with a +-90 deg turn 
# reverse one is always driven forward. No rear sensor: the cells reversed
# into are the plan's, already known to be free.
# ---------------------------------------------------------------------------
REVERSE_INSTEAD_OF_180 = False

# ---------------------------------------------------------------------------
# Heading (and lateral) from fitted sonar lines (runner/line_fit.py)
#
# FEATURE FLAG. One measurement of the sonars at one spot cannot see a small
# heading error (the beams only tilt, the readings change by 1/cos). Three
# measurements along the heading can: every EVERY_N_CELLS cells, at a cell
# the kart goes STRAIGHT through, the next leg starts with
#     drive -f*L, measure  ->  drive +f*L, measure  ->  drive +f*L, measure
# (f = LINE_FIT_MOVE_FRACTION, L the cell). Each side sonar's hit points --
# measured and raytraced from the believed poses -- make two lines; the angle
# between them is the heading error, their gap at the last stop the lateral
# error (drift included). Left and right are averaged (best case); the front
# cannot give a heading from stops along its own beam (its points coincide),
# it gives the longitudinal error and an odometry scale check. One
# re-anchor applies the three; the leg's goto then drives the kart onto the
# corrected line.
# ---------------------------------------------------------------------------
MULTI_SENSOR_LINE_FIT_HEADING_CORRECTION_FEATURE = True
MULTI_SENSOR_LINE_FIT_HEADING_CORRECTION_EVERY_N_CELLS = 6
LINE_FIT_MOVE_FRACTION = 0.35
# Side lines needed for a heading (1: one wall is enough; 2: only corridors).
LINE_FIT_MIN_SIDE_LINES = 1
# Only walls ONE cell away: a sonar is used only when its map wall is the
# obstacle cell right next to the session cell (at (1,1): (0,1), (2,1),
# (1,0), (1,2); an adjacent map edge counts). A cell without it does not run
# the session -- it stays due for the next one that has it. The front faces
# the leg's next (free) cell, so with this on it never gives a longitudinal.
LINE_FIT_ADJACENT_WALLS_ONLY = True
# The kart must face the leg's axis within this to start (stops along it).
LINE_FIT_MAX_START_OFF_AXIS_DEG = 8.0
# Gates: measured points this far (rms, m) off their fitted line = one bad
# reading; headings past MAX = a wrong wall; two sides further apart than
# AGREE = something else in view -- no heading then.
# 6 -> 8 mm and 8 -> 12 deg (2026-11-26): with the fusion the chi-square gate
# judges a heading by the belief's own uncertainty; the run's two line fits
# were refused at rms 6.9 mm and at -8.1 deg, the moments they were needed.
LINE_FIT_MAX_RMS_M       = 0.008
LINE_FIT_MAX_HEADING_DEG = 12.0
LINE_FIT_SIDES_AGREE_DEG = 2.5
# Heading corrections under this are noise (~0.6-1 deg per side over 0.9 L).
LINE_FIT_MIN_HEADING_DEG = 0.4
LINE_FIT_GAIN            = 1.0
# Lateral / longitudinal from the same session, with the side sonars' and the
# front's own wrong-wall limits.
LINE_FIT_APPLY_LATERAL      = True
LINE_FIT_APPLY_LONGITUDINAL = True
LINE_FIT_MIN_CORRECTION_M   = 0.005

# FEATURE FLAG (runner/line_fit.py preplanned_stops). Instead of backing up
# -f*L in the cell it is in, the kart starts the session ONE CELL BEFORE: at
# the boundary of A, when the line fit is due and the leg goes on straight to
# B, it takes the leg over -- no goto to B's centre:
#     drive ~L/2 (to just inside B), measure
#     drive f*L, measure, ... while the stop is still on B's box
# N stops, as many as fit between B's entry and the MEASURABLE END of B's
# box: the last stop where f*L more would put the sonar on the next box. The
# session cell is B (walls only on B's neighbours, LINE_FIT_ADJACENT_WALLS_ONLY).
# The fit and the correction are the usual ones; then the kart has arrived at
# B and B's arrival chain runs from the corrected pose (Recenter, ...).
# Not possible from A (no wall on B's sides, a turn, a reverse leg): it stays
# due for the next boundary. Off: the usual backwards three-stop session.
PREPLANNED_LINE_FIT_HEADING_FIX = False
# Every stop, give or take this much of drive error, must still be on B's box:
# the first stop is this far inside B, the last this far from B's exit.
PREPLANNED_LINE_FIT_EDGE_MARGIN_M = 0.01
# Fewer stops than this fit on the box: not here.
PREPLANNED_LINE_FIT_MIN_STOPS = 3
# Upper bound with a small LINE_FIT_MOVE_FRACTION.
PREPLANNED_LINE_FIT_MAX_STOPS = 8

# ---------------------------------------------------------------------------
# The fit itself (runner/scan_fit.py)
# ---------------------------------------------------------------------------
# Half-width of the (dx, dy) search window. Just over half a cell: a genuine
# error larger than this is a lost pose rather than drift, and a wider window
# mostly lets the search find a convincing wrong answer against the next cell's
# walls.
SCAN_FIT_MAX_SHIFT_M = 0.20

# Two-pass grid: coarse over the window, then fine around the winner. The
# product is ~250 candidate positions and a few hundred raycasts each -- tens
# of milliseconds, which is why the sweep runs the fit on a worker thread
# rather than inline (see runner/sweep.py).
SCAN_FIT_COARSE_STEP_M = 0.03
SCAN_FIT_FINE_STEP_M = 0.005

# Fewest samples that may produce a fit. Two readings at distinct headings are
# the formal minimum for 2 DOF; 4 is where the measured error stops having a
# tail. On tcc.maze with 1 cm noise, median lateral error and the rate of
# gross (>3 cm) failures:
#
#     min 3 -> 0.27 cm median,  5 gross in 494 fits
#     min 4 -> 0.25 cm median,  0 gross in 289 fits
#
# The cost of the higher bar is fits refused, not fits made badly, and a
# refused fit leaves the belief alone -- the safe direction.
SCAN_FIT_MIN_SAMPLES = 4

# Fraction of the worst residuals dropped before summing. ZERO, deliberately,
# and this one is counter-intuitive enough to be worth the measurement.
#
# Trimming is the right instinct with many samples: one reading through an
# opening the map does not model is off by a whole cell, and squaring makes it
# worth hundreds of good ones. But a sweep yields ~4 samples, and a 2-DOF fit
# needs 2 -- so dropping 25% of four samples throws away one of the readings
# that was pinning the answer, leaving the fit underdetermined and free to
# slide. Measured on tcc.maze, 1 cm noise, p90 of the lateral error and gross
# failures out of 289 fits:
#
#     trim 0.00 -> p90 0.82 cm,   0 gross
#     trim 0.15 -> p90 1.27 cm,  19 gross
#     trim 0.25 -> p90 8.68 cm,  42 gross
#
# An 8.68 cm p90 error is worse than the drift being corrected. Robustness
# here comes from SCAN_FIT_MIN_SAMPLES and the observability gate instead; if
# the sweep is ever made dense enough to have samples to spare, revisit this
# with the same measurement.
SCAN_FIT_TRIM_FRACTION = 0.0

# ---------------------------------------------------------------------------
# Observability gate (runner/scan_fit.py: longitudinal_is_observable)
#
# In a straight corridor with no wall ahead in range, longitudinal position is
# UNOBSERVABLE: the side walls look identical wherever the kart sits along
# them. Measured directly -- the trimmed cost is exactly 0.0 across the whole
# +-16 cm window, so the fit's longitudinal number is whatever the search
# happened to touch first. On tcc.maze's open cells it came out at -16 to
# -18 cm against a true +2 cm.
#
# Acting on that would drive the kart up to 16 cm the wrong way to correct 2.
# So the longitudinal component is reported only when the cost actually RISES
# as the candidate moves along the heading, by at least this much relative to
# the cost at the optimum. Lateral is unaffected: it is well observed in
# exactly the geometry where longitudinal is not (side walls are what a sweep
# sees best), and it is the component with no other corrector.
SCAN_FIT_OBSERVABLE_MIN_RISE = 1e-6

# How far along the heading the gate probes for that rise. Large enough to
# leave the flat floor of a genuine minimum, small enough to stay inside the
# search window.
SCAN_FIT_OBSERVABLE_PROBE_M = 0.04

# Reject a fit that does not improve the residuals by at least this factor:
# rms_after < rms_before * this. A fit that explains the readings no better
# than the uncorrected pose did is not evidence of an error, it is the search
# finding noise -- and shifting the belief on it adds error.
SCAN_FIT_MIN_IMPROVEMENT = 0.9

# Ceiling on the lateral correction applied to the belief in one sweep. Same
# role as RANGE_FIX_MAX_CORRECTION_M: beyond this the fit is claiming the kart
# is most of a cell from where odometry says, which is a wrong-cell hypothesis
# rather than drift, and acting on it would teleport the belief.
SCAN_FIT_MAX_LATERAL_M = 0.10

# ---------------------------------------------------------------------------
# THE OPEN RISK IN THIS WHOLE FEATURE: the beam is a cone, not a ray
#
# Everything above is measured against raycasts -- one ray per sample, hitting
# exactly what it points at. A real HC-SR04 returns the NEAREST echo anywhere in
# a ~15 degree cone, and `scan_fit` predicts ranges along the ray. Modelling the
# cone (nearest of several rays across +-7.5 deg) and re-running the tcc.maze
# study, lateral error against a true offset:
#
#     cone half-angle   median   p90     fits with >3 cm error
#     0.0 deg (ray)     0.25 cm  0.81 cm    0.0%
#     2.0 deg           0.63 cm  1.41 cm    1.1%
#     4.0 deg           1.28 cm  3.08 cm   11.5%
#     7.5 deg (real)    2.48 cm  4.82 cm   37.8%
#
# At the real cone width better than a third of fits are grossly wrong, and a
# gross fit is acted on -- the caller shifts the belief by it. Raising
# RANGE_FIX_MAX_TRUSTED_M to 0.90 was tried: it lifts the tcc.maze yield from
# 7/17 to 12/17 cells and costs nothing under ideal rays, but under the cone
# model it is no better (46/107 gross vs 37/98), because the cone, not the
# range ceiling, is what dominates. So the ceiling stays at 0.45.
#
# What this means practically: the numbers above are an upper bound on how well
# the sweep can work, and the bench will land somewhere between the ray and
# cone rows. Before trusting the lateral correction on hardware, measure the
# real sensor's spread by parking the kart at a known offset and sweeping --
# if it looks like the 7.5 deg row, the fit needs a cone-aware forward model
# (predict the min over a fan, not a single ray) rather than tighter gates.
# That is a bigger change than this one and is why it has not been made here.
# ---------------------------------------------------------------------------

# Frames spent looking at one sweep heading before moving on. Telemetry repeats
# its cached front reading between sensor updates, so "wait until we have N
# distinct readings" can wait forever -- and a heading pointed at open space
# never yields one at all. This bounds both cases; a heading that produced at
# least one real reading still contributes a sample from however many it got.
SWEEP_MAX_LOOKS_PER_ANGLE = 30

# How long the fit's search parks the worker thread at a row boundary, so the
# render loop gets the GIL. Measured against a CPU-bound worker, worst wait for
# the main thread: no yield 17.5 ms, time.sleep(0) 26.0 ms (worse -- it does not
# force a switch in CPython 3.14 and adds a syscall), time.sleep(5e-4) 2.8 ms.
# Small enough that the fit still finishes in well under a second.
SCAN_FIT_YIELD_S = 0.0005


# Per-boundary CSV of what every corrector measured and did (runner/arrival_log.py,
# maze_solver/logs/).
ARRIVAL_LOG_ENABLED = True

# The camera pose fix's constants (v1, v2 and the safety check) live in
# runner/camera_fix_constants.py.


# ---------------------------------------------------------------------------
# POSE FUSION (plan_todo.md, steps 0-1): every belief correction goes through
# LiveMazeRunner._apply_correction as a `Measurement` (runner/pose_measure.py)
# -- rows "h . e = z +- sigma" on the error e = true - believed pose, world
# frame. runner/pose_estimator.py keeps the covariance P of that error, grown
# by the odometry between corrections (Q below) and shrunk by each row.
#
#   POSE_FUSION_ENABLED = False  -> every module still corrects with its own
#       hard overwrite (gain 1, own deadbands), exactly as before. The
#       estimator runs alongside in SHADOW: it logs the innovation, the gate and
#       what it would have applied (logs/corrections_*.csv), nothing else.
#   POSE_FUSION_ENABLED = True   -> the anchor moves by the Kalman update
#       instead: each row weighted by P against its sigma, gated by the
#       normalised innovation (chi-square, FUSION_GATE_*), the heading error the
#       odometry has turned into lateral drift corrected with it.
#
# The module's own refusals (wrong wall, out of range, too far off-axis) still
# decide what becomes a row at all; the fixed deadbands (1-2 cm) no longer do:
# a small residual is a row too -- an observation that the error IS small.
# ---------------------------------------------------------------------------
POSE_FUSION_ENABLED = True

# The line fit / camera become due by uncertainty as well as by count: due
# when the heading sigma (line fit) or the position sigma (camera) passes the
# threshold, even before their every-N counter. Only with POSE_FUSION_ENABLED.
POSE_FUSION_ADAPTIVE_CADENCE = True
FUSION_LINE_FIT_SIGMA_DEG = 2.0
FUSION_CAMERA_SIGMA_M = 0.03

# Initial uncertainty: the operator places the kart by eye on the start cell.
FUSION_P0_XY_M = 0.01
FUSION_P0_TH_DEG = 1.0

# Process noise, as random walks (sigma grows with the square root of the
# motion). Seeded from the 2026-11-19 runs and the thesis numbers (5.7 mm of
# centre drift per 90 deg turn, CMA-ES tuning; ~1 cm shortfall per leg).
#
# CHECKED against tools/simulated_real_based_model.py (a kart fitted to the
# 19/11 log, tools/real_based_model.json): the Q, P0 and sigmas DERIVED from
# that model (each row's real error, the model's own noise -- `defaults`) come
# within ~30 % of these, and do no better: fusion alone, 14 replays of the 13
# routes, lateral rms 1.07 cm with these vs 1.11 derived (legacy 1.62), heading
# 2.46 vs 2.53 deg (legacy 3.77), NIS 1.06 vs 1.35. Kept; the model's one
# clear finding on a sigma is that the line fit's heading is quantisation-
# limited (whole cm over 21 cm of stops: ~+-2.7 deg, ~2x its rms-based sigma).
FUSION_Q_LONG_M_PER_SQRT_M = 0.015     # along the motion
FUSION_Q_LAT_M_PER_SQRT_M = 0.008      # across it (scrub, steering)
# Heading x1.7 (2026-11-26, logs/corrections_20261126_112011.csv and
# _105605.csv): the in-motion heading rows had NIS mean 2.8 (median 1.5) --
# the filter thought it knew the heading better than it did, so each heading
# measurement was under-applied and the error lingered for legs. Scaling the
# heading prior by 3 (sigma by 1.7) brings those 47 rows to NIS mean 1.04,
# median 0.50 (target 1, 0.45). 87 quarter turns in 26 m: the random part of
# a turn is ~2 deg, not ~1.
FUSION_Q_TH_DEG_PER_SQRT_M = 0.85      # heading, from driving
FUSION_Q_TH_DEG_PER_SQRT_RAD = 1.7     # heading, from turning in place
FUSION_Q_XY_M_PER_SQRT_RAD = 0.005     # centre drift while turning in place
FUSION_Q_TH_DEG_PER_SQRT_S = 0.02      # residual gyro drift (Pi zero-rate filter)
# Slipping wheels / a leg that stopped short: the odometry is not trusted.
FUSION_SLIP_INFLATE_M = 0.03
FUSION_BLOCKED_INFLATE_M = 0.02

# Measurement sigmas (one row each).
FUSION_SIGMA_SIDE_PAIR_M = 0.006       # half-difference of the pair (1 cm steps)
# One side: + the unknown common bias. 0.012 -> 0.016 after the first real run
# with the fusion on (logs/corrections_20261126_105605.csv): 25 single-side
# rows had NIS mean 1.91 (median 0.56) -- ~1.4x too confident; the pair (0.006)
# was right at 0.82.
FUSION_SIGMA_SIDE_SINGLE_M = 0.016
FUSION_SIGMA_FRONT_M = 0.008           # front sonar, + FRONT_PER_M of the range
FUSION_SIGMA_FRONT_PER_M = 0.03
FUSION_SIGMA_RANGE_FIX_M = 0.010       # the moving-blocked range fix: worse
FUSION_SIGMA_SWEEP_M = 0.015
FUSION_SIGMA_LINE_LAT_M = 0.006
FUSION_SIGMA_LINE_LONG_M = 0.008
FUSION_SIGMA_LINE_TH_MIN_DEG = 0.3
# Camera: its own std, times this (Appendix D: right-looking std, wrong fits).
FUSION_CAMERA_STD_SCALE = 3.0
FUSION_SIGMA_CAMERA_M = 0.02
FUSION_SIGMA_CAMERA_DEG = 2.0

# Gate: a row whose normalised innovation y^2/S passes this (chi-square, 1 dof,
# 99%) is refused -- unless the same axis (any source) was already refused this
# many times in a row: then the estimator was overconfident, and P is widened
# along that row until the innovation is plausible before taking it.
FUSION_GATE_CHI2 = 6.63
# Calibrated on tools/simulated_real_based_model.py (the 19/11 run): 0 -- a row
# that passed its module's own gates (wrong wall, range, alignment) is never
# dropped; past the chi-square it widens P instead. Refusing (1-2) let an
# unseen heading error of a turn diverge the belief: lateral rms 0.89 cm with
# 0, 1.44 with 1, 3.86 with 2 (legacy 1.64).
FUSION_GATE_MAX_REFUSALS = 0
# Confirmation instead of forcing (2026-11-28 run: ONE in-motion heading of
# -10.3 deg, NIS 7.47, was forced through as -9.55 deg and the next turn hit
# (6, 0)). A row past the gate widens P along it as before, but does NOT move
# the belief: it is held, per axis, and the next row of that axis decides --
# a real error shows again and now fits the wider P (accepted as usual), or
# agrees with the held one (accepted, forced); a spurious one is not seen
# again and changes nothing. False: the old FUSION_GATE_MAX_REFUSALS rule.
FUSION_GATE_CONFIRM = True

# Per-measurement CSV of rows, innovations, gates and P (logs/corrections_*.csv).
CORRECTION_LOG_ENABLED = True


# ---------------------------------------------------------------------------
# ERROR MEMORY (plan_todo.md step 2, runner/error_memory.py): the systematic
# part of the motion error -- heading per radian turned each way and per metre,
# odometry scale, how far each leg mode stops short -- learned from every
# applied correction and kept across runs in logs/error_memory.json.
#
#   ERROR_MEMORY_ENABLED  learn and save (changes nothing the kart does)
#   ERROR_MEMORY_APPLY    also USE it: goto targets moved by the learned
#                         shortfall, the expected heading/scale error of each
#                         leg added to the belief on arrival, before the
#                         sensors look. Off until a run or two show stable
#                         numbers (the HUD and the end-of-run line print them).
# ---------------------------------------------------------------------------
ERROR_MEMORY_ENABLED = True
ERROR_MEMORY_APPLY = True
# One memory per kart and floor: a different floor starts from scratch.
ERROR_MEMORY_KEY = "lafvin|default"
ERROR_MEMORY_FORGET = 0.98            # RLS forgetting: ~50 fixes of memory
ERROR_MEMORY_MIN_SAMPLES = 6
ERROR_MEMORY_Z = 2.0                  # |b| > Z * se to be used
ERROR_MEMORY_MAX_SHORTFALL_M = 0.03
ERROR_MEMORY_MAX_TURN_DEG_PER_RAD = 3.0
ERROR_MEMORY_MAX_SCALE = 0.05
# The scale is only USED when it can be told apart from the front sonar's
# constant bias: with every fix one leg (~0.3 m) after the last, "scale x
# distance" and "constant" are the same column (2026-11-26: a -3.9 % scale
# applied ~1 cm per leg). Correlation of the two estimates past this: unused.
ERROR_MEMORY_MAX_SCALE_BIAS_CORR = 0.9
# The scale's own switch, off: the 2026-11-26 run learned -3.9 +- 1.1 %
# (significant, separable: correlation -0.49) where the 19/11 model says
# -0.8 %, with the front sonar's bias uncompensated. Until a run with
# SONAR_FRONT_BIAS_M shows whether it stays, only the shortfall and the
# heading terms are applied.
ERROR_MEMORY_APPLY_SCALE = False
# Feed-forward smaller than these is left for the next arrival.
ERROR_MEMORY_MIN_APPLY_M = 0.002
ERROR_MEMORY_MIN_APPLY_DEG = 0.1


# ---------------------------------------------------------------------------
# IN-MOTION SONAR FIT (plan_todo.md step 3, runner/motion_fit.py): after every
# leg, the side-sonar frames recorded WHILE it drove (SonarService) fitted to
# the walls of each traversed cell box, like the stop-based line fit but with
# no stops. Rows only: with POSE_FUSION_ENABLED off it is logged, not applied.
# ---------------------------------------------------------------------------
IN_MOTION_SONAR_FIT = True
IN_MOTION_MAX_OFF_AXIS_DEG = 3.0      # frames further off the grid axis: turning
IN_MOTION_BOX_MARGIN_M = 0.01         # samples this far inside the cell box
IN_MOTION_MIN_SAMPLES = 6
IN_MOTION_MIN_SPAN_M = 0.08
IN_MOTION_MIN_KEEP_FRACTION = 0.7     # of a side's samples on the neighbour wall
IN_MOTION_SIGMA_SCALE = 1.5           # moving: latency, vibration
# A single side's lateral while moving: kept at the old 1.2 cm x 1.5, its NIS
# on the 2026-11-26 run was 1.18 (the parked single-side sigma above rose).
IN_MOTION_SIGMA_LAT_SINGLE_M = 0.018
# A heading from ONE line (one side, one cell box) past this is not credible
# (a turn gives ~2 deg, 2.5 sigma ~5 deg; the 2026-11-28 -10.3 deg came from
# the single right side by the (6, 3) opening): it is not fused, the heading
# sigma grows by IN_MOTION_SUSPECT_INFLATE x the claim, and the stop-based
# line fit is due at the next leg that allows it. 0: off.
IN_MOTION_SINGLE_LINE_MAX_DEG = 5.0
IN_MOTION_SUSPECT_INFLATE = 0.5
# Frames SonarService keeps: a whole leg at 15 Hz (~10 s).
SONAR_SERVICE_MAX_FRAMES = 256


# ---------------------------------------------------------------------------
# SONAR CONE MODEL (plan_todo.md step 4, runner/sonar_cone.py): the side
# sonar session's check of each reading against the map.
#   * a residual past the fixed limit that a box corner INSIDE the cone
#     explains is reported as that corner ("quina ... no cone"), not as
#     "parede errada?";
#   * with POSE_FUSION_ENABLED the limits widen to SONAR_GATE_K sigma of the
#     belief along the beam (+ the sensor), never past SONAR_HARD_MAX_ERROR_M
#     -- after many cells without a fix, 12 cm is drift, not a wrong wall.
# Readings stay medians of whole cm: the parked HC-SR04's noise (+-0.3 cm,
# thesis 4.13.5) is smaller than its 1 cm step, so a mean would not resolve
# below it (plan_todo_impacts.md, section 3); the rows' sigmas model the step.
# ---------------------------------------------------------------------------
SONAR_CONE_MODEL = True
SONAR_CONE_HALF_ANGLE_DEG = 7.5       # half of the datasheet's 15 deg
SONAR_CONE_RAYS = 7
SONAR_CONE_CORNER_M = 0.02            # cone this much shorter than the ray: a corner
SONAR_GATE_K = 3.0
SONAR_SENSOR_SIGMA_M = 0.01
SONAR_HARD_MAX_ERROR_M = 0.25


# ---------------------------------------------------------------------------
# ADAPTIVE SENSOR TRUST (plan_todo.md step 5, runner/pose_estimator.py): per
# source and axis, a multiplier on the row's variance, learned from
#   * its normalised innovation: running mean above TRUST_NIS_HIGH -> the
#     source is noisier than its sigma says (variance x TRUST_STEP), below
#     TRUST_NIS_LOW -> better (/ TRUST_STEP);
#   * being UNDONE: a later row of another source, with the kart still where
#     it was, pulls the same axis back by TRUST_UNDONE_FRACTION of what this
#     source moved it -- the camera v2 distrust (thesis Table 24) generalised.
# Kept in logs/error_memory.json with the memory. Only with POSE_FUSION.
# ---------------------------------------------------------------------------
ADAPTIVE_SENSOR_TRUST = False
TRUST_NIS_ALPHA = 0.1
TRUST_NIS_HIGH = 1.5
TRUST_NIS_LOW = 0.5
TRUST_STEP = 1.2
TRUST_MIN = 0.5
TRUST_MAX = 10.0
TRUST_MIN_COUNT = 5
TRUST_UNDONE_FRACTION = 0.5
TRUST_UNDONE_STEP = 1.3
TRUST_UNDONE_MAX_TRAVEL_M = 0.02
