"""
Turn clearance over an ENVELOPE of poses, compiled with Numba (FAST_MODE).

turn_clearance.py checks one pose: the belief. FAST_MODE measures less, so
before a turn it checks every pose of a small grid around the belief
(+-FAST_TURN_ENVELOPE_LAT_M across the heading, +-..._LONG_M along it,
+-..._DEG of heading: 27 poses) and, when any would touch a wall, looks for
the forward/back move that clears ALL of them -- the turn "extrapolated" to
the worst pose the belief could be hiding. That is 27x the geometry of the
single-pose check (a few hundred ms in Python in the worst case, ~1 ms here).

The kernels are the same geometry as turn_clearance.py (body rectangle vs
axis-aligned wall boxes, separating axis test; touching does not count; the
move only has to touch nothing NEW), on numpy arrays. Without Numba they run
as plain Python, same results, slower. `warmup()` compiles them (cached on
disk after the first run) so the first turn of a run does not pay for it.
"""
from __future__ import annotations

import math
import threading
from typing import Optional, Tuple

import numpy as np

from runner.constants import (FAST_TURN_ENVELOPE_DEG, FAST_TURN_ENVELOPE_LAT_M,
                              FAST_TURN_ENVELOPE_LONG_M, KART_BOX_FORWARD_M,
                              KART_LENGTH_M, KART_TURN_CLEAR_EXTRA,
                              KART_TURN_CLEAR_STEP_M, KART_TURN_MARGIN_M,
                              KART_TURN_MAX_CLEAR_MOVE_M, KART_WIDTH_M,
                              RECENTER_MIN_STEP_M)

try:                                            # pragma: no cover - env dependent
    from numba import njit
    HAVE_NUMBA = True
except Exception:                               # noqa: BLE001
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

TURN_SAMPLE_DEG = 2.0                           # as turn_clearance.py
PATH_SAMPLE_M = 0.01


# -- kernels --------------------------------------------------------------------
@njit(cache=True)
def _corners(x, y, th, a, b, fwd, out):
    c = math.cos(th)
    s = math.sin(th)
    cx = x + c * fwd
    cy = y + s * fwd
    us = (a, -a, -a, a)
    vs = (b, b, -b, -b)
    for k in range(4):
        out[k, 0] = cx + c * us[k] - s * vs[k]
        out[k, 1] = cy + s * us[k] + c * vs[k]


@njit(cache=True)
def _overlap(cr, x0, y0, x1, y1):
    minx = min(cr[0, 0], cr[1, 0], cr[2, 0], cr[3, 0])
    maxx = max(cr[0, 0], cr[1, 0], cr[2, 0], cr[3, 0])
    miny = min(cr[0, 1], cr[1, 1], cr[2, 1], cr[3, 1])
    maxy = max(cr[0, 1], cr[1, 1], cr[2, 1], cr[3, 1])
    if maxx <= x0 or minx >= x1 or maxy <= y0 or miny >= y1:
        return False
    bx = (x0, x1, x1, x0)
    by = (y0, y0, y1, y1)
    for i in range(2):
        nx = -(cr[i + 1, 1] - cr[i, 1])
        ny = cr[i + 1, 0] - cr[i, 0]
        rmin = 1e18
        rmax = -1e18
        qmin = 1e18
        qmax = -1e18
        for k in range(4):
            r = nx * cr[k, 0] + ny * cr[k, 1]
            q = nx * bx[k] + ny * by[k]
            rmin = min(rmin, r)
            rmax = max(rmax, r)
            qmin = min(qmin, q)
            qmax = max(qmax, q)
        if rmax <= qmin or qmax <= rmin:
            return False
    return True


@njit(cache=True)
def _first_hit(walls, x, y, th, a, b, fwd, cr):
    _corners(x, y, th, a, b, fwd, cr)
    for w in range(walls.shape[0]):
        if _overlap(cr, walls[w, 0], walls[w, 1], walls[w, 2], walls[w, 3]):
            return w
    return -1


@njit(cache=True)
def _turn_first_hit(walls, x, y, th0, delta, a, b, fwd, cr):
    n = max(1, int(math.ceil(abs(delta) * 180.0 / math.pi / TURN_SAMPLE_DEG)))
    for i in range(n + 1):
        w = _first_hit(walls, x, y, th0 + delta * i / n, a, b, fwd, cr)
        if w >= 0:
            return w
    return -1


@njit(cache=True)
def env_turn_hit(walls, poses, delta, a, b, fwd):
    """Index of the first wall any envelope pose touches turning by `delta`,
    or -1."""
    cr = np.empty((4, 2))
    for p in range(poses.shape[0]):
        w = _turn_first_hit(walls, poses[p, 0], poses[p, 1], poses[p, 2], delta,
                            a, b, fwd, cr)
        if w >= 0:
            return w
    return -1


@njit(cache=True)
def _move_clear_one(walls, x, y, th, delta, d, a, b, fwd, cr, already):
    c = math.cos(th)
    s = math.sin(th)
    _corners(x, y, th, a, b, fwd, cr)
    for w in range(walls.shape[0]):
        already[w] = _overlap(cr, walls[w, 0], walls[w, 1], walls[w, 2], walls[w, 3])
    n = max(1, int(math.ceil(abs(d) / PATH_SAMPLE_M)))
    for i in range(1, n + 1):
        t = d * i / n
        _corners(x + c * t, y + s * t, th, a, b, fwd, cr)
        for w in range(walls.shape[0]):
            if not already[w] and _overlap(cr, walls[w, 0], walls[w, 1],
                                           walls[w, 2], walls[w, 3]):
                return False
    return _turn_first_hit(walls, x + c * d, y + s * d, th, delta, a, b, fwd, cr) < 0


@njit(cache=True)
def env_move_clear(walls, poses, delta, d, a, b, fwd):
    """Every envelope pose can drive `d` along its own heading touching
    nothing new, then turn by `delta` touching nothing."""
    cr = np.empty((4, 2))
    already = np.zeros(walls.shape[0], dtype=np.bool_)
    for p in range(poses.shape[0]):
        if not _move_clear_one(walls, poses[p, 0], poses[p, 1], poses[p, 2], delta, d,
                               a, b, fwd, cr, already):
            return False
    return True


@njit(cache=True)
def env_clearing_move(walls, poses, delta, step, lo, n, extra, max_move, a, b, fwd):
    """turn_clearance.clearing_move over the envelope: the nearest d (forward
    first at each distance) clearing every pose, plus `extra` of it when that
    is clear too; NaN when nothing up to max_move works."""
    for i in range(lo, n + 1):
        for sign in (1.0, -1.0):
            d = sign * i * step
            if not env_move_clear(walls, poses, delta, d, a, b, fwd):
                continue
            more = d * (1.0 + extra)
            if abs(more) <= max_move and env_move_clear(walls, poses, delta, more,
                                                         a, b, fwd):
                return more
            return d
    return math.nan


# -- Python side ------------------------------------------------------------------
def _dims(margin: float = KART_TURN_MARGIN_M) -> Tuple[float, float, float]:
    return (KART_LENGTH_M / 2.0 + margin, KART_WIDTH_M / 2.0 + margin,
            KART_BOX_FORWARD_M)


def envelope(x: float, y: float, th: float, lat: float = FAST_TURN_ENVELOPE_LAT_M,
             lon: float = FAST_TURN_ENVELOPE_LONG_M,
             deg: float = FAST_TURN_ENVELOPE_DEG) -> np.ndarray:
    """(27, 3) poses: the belief and every -/0/+ combination of the three
    uncertainties."""
    c, s = math.cos(th), math.sin(th)
    out = []
    for da in (0.0, -lon, lon):
        for db in (0.0, -lat, lat):
            for dt in (0.0, -math.radians(deg), math.radians(deg)):
                out.append((x + c * da - s * db, y + s * da + c * db, th + dt))
    return np.array(out, dtype=np.float64)


def _walls(view, origin, cell_length, x, y, reach):
    from runner.turn_clearance import wall_boxes
    boxes = wall_boxes(view, origin, cell_length, x, y, reach)
    cells = [c for c, _b in boxes]
    arr = (np.array([b for _c, b in boxes], dtype=np.float64) if boxes
           else np.zeros((0, 4), dtype=np.float64))
    return cells, arr


def _reach(extra: float) -> float:
    a, b, fwd = _dims()
    return (math.hypot(a + abs(fwd), b) + FAST_TURN_ENVELOPE_LAT_M
            + FAST_TURN_ENVELOPE_LONG_M + extra + 0.05)


def envelope_turn_hits(view, origin, cell_length, x, y, th0: float, delta: float,
                       poses: Optional[np.ndarray] = None) -> Optional[tuple]:
    """The wall cell some envelope pose touches turning by `delta`, or None."""
    if poses is None:
        poses = envelope(x, y, th0)
    cells, walls = _walls(view, origin, cell_length, x, y, _reach(0.0))
    if not cells:
        return None
    w = env_turn_hit(walls, poses, float(delta), *_dims())
    return None if w < 0 else cells[w]


def envelope_clearing_move(view, origin, cell_length, x, y, th0: float, delta: float,
                           poses: Optional[np.ndarray] = None) -> Optional[float]:
    """Metres to drive along th0 so that every envelope pose clears the move
    and the turn (turn_clearance.clearing_move's rules), or None."""
    if poses is None:
        poses = envelope(x, y, th0)
    cells, walls = _walls(view, origin, cell_length, x, y,
                          _reach(KART_TURN_MAX_CLEAR_MOVE_M * (1.0 + KART_TURN_CLEAR_EXTRA)))
    step = KART_TURN_CLEAR_STEP_M
    lo = int(math.ceil(RECENTER_MIN_STEP_M / step))
    n = int(round(KART_TURN_MAX_CLEAR_MOVE_M / step))
    d = env_clearing_move(walls, poses, float(delta), step, lo, n,
                          KART_TURN_CLEAR_EXTRA, KART_TURN_MAX_CLEAR_MOVE_M, *_dims())
    return None if math.isnan(d) else float(d)


_warm = {"done": False}


def warmup(background: bool = True) -> None:
    """Compile the kernels once (Numba caches them on disk after the first
    run). In a thread by default, so the runner never waits for it."""
    def go():
        try:
            walls = np.array([[0.15, -0.15, 0.45, 0.15]], dtype=np.float64)
            poses = envelope(0.0, 0.0, 0.0)
            env_turn_hit(walls, poses, 1.0, *_dims())
            env_clearing_move(walls, poses, 1.0, 0.005, 3, 4, 0.1, 0.12, *_dims())
        finally:
            _warm["done"] = True

    if _warm["done"] or not HAVE_NUMBA:
        _warm["done"] = True
        return
    if background:
        threading.Thread(target=go, name="numba-warmup", daemon=True).start()
    else:
        go()
