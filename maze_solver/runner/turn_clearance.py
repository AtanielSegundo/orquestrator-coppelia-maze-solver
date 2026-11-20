"""
Will an in-place turn put the kart's body into a wall? And if so, how far to
drive forward or back first so it does not.

The kart is a KART_LENGTH_M x KART_WIDTH_M rectangle (plus
KART_TURN_MARGIN_M all round) whose centre sits KART_BOX_FORWARD_M ahead of
the point it turns about (the tracked/odometry centre). A turn sweeps that
rectangle from the current heading to the target one; it is sampled every
TURN_SAMPLE_DEG and each sample is tested against the wall cells around the
kart -- the live maze (file walls AND discovered obstacles, all real boxes)
and, with SONAR_BORDER_IS_WALL, the map's edge.

A centred kart turns freely: the half-diagonal (13.7 cm) is under half a
0.30 m cell. Off-centre by more than ~1.3 cm toward a wall, a corner can
reach it. Driving along the CURRENT heading can only take out the offset
along that heading, so `clearing_move` searches forward and back, nearest
first, for a spot from which the turn is clear and that the straight move
itself reaches without touching anything -- and returns that distance plus
KART_TURN_CLEAR_EXTRA (10 %) of it, when that is clear too. An offset across
the heading cannot be driven out this way; then there is no answer (None).

Pure geometry on the BELIEVED pose: as good as the belief, which is why the
sonars measure again after the move and before the turn.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Tuple

import Coppelia.helpers as cop

from runner.constants import (KART_BOX_FORWARD_M, KART_LENGTH_M, KART_TURN_CLEAR_EXTRA,
                              KART_TURN_CLEAR_STEP_M, KART_TURN_MARGIN_M,
                              KART_TURN_MAX_CLEAR_MOVE_M, KART_WIDTH_M,
                              RECENTER_MIN_STEP_M, SIDE_SONAR_NO_ECHO_CM,
                              SONAR_BORDER_IS_WALL, TURNING_IS_UNSAFE_SIDE_CM)

TURN_SAMPLE_DEG = 2.0
PATH_SAMPLE_M = 0.01

Box = Tuple[float, float, float, float]          # min x, min y, max x, max y


def kart_corners(x: float, y: float, th: float,
                 margin: float = KART_TURN_MARGIN_M) -> List[Tuple[float, float]]:
    """The body's four corners, world frame, for the turn centre at (x, y)."""
    a = KART_LENGTH_M / 2.0 + margin
    b = KART_WIDTH_M / 2.0 + margin
    c, s = math.cos(th), math.sin(th)
    cx, cy = x + c * KART_BOX_FORWARD_M, y + s * KART_BOX_FORWARD_M
    return [(cx + c * u - s * v, cy + s * u + c * v)
            for u, v in ((a, b), (-a, b), (-a, -b), (a, -b))]


def _overlaps(corners: List[Tuple[float, float]], box: Box) -> bool:
    """Rectangle (any angle) vs axis-aligned box, separating axis test.
    Touching edges do not count: only real overlap."""
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    if max(xs) <= box[0] or min(xs) >= box[2] or max(ys) <= box[1] or min(ys) >= box[3]:
        return False
    box_pts = [(box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])]
    for i in range(2):                            # the rectangle's two edge normals
        ex = corners[i + 1][0] - corners[i][0]
        ey = corners[i + 1][1] - corners[i][1]
        nx, ny = -ey, ex
        r = [nx * px + ny * py for px, py in corners]
        q = [nx * px + ny * py for px, py in box_pts]
        if max(r) <= min(q) or max(q) <= min(r):
            return False
    return True


def wall_boxes(view, origin, cell_length, x, y, reach: float,
               border_is_wall: bool = SONAR_BORDER_IS_WALL
               ) -> List[Tuple[Tuple[int, int], Box]]:
    """(cell, box) of every wall cell within `reach` of (x, y)."""
    rf, cf = cop.world_to_cell(origin, cell_length, x, y)
    r0, c0 = round(rf), round(cf)
    n = int(math.ceil(reach / cell_length)) + 1
    half = cell_length / 2.0
    out = []
    for r in range(r0 - n, r0 + n + 1):
        for c in range(c0 - n, c0 + n + 1):
            cell = (r, c)
            inside = view.in_bounds(cell)
            if inside and not view.is_wall(cell):
                continue
            if not inside and not border_is_wall:
                continue
            wx, wy, _ = cop.cell_to_world(origin, cell_length, cell)
            out.append((cell, (wx - half, wy - half, wx + half, wy + half)))
    return out


def _reach() -> float:
    a = KART_LENGTH_M / 2.0 + KART_TURN_MARGIN_M + abs(KART_BOX_FORWARD_M)
    b = KART_WIDTH_M / 2.0 + KART_TURN_MARGIN_M
    return math.hypot(a, b)


def _angles(th0: float, delta: float) -> Iterable[float]:
    n = max(1, int(math.ceil(abs(math.degrees(delta)) / TURN_SAMPLE_DEG)))
    return (th0 + delta * i / n for i in range(n + 1))


def pose_hit(walls, x, y, th) -> Optional[Tuple[int, int]]:
    corners = kart_corners(x, y, th)
    for cell, box in walls:
        if _overlaps(corners, box):
            return cell
    return None


def turn_hits(view, origin, cell_length, x, y, th0: float, delta: float
              ) -> Optional[Tuple[int, int]]:
    """The first wall cell the body touches turning in place at (x, y) from
    th0 by `delta` (rad, signed), or None when the turn is clear."""
    walls = wall_boxes(view, origin, cell_length, x, y, _reach() + 0.05)
    for th in _angles(th0, delta):
        hit = pose_hit(walls, x, y, th)
        if hit is not None:
            return hit
    return None


def _hits(walls, x, y, th) -> set:
    corners = kart_corners(x, y, th)
    return {cell for cell, box in walls if _overlaps(corners, box)}


def _move_clear(view, origin, cell_length, x, y, th0, delta, d) -> bool:
    """Driving `d` along th0 and then turning by `delta` touches nothing.
    The move only has to touch nothing NEW: a belief that already has the
    body in a wall (it is a little off) must still be able to back out."""
    c, s = math.cos(th0), math.sin(th0)
    walls = wall_boxes(view, origin, cell_length, x, y, _reach() + abs(d) + 0.05)
    already = _hits(walls, x, y, th0)
    n = max(1, int(math.ceil(abs(d) / PATH_SAMPLE_M)))
    for i in range(1, n + 1):
        t = d * i / n
        if _hits(walls, x + c * t, y + s * t, th0) - already:
            return False
    px, py = x + c * d, y + s * d
    return all(pose_hit(walls, px, py, th) is None for th in _angles(th0, delta))


def clearing_move(view, origin, cell_length, x, y, th0: float, delta: float
                  ) -> Optional[float]:
    """Metres to drive along th0 (+ forward, - back) before the turn so that
    neither the move nor the turn touches a wall: the nearest such distance
    plus KART_TURN_CLEAR_EXTRA of it (that margin only when it is clear too),
    never under RECENTER_MIN_STEP_M (shorter moves the kart does not make
    reliably). None when no distance up to KART_TURN_MAX_CLEAR_MOVE_M works."""
    step = KART_TURN_CLEAR_STEP_M
    lo = int(math.ceil(RECENTER_MIN_STEP_M / step))
    n = int(round(KART_TURN_MAX_CLEAR_MOVE_M / step))
    for i in range(lo, n + 1):
        for sign in (+1.0, -1.0):
            d = sign * i * step
            if not _move_clear(view, origin, cell_length, x, y, th0, delta, d):
                continue
            extra = d * (1.0 + KART_TURN_CLEAR_EXTRA)
            if (abs(extra) <= KART_TURN_MAX_CLEAR_MOVE_M
                    and _move_clear(view, origin, cell_length, x, y, th0, delta, extra)):
                return extra
            return d
    return None


def straight_path_clear(view, origin, cell_length, x, y, th: float,
                        s_from: float, s_to: float) -> Optional[Tuple[int, int]]:
    """The first wall cell the body touches driving along `th` between the
    offsets s_from and s_to (metres from (x, y)), or None when clear. Contacts
    the start pose already has (a belief a little off) do not count."""
    c, s = math.cos(th), math.sin(th)
    reach = _reach() + max(abs(s_from), abs(s_to)) + 0.05
    walls = wall_boxes(view, origin, cell_length, x, y, reach)
    already = _hits(walls, x, y, th)
    lo, hi = min(s_from, s_to), max(s_from, s_to)
    n = max(1, int(math.ceil((hi - lo) / PATH_SAMPLE_M)))
    for i in range(n + 1):
        t = lo + (hi - lo) * i / n
        new = _hits(walls, x + c * t, y + s * t, th) - already
        if new:
            return sorted(new)[0]
    return None


def turning_unsafe(side_cm, limit_cm: float = TURNING_IS_UNSAFE_SIDE_CM
                   ) -> Optional[Tuple[str, float]]:
    """TURNING_IS_UNSAFE: (side, cm) of the closest side sonar reading at or
    under `limit_cm` -- the kart is pressed against that wall and must not
    turn in place -- or None when every side reads more (or has no echo).
    `side_cm` is {"left"|"right": raw median cm or None}; readings under the
    sonar's trusted minimum count too: that close is exactly the case."""
    close = []
    for tag in ("left", "right"):
        cm = (side_cm or {}).get(tag)
        if cm is None or cm >= SIDE_SONAR_NO_ECHO_CM - 0.5:
            continue
        if cm <= limit_cm:
            close.append((tag, float(cm)))
    return min(close, key=lambda t: t[1]) if close else None
