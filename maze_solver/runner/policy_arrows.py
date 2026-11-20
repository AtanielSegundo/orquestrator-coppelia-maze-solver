"""Policy overlay (P): the RL agent's greedy action in every navigable cell,
like maze_impl/dynamic_maze_viewer.py's P -- except that a cell where the kart
TURNS draws an L instead of a straight arrow: the tail comes in from the side
the kart enters by, the corner is the cell centre, and the head (with the
triangle) leaves towards the next cell, a bent arrow. A U-turn (180 deg) is
drawn as the plain straight arrow in the new direction.

Where the kart comes FROM in a cell:
  - on the chain the kart itself is about to follow (its cell, then arrow
    after arrow), the cell it really arrives from -- for the kart's own cell,
    the cell it came from (trail) or its heading;
  - anywhere else, a neighbour whose arrow points into the cell, preferring
    one that keeps going straight (several can merge into one cell);
  - no neighbour points in (the start of a chain): straight arrow.

Directions are (dr, dc) grid steps; on screen x follows the column and y the
row, so a direction draws as (dc, dr).
"""
from typing import Dict, List, Optional, Sequence, Tuple

Cell = Tuple[int, int]
Dir  = Tuple[int, int]
Tri  = Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]

# Same proportions as the viewer's draw_policy (fractions of the cell side).
PAD_PCT, BODY_W_PCT, HEAD_W_PCT, BODY_H_PCT = 0.10, 0.10, 0.35, 0.75


def heading_dir(deg: float) -> Dir:
    """Grid heading (0 = col+, 90 = row-, CCW) snapped to a (dr, dc) step."""
    k = int(round(deg / 90.0)) % 4
    return ((0, 1), (-1, 0), (0, -1), (1, 0))[k]


def step(cell: Cell, d: Dir) -> Cell:
    return (cell[0] + d[0], cell[1] + d[1])


def came_from(trail: Sequence[Cell], cell: Cell) -> Optional[Dir]:
    """Direction the kart moved to enter `cell`, from the cell before its last
    appearance in `trail`; None when that is not a neighbour (or no trail)."""
    for k in range(len(trail) - 1, 0, -1):
        if tuple(trail[k]) == tuple(cell):
            prev = trail[k - 1]
            d = (cell[0] - prev[0], cell[1] - prev[1])
            return d if abs(d[0]) + abs(d[1]) == 1 else None
    return None


def incoming_dirs(field: Dict[Cell, Dir], kart_cell: Optional[Cell] = None,
                  kart_in: Optional[Dir] = None) -> Dict[Cell, Dir]:
    """Direction the kart arrives with, per cell of `field` (see module doc).
    Cells missing from the result draw a straight arrow."""
    preds: Dict[Cell, List[Dir]] = {}
    for cell, d in field.items():
        preds.setdefault(step(cell, d), []).append(d)
    incoming: Dict[Cell, Dir] = {}
    for cell, ds in preds.items():
        out = field.get(cell)
        if out is not None:
            incoming[cell] = out if out in ds else ds[0]

    cell, d_in, seen = kart_cell, kart_in, set()
    while cell is not None and cell in field and cell not in seen:
        seen.add(cell)
        if d_in is None:
            incoming.pop(cell, None)
        else:
            incoming[cell] = d_in
        d_in = field[cell]
        cell = step(cell, d_in)
    return incoming


def _arrow_verts(tx, ty, ux, uy, length, half_body_w, half_head_w, head_len):
    """dynamic_maze_viewer.arrow_verts: body quad p1..p4 and head (l, tip, r),
    in the vertex order raylib draws (it culls the other winding)."""
    head_len = min(head_len, length)
    body_len = length - head_len
    px, py = -uy, ux
    bex, bey = tx + ux * body_len, ty + uy * body_len
    return (
        (tx  + px * half_body_w, ty  + py * half_body_w),
        (bex + px * half_body_w, bey + py * half_body_w),
        (bex - px * half_body_w, bey - py * half_body_w),
        (tx  - px * half_body_w, ty  - py * half_body_w),
        (bex + px * half_head_w, bey + py * half_head_w),
        (bex + ux * head_len,    bey + uy * head_len),
        (bex - px * half_head_w, bey - py * half_head_w),
    )


def _body(v) -> List[Tri]:
    p1, p2, p3, p4 = v[:4]
    return [(p1, p2, p3), (p1, p3, p4)]


def arrow_shape(d_out: Dir, d_in: Optional[Dir], side: float) -> List[Tri]:
    """Triangles of the arrow of one cell, relative to its centre, for a cell
    `side` pixels wide: straight when the kart goes straight on, turns back
    (> 90 deg: only the direction changes) or the entry is unknown; an L when
    it turns 90 deg."""
    total = side * (1.0 - 2.0 * PAD_PCT)
    head_len = total * (1.0 - BODY_H_PCT)
    hbw, hhw = side * BODY_W_PCT * 0.5, side * HEAD_W_PCT * 0.5
    ux, uy = float(d_out[1]), float(d_out[0])
    turn = d_in is not None and (d_in[0] * d_out[0] + d_in[1] * d_out[1]) == 0
    if not turn:
        v = _arrow_verts(-ux * total * 0.5, -uy * total * 0.5, ux, uy, total,
                         hbw, hhw, head_len)
        return _body(v) + [v[4:]]
    half = total * 0.5
    vx, vy = float(d_in[1]), float(d_in[0])
    # Tail: from the entry side to the centre, half a body width past it so
    # the corner is square. Head: from that corner out of the exit side.
    tail = _arrow_verts(-vx * half, -vy * half, vx, vy, half + hbw, hbw, hbw, 0.0)
    head = _arrow_verts(-ux * hbw, -uy * hbw, ux, uy, half + hbw, hbw, hhw,
                        min(head_len, half))
    return _body(tail) + _body(head) + [head[4:]]

