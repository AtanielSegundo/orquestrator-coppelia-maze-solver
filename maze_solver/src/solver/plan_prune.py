"""PLAN_WHOLE_PATH_ESCAPED: the RL route planned with escapes and restarts
wanders (dead ends walked into and back out of, loops). Fine in simulation,
wasted moves on the real kart. This turns that route into an array of steps
and turns, prunes it on the REVERSED list, and checks nothing unnecessary is
left before it goes to the kart.

    (0,1) (0,2) (1,2) (0,2) (0,3) (0,4) (1,4) (2,4) (3,4) (3,5) (3,6) (3,5)
    (3,4) (4,4) (4,5)
 -> (0,1) (0,2) (0,3) (0,4) (1,4) (2,4) (3,4) (4,4) (4,5)

Pruning, walking the list from the goal back to the start:
  - a cell already on the kept list closes a loop: everything after its
    first appearance is dropped (a dead end and the way back out of it);
  - with `shortcuts`, a kept cell next to an EARLIER cell of the route (not the
    one before it) means the cells in between are a detour: it goes straight
    there. Both cells are on the route, so both are known open, and two open
    neighbouring cells are always connected in this grid.
Repeated until nothing changes; `unnecessary()` is the check that gates the
submission.
"""
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

Cell = Tuple[int, int]

# (dr, dc) -> grid heading (0 = col+, 90 = row-, CCW), as src.solver DIRECTIONS
_HEADING = {(0, 1): 0.0, (-1, 0): 90.0, (0, -1): 180.0, (1, 0): 270.0}
_LETTER = {0.0: "E", 90.0: "N", 180.0: "O", 270.0: "S"}


@dataclass(frozen=True)
class Move:
    """One cell of travel: the turn made before it (degrees, + = ccw, 0 for
    the first step) and the step itself."""
    frm: Cell
    to: Cell
    heading: float
    turn: float


def _adjacent(a: Cell, b: Cell) -> bool:
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1


def to_moves(path: Sequence[Cell]) -> List[Move]:
    """Cells -> steps and turns. Raises ValueError on a jump (not neighbours)."""
    moves: List[Move] = []
    prev_h: Optional[float] = None
    for a, b in zip(path, path[1:]):
        d = (b[0] - a[0], b[1] - a[1])
        if d not in _HEADING:
            raise ValueError(f"{tuple(a)} -> {tuple(b)} nao sao vizinhas")
        h = _HEADING[d]
        turn = 0.0 if prev_h is None else (h - prev_h + 180.0) % 360.0 - 180.0
        moves.append(Move(tuple(a), tuple(b), h, turn))
        prev_h = h
    return moves


def to_path(moves: Sequence[Move], start: Cell) -> List[Cell]:
    return [tuple(start)] + [m.to for m in moves]


def _erase_loops_reversed(path: Sequence[Cell]) -> List[Cell]:
    rev = [tuple(c) for c in reversed(path)]
    out: List[Cell] = []
    at = {}
    for cell in rev:
        k = at.get(cell)
        if k is not None:                        # back to a kept cell: loop
            for c in out[k + 1:]:
                del at[c]
            del out[k + 1:]
            continue
        at[cell] = len(out)
        out.append(cell)
    return out[::-1]


def _shortcut_reversed(path: Sequence[Cell]) -> List[Cell]:
    rev = [tuple(c) for c in reversed(path)]
    out: List[Cell] = []
    i = 0
    while i < len(rev):
        out.append(rev[i])
        # The furthest cell along (towards the start) next to this one.
        j = next((j for j in range(len(rev) - 1, i + 1, -1)
                  if _adjacent(rev[i], rev[j])), None)
        i = j if j is not None else i + 1
    return out[::-1]


def prune(path: Sequence[Cell], shortcuts: bool = True) -> List[Cell]:
    """The route without loops (and detours, with `shortcuts`), same start
    and goal. Repeated until it stops changing."""
    cur = [tuple(c) for c in path]
    while True:
        nxt = _erase_loops_reversed(cur)
        if shortcuts:
            nxt = _shortcut_reversed(nxt)
        if nxt == cur:
            return cur
        cur = nxt


def unnecessary(path: Sequence[Cell], shortcuts: bool = True) -> List[str]:
    """What is still wasted in `path` (empty = submit it): a cell visited
    twice (a loop or a back-and-forth), a step back (180 deg turn) and, with
    `shortcuts`, two cells of the route that are neighbours but not
    consecutive."""
    cells = [tuple(c) for c in path]
    why: List[str] = []
    seen = {}
    for k, c in enumerate(cells):
        if c in seen:
            why.append(f"{c} visitada 2x (passos {seen[c]} e {k})")
        seen.setdefault(c, k)
    for m in to_moves(cells):
        if abs(m.turn) > 90.0:
            why.append(f"volta para tras em {m.frm}")
    if shortcuts:
        for i in range(len(cells)):
            for j in range(i + 2, len(cells)):
                if _adjacent(cells[i], cells[j]):
                    why.append(f"{cells[i]} e {cells[j]} sao vizinhas (desvio)")
    return why


def describe(moves: Sequence[Move]) -> str:
    """Compact steps and turns: runs of the same heading, e.g. 'E2 S3 E1',
    plus the number of turns and of 180s."""
    if not moves:
        return "parado"
    runs: List[List] = []
    for m in moves:
        if runs and runs[-1][0] == m.heading:
            runs[-1][1] += 1
        else:
            runs.append([m.heading, 1])
    turns = sum(1 for m in moves if m.turn != 0.0)
    backs = sum(1 for m in moves if abs(m.turn) > 90.0)
    txt = " ".join(f"{_LETTER[h]}{n}" for h, n in runs)
    return (f"{txt} ({len(moves)} passos, {turns} giros"
            f"{f', {backs} de 180' if backs else ''})")
