"""
Verbose decision log: every choice the runner makes, one line each.

Off by default (VERBOSE in constants.py); `-v/--verbose` on the command line
or `verbose on|off` at the prompt toggles it at run time. Lines look like

    [DEC 20:31:07.412] [perna] (4, 0) -> (5, 0): de re -- ...

so a run can be read back as the sequence of decisions that produced it.
"""
from __future__ import annotations

import math
import time

from runner.constants import VERBOSE

_state = {"on": bool(VERBOSE)}


def set_verbose(on: bool) -> None:
    _state["on"] = bool(on)


def is_verbose() -> bool:
    return _state["on"]


def vlog(area: str, msg: str) -> None:
    if not _state["on"]:
        return
    t = time.time()
    stamp = time.strftime("%H:%M:%S", time.localtime(t)) + f".{int(t * 1000) % 1000:03d}"
    print(f"[DEC {stamp}] [{area}] {msg}", flush=True)


def pose(wx: float, wy: float, wth: float) -> str:
    """A believed pose, for log lines."""
    return f"({wx:+.3f}, {wy:+.3f}) m, {math.degrees(wth):+.1f} deg"
