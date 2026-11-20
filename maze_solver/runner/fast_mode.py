"""
FAST_MODE on/off at run time (see FAST_MODE in constants.py).

Like the verbose log: the constant is the default, `--fast` on the command
line or `fast on|off` at the prompt changes it while the runner runs, so the
modules ask `is_fast()` instead of importing the constant.
"""
from __future__ import annotations

from runner.constants import FAST_MODE

_state = {"on": bool(FAST_MODE)}


def set_fast(on: bool) -> None:
    _state["on"] = bool(on)


def is_fast() -> bool:
    return _state["on"]
