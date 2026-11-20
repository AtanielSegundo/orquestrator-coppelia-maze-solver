"""
Has the move just commanded actually started on the kart?

Every session polls `drive.goal_active` and treats "False after it was True"
as "the move finished". Right after a command, False is ambiguous: the move
may not have been picked up yet. The server's path is long -- WS -> control
queue -> control tick (25 Hz) -> telemetry queue drained at ~15 Hz ->
broadcast at ~15 Hz, the control snapshot lagging the broadcast by up to
~150 ms -- so the True edge can take more than the short real-time grace the
sessions used (0.25 s in Leg, 0.4 s elsewhere). When it did, a leg was judged
"blocked" with the whole distance left while the kart went on and drove it
(2026-11-12, home_test_2: (1,0)->(0,0) "faltou 0.33 m", (2,1)->(2,3)
"faltou 0.55 m", the reverse (4,0)->(5,0) "faltou 0.28 m" -- the belief was
then replanned from the wrong cell), and a sonar turn was sampled half way.

The fix: past the grace, a False with no True ever seen only counts once the
telemetry's `drive.control_ts` (the Pi's clock for the control snapshot) is
MOVE_START_CONTROL_ADVANCE_S newer than the one current when the command was
sent -- by then the control loop has certainly processed the command, so a
False is a real "not moving". MOVE_START_MAX_EXTRA_S caps the wait (a frozen
telemetry). Without `control_ts` (older server, test fakes) the old
grace-only rule stands.
"""
from __future__ import annotations

from typing import Optional

from runner.constants import MOVE_START_CONTROL_ADVANCE_S, MOVE_START_MAX_EXTRA_S


def issue_stamp(link) -> Optional[float]:
    """`control_ts` of the latest telemetry, taken when a command is sent."""
    try:
        cts = link.drive_telemetry().get("control_ts")
        return float(cts) if cts is not None else None
    except Exception:                                   # noqa: BLE001
        return None


def still_starting(drive_tel: dict, now: float, active_by: Optional[float],
                   start_cts: Optional[float]) -> bool:
    """True while a False `goal_active` (no True seen yet) may still be the
    move not having started. `active_by` is the end of the real-time grace."""
    if active_by is None:
        return False
    if now < active_by:
        return True
    try:
        cts = drive_tel.get("control_ts")
        cts = float(cts) if cts is not None else None
    except (TypeError, ValueError):
        cts = None
    if start_cts is None or cts is None:
        return False
    return (cts - start_cts < MOVE_START_CONTROL_ADVANCE_S
            and now < active_by + MOVE_START_MAX_EXTRA_S)
