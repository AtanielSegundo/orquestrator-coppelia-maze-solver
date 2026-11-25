"""
Background sonar sampling for FAST_MODE.

Why a service
-------------
Telemetry comes at 15 Hz and each frame carries about one fresh ping per
sonar (they ping every 60 ms). A session that starts sampling only once it
gets its turn -- after the leg's arrival is judged, after the previous session
finished, after its own fixed settle -- waits for frames the kart was already
sending while it sat still. This thread records EVERY frame as it arrives,
tagged with whether the kart was moving, so when a session asks, the still
frames are usually already there.

Frames
------
One `Frame` per new telemetry `ts`: the local arrival time, the odometry pose,
the sonar values (healthy, real readings only; the front falls back to the
guard's `front_distance_cm`), and `moving` -- a move active (`goal_active`) or
the pose changed by more than FAST_STILL_POS_M / FAST_STILL_ROT_DEG since the
previous frame. `still_since` is the arrival time of the first still frame
after the last moving one (None while moving).

A measurement takes the frames that arrived at least FAST_SETTLE_S after
`still_since` (the chassis stops rocking, and a ping in flight when the kart
stopped is out of the way) -- the latest FAST_SAMPLES of them.

Thread safety: `ingest` runs on the service thread (or the caller's, in
tests); readers take the same lock. Frames from a dead sensors process
(`fresh` False) are recorded with no values.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from statistics import median
from typing import Deque, Dict, List, Optional, Tuple

from runner.constants import FAST_STILL_POS_M, FAST_STILL_ROT_DEG, SONAR_SERVICE_MAX_FRAMES

TAGS = ("left", "right", "front")


@dataclass
class Frame:
    t: float                                   # local arrival time (clock)
    ts: object                                 # telemetry ts
    pose: Optional[Tuple[float, float, float]]
    moving: bool
    values: Dict[str, float] = field(default_factory=dict)   # tag -> raw cm


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class SonarService:
    def __init__(self, link, clock=time.monotonic, period_s: float = 0.01,
                 maxlen: int = SONAR_SERVICE_MAX_FRAMES):
        self.link = link
        self._clock = clock
        self.period_s = period_s
        self._lock = threading.Lock()
        self._frames: Deque[Frame] = deque(maxlen=maxlen)
        self._last_ts = None
        self._last_pose = None
        self._still_since: Optional[float] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self.errors = 0

    # -- thread ------------------------------------------------------------------
    def start(self) -> "SonarService":
        if self._thread is None:
            self._running = True
            self._thread = threading.Thread(target=self._run, name="sonar-service",
                                            daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None

    def _run(self) -> None:
        while self._running:
            try:
                self.ingest()
            except Exception:                  # noqa: BLE001 -- never kill the thread
                self.errors += 1
            time.sleep(self.period_s)

    # -- one snapshot of the link -------------------------------------------------
    def ingest(self) -> bool:
        """Record the link's latest telemetry if it is a new frame. True when
        one was recorded."""
        ts, sonar, fresh = self.link.sonar_telemetry()
        if ts is None or ts == self._last_ts:
            return False
        drive = self.link.drive_telemetry() or {}
        pose, _wheel = self.link.latest()
        now = self._clock()
        moving = bool(drive.get("goal_active"))
        if pose is not None and self._last_pose is not None:
            dxy = math.hypot(pose[0] - self._last_pose[0], pose[1] - self._last_pose[1])
            dth = abs(math.degrees(_wrap(pose[2] - self._last_pose[2])))
            if dxy > FAST_STILL_POS_M or dth > FAST_STILL_ROT_DEG:
                moving = True
        elif pose is None:
            moving = True
        values: Dict[str, float] = {}
        if fresh is not False:
            for tag in TAGS:
                s = sonar.get(tag)
                if s is None and tag == "front":
                    s = {"cm": drive.get("front_distance_cm"), "healthy": True}
                s = s or {}
                cm = s.get("cm")
                if s.get("healthy") and cm is not None:
                    try:
                        values[tag] = float(cm)
                    except (TypeError, ValueError):
                        pass
        frame = Frame(now, ts, tuple(pose) if pose is not None else None, moving, values)
        with self._lock:
            self._last_ts = ts
            self._last_pose = frame.pose
            if moving:
                self._still_since = None
            elif self._still_since is None:
                self._still_since = now
            self._frames.append(frame)
        return True

    # -- readers -------------------------------------------------------------------
    @property
    def still_since(self) -> Optional[float]:
        with self._lock:
            return self._still_since

    def still_for(self) -> Optional[float]:
        """Seconds the kart has been still, None while it moves."""
        since = self.still_since
        return None if since is None else self._clock() - since

    def frames_since(self, t0: float) -> List[Frame]:
        """Every frame (moving or still) that arrived at or after `t0`,
        oldest first -- a leg's worth, for runner/motion_fit.py."""
        with self._lock:
            return [f for f in self._frames if f.t >= t0]

    def frames_after(self, t0: float) -> List[Frame]:
        """Still frames that arrived at or after `t0`, oldest first -- and only
        from the current still window (a later move ends it)."""
        with self._lock:
            since = self._still_since
            if since is None:
                return []
            return [f for f in self._frames if f.t >= max(t0, since) and not f.moving]

    def values_after(self, t0: float, n: int) -> Tuple[Dict[str, List[float]], int]:
        """({tag: raw cm list}, frames used) from the latest `n` still frames
        that arrived at or after `t0`."""
        frames = self.frames_after(t0)[-n:] if n > 0 else []
        out: Dict[str, List[float]] = {tag: [] for tag in TAGS}
        for f in frames:
            for tag, cm in f.values.items():
                out[tag].append(cm)
        return out, len(frames)

    def medians_after(self, t0: float, n: int) -> Optional[Dict[str, Optional[float]]]:
        """{tag: median cm or None} of the latest `n` still frames after `t0`,
        or None while there are fewer than `n` of them."""
        vals, count = self.values_after(t0, n)
        if count < n:
            return None
        return {tag: (float(median(v)) if v else None) for tag, v in vals.items()}
