"""
One CSV row per cell boundary: what each corrector measured and did, and the
camera's estimate of how far from the cell centre the kart really was.

The belief right after a leg is the goto's target, so hypot(belief - centre) is
~0 by construction and measures nothing. Two numbers here do measure:

  recenter_first_cm  the sonar's longitudinal error on ARRIVAL, before any
                     correction at this boundary
  err_*_cm           the camera's estimate of the offset LEFT AFTER the sonar
                     correctors (Recenter, closest obstacle reference / sweep)
                     -- the residual the small corrections exist for, and the
                     one the TCC plots.
"""
from __future__ import annotations

import csv
import math
import os
import time
from typing import Dict, List, Optional

FIELDS = [
    "t", "kind", "cell", "heading_deg",
    "cam_outcome", "cam_reason", "cam_views", "cam_hits", "cam_rms_px",
    "cam_long_cm", "cam_lat_cm", "cam_yaw_deg",
    "cam_std_long_cm", "cam_std_lat_cm", "cam_std_yaw_deg",
    "err_long_cm", "err_lat_cm", "err_xy_cm",
    "cam_applied_long_cm", "cam_applied_lat_cm", "cam_applied_yaw_deg",
    "cam_escalated", "moved", "move_mode", "move_blocked",
    "verify_outcome", "verify_lat_cm", "verify_yaw_deg",
    "recenter_first_cm", "recenter_last_cm", "recenter_moves",
    "big_used", "big_shift_cm",
    "side_ok", "side_used", "side_shift_cm", "side_summary",
    "cam_shift_cm", "cam_sonar_undo_pct", "cam_sonar_check",
    "lf_heading_deg", "lf_lat_cm", "lf_long_cm", "lf_summary",
    "safety_outcome", "safety_reason", "safety_fit_px", "safety_matched_pct",
    "safety_yaw_deg", "safety_long_cm", "safety_lat_cm", "safety_duration_s",
    "duration_s",
]


def _cm(v) -> str:
    return "" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v * 100:.2f}"


def _deg(v) -> str:
    return "" if v is None or (isinstance(v, float) and not math.isfinite(v)) \
        else f"{math.degrees(v):.2f}"


class ArrivalLog:
    def __init__(self, directory: str, enabled: bool = True):
        self.directory = directory
        self.enabled = enabled
        self.path: Optional[str] = None
        self.rows: List[Dict] = []

    def record(self, row: Dict) -> None:
        self.rows.append(row)
        if not self.enabled:
            return
        if self.path is None:
            os.makedirs(self.directory, exist_ok=True)
            self.path = os.path.join(self.directory,
                                     time.strftime("arrivals_%Y%m%d_%H%M%S.csv"))
            with open(self.path, "w", newline="", encoding="utf-8") as fp:
                csv.writer(fp).writerow(FIELDS)
        with open(self.path, "a", newline="", encoding="utf-8") as fp:
            csv.writer(fp).writerow([row.get(k, "") for k in FIELDS])

    def summary(self) -> str:
        errs = [float(r["err_xy_cm"]) for r in self.rows
                if r.get("err_xy_cm") not in ("", None)]
        lats = [abs(float(r["err_lat_cm"])) for r in self.rows
                if r.get("err_lat_cm") not in ("", None)]
        cam = [r for r in self.rows if r.get("cam_outcome")]
        refused = sum(1 for r in cam if r["cam_outcome"] == "recusado")
        escalated = sum(1 for r in self.rows if r.get("cam_escalated") == "1")
        big = sum(1 for r in self.rows if r.get("big_used"))
        checks = [r for r in self.rows if r.get("safety_outcome")]
        out_of_margin = sum(1 for r in checks if r["safety_outcome"] == "fora")
        if not self.rows:
            return "nenhuma chegada registrada"
        out = (f"{len(self.rows)} chegada(s), camera em {len(cam)} "
               f"({refused} recusa(s), {escalated} grande(s) demais), "
               f"correcao grande em {big}")
        if checks:
            out += f", checagem em {len(checks)} ({out_of_margin} fora da margem)"
        if errs:
            errs.sort()
            p90 = errs[min(len(errs) - 1, int(round(0.9 * (len(errs) - 1))))]
            out += (f" | erro ate o centro: media {sum(errs) / len(errs):.1f} cm, "
                    f"p90 {p90:.1f} cm, max {max(errs):.1f} cm")
        if lats:
            out += f", |lateral| max {max(lats):.1f} cm"
        if self.path:
            out += f" ({self.path})"
        return out
