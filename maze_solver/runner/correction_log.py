#!/usr/bin/python3
"""
One CSV row per belief correction (logs/corrections_*.csv), for
tools/replay_errors.py: what the module saw (its rows), what it would have
applied by itself (legacy), what the estimator made of it (innovation, gate,
fused delta), which one was applied, and the uncertainty before and after.
"""
from __future__ import annotations

import csv
import math
import os
import time
from typing import Optional

FIELDS = [
    "t", "source", "cell", "heading_deg", "mode", "note",
    "rows",                                  # axis:z(cm|deg):sigma:nis:ok;...
    "legacy_dx_cm", "legacy_dy_cm", "legacy_dth_deg",
    "fused_dx_cm", "fused_dy_cm", "fused_dth_deg",
    "applied_dx_cm", "applied_dy_cm", "applied_dth_deg",
    "sig_xy_before_cm", "sig_th_before_deg", "sig_xy_after_cm", "sig_th_after_deg",
    "travel_m", "turned_deg",
]


def _sig(P, i_xy=True) -> str:
    if P is None:
        return ""
    if i_xy:
        import numpy as np
        return f"{math.sqrt(max(float(np.linalg.eigvalsh(P[:2, :2]).max()), 0.0)) * 100:.2f}"
    return f"{math.degrees(math.sqrt(max(float(P[2, 2]), 0.0))):.3f}"


def _rows(update) -> str:
    out = []
    for r in update.rows:
        k = math.degrees(1.0) if r.row.axis == "th" else 100.0
        ok = "F" if r.forced else ("1" if r.accepted else ("H" if r.held else "0"))
        out.append(f"{r.row.axis}:{r.row.z * k:+.2f}:{r.row.sigma * k:.2f}:{r.nis:.2f}:{ok}")
    return ";".join(out)


class CorrectionLog:
    def __init__(self, directory: str, enabled: bool = True):
        self.directory = directory
        self.enabled = enabled
        self.path: Optional[str] = None
        self.count = 0

    def record(self, *, source, cell, heading, mode, note, update, legacy, applied,
               travel_m, turned_rad) -> None:
        self.count += 1
        if not self.enabled:
            return
        row = {
            "t": time.strftime("%H:%M:%S"), "source": source,
            "cell": "" if cell is None else f"{cell[0]}_{cell[1]}",
            "heading_deg": f"{math.degrees(heading):.1f}", "mode": mode, "note": note,
            "rows": "" if update is None else _rows(update),
            "legacy_dx_cm": f"{legacy[0] * 100:.2f}", "legacy_dy_cm": f"{legacy[1] * 100:.2f}",
            "legacy_dth_deg": f"{math.degrees(legacy[2]):.3f}",
            "applied_dx_cm": f"{applied[0] * 100:.2f}", "applied_dy_cm": f"{applied[1] * 100:.2f}",
            "applied_dth_deg": f"{math.degrees(applied[2]):.3f}",
            "travel_m": f"{travel_m:.3f}", "turned_deg": f"{math.degrees(turned_rad):.1f}",
        }
        if update is not None:
            fx, fy, fth = update.delta
            row.update({
                "fused_dx_cm": f"{fx * 100:.2f}", "fused_dy_cm": f"{fy * 100:.2f}",
                "fused_dth_deg": f"{math.degrees(fth):.3f}",
                "sig_xy_before_cm": _sig(update.p_before), "sig_th_before_deg": _sig(update.p_before, False),
                "sig_xy_after_cm": _sig(update.p_after), "sig_th_after_deg": _sig(update.p_after, False),
            })
        if self.path is None:
            os.makedirs(self.directory, exist_ok=True)
            self.path = os.path.join(self.directory,
                                     time.strftime("corrections_%Y%m%d_%H%M%S.csv"))
            with open(self.path, "w", newline="", encoding="utf-8") as fp:
                csv.writer(fp).writerow(FIELDS)
        with open(self.path, "a", newline="", encoding="utf-8") as fp:
            csv.writer(fp).writerow([row.get(k, "") for k in FIELDS])
