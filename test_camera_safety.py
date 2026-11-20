"""
Bench test of the camera safety check (maze_solver/runner/camera_safety.py) on
the REAL kart -- no CoppeliaSim, no runner.

    python test_camera_safety.py tcc.maze --cell 3 6 --heading 180 [-i HOST]
                                 [--forcar] [--out test_camera_safety]

Place the kart by hand on the centre of the cell, facing the grid heading (0
right/east, 90 up/north, 180 left/west, 270 down/south), as for 'ok' in the
runner. Then:

  1. safety check: one look forward and down ("frente_baixo",
     CAMERA_SAFETY_TILT), the simulation at the placed pose against the frame;
  2. if it is out of the safety margin, or inconclusive (no camera correction
     yet on the bench -- CAMERA_SAFETY_FORCE_AFTER_CELLS), or with --forcar,
     the camera pose fix
     v2 -- seven views (frente_reto first), the kart TURNS to remove the yaw it measures, the
     longitudinal goes into the belief;
  3. waits for 'ok' on the terminal, then drives ONE cell forward (an absolute
     goto, aimed with the belief as the fix left it);
  4. a last safety check at the new cell, to see where the kart arrived.

Every image goes to the output folder (test_camera_safety/ by default):
  <stamp>_<tag>_checagem.png   real frame | simulated (believed pose) | real
                               with the box boundary seen (green) and the
                               simulated edges at the believed pose (red) and
                               at the estimate (cyan)
  <stamp>_teste_seguranca_v2_<view>_itN.png   the pose fix's own images
plus log.txt with every result.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_MAZE_SOLVER = os.path.join(_HERE, "maze_solver")
for p in (_HERE, _MAZE_SOLVER):
    if p not in sys.path:
        sys.path.insert(0, p)

import Coppelia.helpers as cop                                   # noqa: E402
from camera_link.pinhole_view import PinholeView                 # noqa: E402
from camera_link.servo_head import ServoHead                     # noqa: E402
from shadow import KartLink, SimMirror                           # noqa: E402

from camera_calibrate import (CELL, ORIGIN, _SIM_COLORS, _cell_of,  # noqa: E402
                              _open_stream, _placement, _urls)
from runner.camera_cells import camera_cell, heading_deg         # noqa: E402
from runner.camera_fix_v2 import CameraFixV2                     # noqa: E402
from runner.camera_safety import INCONCLUSIVE, CameraSafetyCheck  # noqa: E402
from runner.camera_fix_constants import CAMERA_SAFETY_FORCE_AFTER_CELLS  # noqa: E402
from runner.camera_setup import load_camera_calibration          # noqa: E402
from runner.closest_obstacle import snap_to_axis                 # noqa: E402
from runner.constants import KART_HOST, KART_PORT, SWEEP_START_GRACE_S  # noqa: E402
from runner.edge_match import sim_edges                          # noqa: E402
from runner.reference_renderer import render_labels              # noqa: E402
from runner.wall_world import build_wall_world                   # noqa: E402

PURPOSE = "teste_seguranca"


class Bench:
    """The kart's link, belief and camera, polled like the runner does."""

    def __init__(self, args, calib, view, pose):
        self.args = args
        self.calib = calib
        self.view = view
        self.out = os.path.abspath(args.out)
        os.makedirs(self.out, exist_ok=True)
        self.stream = _open_stream(args)                 # also resolves args.ip
        video_url, command_url = _urls(args)
        self.head = ServoHead(command_url)
        ws_url = f"ws://{args.ip}:{args.port}/ws"
        print(f"[INFO] conectando no kart ({ws_url}) ...")
        self.link = KartLink(ws_url, teleop=False)
        self.world = build_wall_world(view, ORIGIN, CELL, inset=calib.wall_inset_m,
                                      box_height=calib.box_height_m)
        # The belief, as the runner keeps it: the world pose of the first
        # odometry sample (the placement), plus the motion since.
        self.mirror = SimMirror.__new__(SimMirror)
        self.mirror.initial = tuple(pose)
        self.odom_ref = self._wait_odometry()

    def _wait_odometry(self, timeout_s: float = 10.0):
        t_end = time.monotonic() + timeout_s
        while time.monotonic() < t_end:
            pose, _wheel = self.link.latest()
            if pose is not None:
                return tuple(pose)
            time.sleep(0.05)
        raise SystemExit("[ERROR] sem telemetria do kart (WebSocket) em "
                         f"{timeout_s:.0f} s")

    def belief(self):
        odom, _w = self.link.latest()
        return odom, self.mirror.world_pose(odom, self.odom_ref)

    def log(self, text: str) -> None:
        print(text)
        with open(os.path.join(self.out, "log.txt"), "a", encoding="utf-8") as fp:
            fp.write(f"{time.strftime('%H:%M:%S')} {text}\n")

    def poll(self, session, label: str, timeout_s: float) -> None:
        """Drive a session (safety check, pose fix) to the end."""
        t_end = time.monotonic() + timeout_s
        last = ""
        while True:
            odom, pose = self.belief()
            outcome = session.poll(self.link.drive_telemetry(), odom, *pose)
            if session.status != last:
                last = session.status
                print(f"  [{label}] {last}")
            if outcome != "pending":
                return
            if time.monotonic() > t_end:
                self.link.halt()
                raise SystemExit(f"[ERROR] {label}: passou de {timeout_s:.0f} s")
            time.sleep(1 / 60)

    # -- the steps -------------------------------------------------------------
    def safety(self, tag: str):
        chk = CameraSafetyCheck(self.calib, self.head, self.stream, self.link,
                                self.world, self.odom_ref)
        self.poll(chk, "checagem", 30.0)
        res = chk.result
        cell = _cell_of(chk.capture_pose) if chk.capture_pose else "?"
        self.log(f"[CHECAGEM {tag}] em {cell}: {res.summary()} ({res.duration_s:.1f} s)")
        path = self._save_check(chk, tag)
        if path:
            self.log(f"           imagem: {path}")
        return res

    def fix(self):
        def on_step(rel, capture_pose, a, psi, b=0.0):
            x0, y0, th0 = self.mirror.world_pose_of(rel)
            c, s = math.cos(capture_pose[2]), math.sin(capture_pose[2])
            self.mirror.reanchor(rel, (x0 + c * a - s * b, y0 + s * a + c * b, th0 + psi))

        fix = CameraFixV2(self.calib, self.head, self.stream, self.link, self.world,
                          self.odom_ref, purpose=PURPOSE, act=True, on_step=on_step,
                          turn_speed=self.args.turn_speed, dump_dir=self.out)
        self.poll(fix, "correcao", 180.0)
        res = fix.result
        self.log(f"[CORRECAO] {res.summary()} ({res.duration_s:.1f} s)")
        for name, why in fix.dropped.items():
            self.log(f"           {name}: descartada ({why})")
        for line in fix.group_lines():
            self.log(f"           {line}")
        for p in res.debug_paths:
            self.log(f"           imagem: {p}")
        return res

    def forward(self) -> bool:
        """One cell forward along the grid axis the kart faces (by belief)."""
        _odom, (wx, wy, wth) = self.belief()
        axis = snap_to_axis(wth)
        here = _cell_of((wx, wy, wth))
        c, s = int(round(math.cos(axis))), int(round(math.sin(axis)))
        target = (here[0] - s, here[1] + c)
        if not self.view.in_bounds(target) or self.view.is_wall(target):
            self.log(f"[ERRO] {target}, a frente de {here} (virado para "
                     f"{heading_deg(axis)} deg), e parede ou fora do labirinto -- nao ando")
            return False
        tx, ty, _ = cop.cell_to_world(ORIGIN, CELL, target)
        ox, oy, oth = self.mirror.odom_target(self.odom_ref, tx, ty, axis)
        self.log(f"[ANDANDO] {here} -> {target} (crenca antes: x {wx:+.3f} y {wy:+.3f} "
                 f"yaw {math.degrees(wth):+.1f} deg)")
        self.link.goto(ox, oy, oth)
        grace = time.monotonic() + SWEEP_START_GRACE_S
        t_end = time.monotonic() + 30.0
        seen = False
        while time.monotonic() < t_end:
            active = bool(self.link.drive_telemetry().get("goal_active"))
            seen = seen or active
            if (seen or time.monotonic() > grace) and not active:
                break
            time.sleep(1 / 60)
        else:
            self.link.halt()
            self.log("[ERRO] o goto passou de 30 s -- parei o kart")
            return False
        time.sleep(0.3)
        _odom, (wx, wy, wth) = self.belief()
        self.log(f"[CHEGOU] crenca: x {wx:+.3f} y {wy:+.3f} yaw {math.degrees(wth):+.1f} deg "
                 f"(centro de {target}: x {tx:+.3f} y {ty:+.3f})")
        return True

    # -- images ----------------------------------------------------------------
    def _save_check(self, chk, tag: str):
        if chk.frame is None or chk.capture_pose is None:
            return None
        frame = chk.frame
        pin = PinholeView.from_calibration(self.calib, chk.view)
        labels = render_labels(pin, chk.capture_pose, self.world)
        sim = np.full(labels.shape + (3,), 40, np.uint8)
        for k, col in _SIM_COLORS.items():
            sim[labels == k] = col
        over = frame.copy()
        real = chk.real
        if real is not None:
            edge = (real.field > 0).astype(np.uint8)
            edge = cv2.morphologyEx(edge, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            over[edge & real.valid] = (0, 200, 0)
            if chk.params is not None:
                pin0, pose0 = chk.params.build(chk.params.x0)[chk.view.name]
                pts = [(sim_edges(real.spec, pin0, pose0, self.world, valid=real.valid,
                                  obstacles=self.world.obstacles), (0, 0, 255))]
                if chk.fit is not None and chk.fit.ok:
                    pts.append((chk.fit.edges.get(chk.view.name), (255, 255, 0)))
                for e, color in pts:
                    if e is None:
                        continue
                    for u, v in zip(e.u, e.v):
                        cv2.circle(over, (int(round(u)), int(round(v))), 1, color, -1)
        res = chk.result
        line1 = f"{tag}: {res.outcome}"
        if math.isfinite(res.yaw):
            line1 += (f"  yaw {math.degrees(res.yaw):+.1f}  long {res.long * 100:+.1f} cm"
                      f"  lat {res.lat * 100:+.1f} cm")
        line2 = (f"encaixe {res.fit_px:.1f} px, {res.matched * 100:.0f}% casadas"
                 if math.isfinite(res.fit_px) else res.reason[:60])
        panels = []
        for img, text in ((frame.copy(), "real"), (sim, "simulado (pose acreditada)"),
                          (over, "verde real / verm. acreditada / ciano estimada")):
            cv2.putText(img, text, (6, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (255, 255, 255), 1)
            panels.append(img)
        for i, text in enumerate((line1, line2)):
            cv2.putText(panels[2], text, (6, 16 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1)
        path = os.path.join(self.out, f"{time.strftime('%Y%m%d_%H%M%S')}_{tag}_checagem.png")
        return path if cv2.imwrite(path, np.hstack(panels)) else None

    def close(self):
        self.stream.stop()
        self.link.stop()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("maze", help="labirinto alvo (ex.: tcc.maze)")
    p.add_argument("--cell", nargs=2, type=int, required=True, metavar=("LIN", "COL"),
                   help="celula onde o kart esta")
    p.add_argument("--heading", type=float, required=True,
                   help="rumo do kart: 0 direita, 90 cima, 180 esquerda, 270 baixo")
    p.add_argument("-i", "--ip", default=KART_HOST)
    p.add_argument("-p", "--port", type=int, default=KART_PORT)
    p.add_argument("--calib", default=None, help="arquivo de calibracao")
    p.add_argument("--out", default=os.path.join(_HERE, "test_camera_safety"),
                   help="pasta das imagens (default: %(default)s)")
    p.add_argument("--turn-speed", type=float, default=0.2,
                   help="velocidade dos giros da correcao (default: %(default)s)")
    p.add_argument("--forcar", action="store_true",
                   help="roda a correcao mesmo se a checagem passar")
    args = p.parse_args()

    calib, source = load_camera_calibration(args.calib)
    print(f"[INFO] calibracao: {source}")
    view, pose = _placement(args)
    quality = camera_cell(view, _cell_of(pose), pose[2])
    if not quality.ok:
        print(f"[WARN] celula ruim para a correcao v2: {quality.reason}")

    bench = Bench(args, calib, view, pose)
    try:
        bench.log(f"[INICIO] {args.maze} celula {tuple(args.cell)} rumo {args.heading:.0f}")
        res = bench.safety("antes")
        # Same rule as the runner: an inconclusive check with no correction
        # in the last CAMERA_SAFETY_FORCE_AFTER_CELLS cells forces the fix --
        # and on the bench there has been none.
        forced = (res.outcome == INCONCLUSIVE and CAMERA_SAFETY_FORCE_AFTER_CELLS > 0)
        if res.triggers or forced or args.forcar:
            why = ("fora da margem" if res.triggers else
                   "inconclusiva e nenhuma correcao feita ainda" if forced else "--forcar")
            bench.log(f"[INFO] {why}: rodando a correcao da pose com a camera")
            bench.fix()
        else:
            bench.log(f"[INFO] checagem {res.outcome}: correcao nao necessaria")
        while True:
            ans = input("Digite 'ok' para andar uma celula para frente (q para sair): ")
            ans = ans.strip().lower()
            if ans in ("q", "sair"):
                return
            if ans == "ok":
                break
        if bench.forward():
            bench.safety("depois")
        bench.log(f"[FIM] imagens em {bench.out}")
    finally:
        bench.close()


if __name__ == "__main__":
    main()
