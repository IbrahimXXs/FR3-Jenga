"""Placement guide: the wrist camera looks down at the table and the live picture shows where the tower and the tool socket go.

    python franka/24_place_guide.py --ip 172.16.0.2
    python franka/24_place_guide.py --ip 172.16.0.2 --tower 0.46 0 45 --tool 0.20 0.35   # (defaults: the 2026-11-12 optimum)

The robot moves the camera (slowly, collision-checked, the tower model ignored: it is not standing yet) to a view and holds still there.
Keys in the window:  0 checkerboard   2 tower + board   3 tool + board   1 overview   q quit (the arm stays where it is).
Everything is drawn from the checkerboard (camera calibration board, still where it was for the hand-eye calibration) when it is in the
picture; otherwise from the robot pose corrected by the last board view.
Drawn on the picture:
  tower: the 152 x 152 mm footprint on the table (green, a 5 mm band in yellow), its centre, and which way the bottom layer's blocks run;
  tool:  where the socket stands on the table (green circle) and the square the handle's top (marker 200) must fill when the tool stands in
         it; marker 200 is followed live: the offset is written in mm (robot x = away from the robot, y = to its left) and the square turns
         green within 5 mm.
"""
import argparse
import json
import math
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "camera"))
sys.path.insert(0, str(ROOT / "src"))

from board import BoardDetector  # noqa: E402
from geometry import densify, inv, project, tower_footprint_base  # noqa: E402
from hardware import D405  # noqa: E402

from fr_jenga.dual import DualArm  # noqa: E402
from fr_jenga.planner import plan_path_ompl  # noqa: E402
from fr_jenga.reconstruct_sim import flange_T_base  # noqa: E402
from fr_jenga.survey import SurveyConfig, SurveyWorld  # noqa: E402

CUBE_TOP = 0.2381  # marker plane of the standing tool above the table
GREEN, YELLOW, RED, WHITE, CYAN = (0, 220, 0), (0, 230, 255), (0, 0, 255), (255, 255, 255), (255, 220, 0)


def text(img, s, org, color=WHITE, scale=0.7, thick=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def poly(img, pts3, T_cam_base, cam, color, thick, closed=True):
    px, front = project(pts3, T_cam_base, cam.K, cam.dist)
    n = len(px) if closed else len(px) - 1
    for i in range(n):
        a, b = px[i], px[(i + 1) % len(px)]
        if front[i] and front[(i + 1) % len(px)] and np.all(np.isfinite([a, b])):
            cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), color, thick, cv2.LINE_AA)
    return px, front


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", required=True)
    ap.add_argument("--tower", nargs=3, type=float, default=None, metavar=("AHEAD", "LEFT", "YAW"),
                    help="default: the tower place in configs/survey-real.json")
    ap.add_argument("--tool", nargs=2, type=float, default=[0.20, 0.35], metavar=("X", "Y"))
    ap.add_argument("--speed", type=float, default=0.08)
    ap.add_argument("--plate", type=float, default=None, help="thickness of the plate under the tower (m); default: configs/survey-real.json scene.tower_base")
    ap.add_argument("--start-view", default="0", choices=["0", "1", "2", "3", "4"])
    ap.add_argument("--tower-standing", action="store_true", help="the tower is built: it counts as an obstacle (at its place in configs/survey-real.json)")
    ap.add_argument("--goto", choices=["0", "1", "2", "3", "4"], help="move to this view and exit (no window)")
    ap.add_argument("--live-dir", default=str(ROOT / "results" / "tool-view" / "guide_live"),
                    help="status.json and frame.jpg written here every second; a file 'view' with 0-3 in it moves to that view")
    args = ap.parse_args()
    _cfg = json.loads((ROOT / "configs" / "survey-real.json").read_text())["scene"]
    tx, ty, tyaw = args.tower if args.tower else (-_cfg["robot_base_position"][0], -_cfg["robot_base_position"][1], math.degrees(_cfg["tower_yaw"]))
    ox, oy = args.tool

    config = SurveyConfig.from_dict(json.loads((ROOT / "configs" / "survey-real.json").read_text()))
    config = replace(config, hand=replace(config.hand, tool=True, gripper_width=0.080))
    world = SurveyWorld(config, Path(tempfile.mkdtemp()))
    world.set_tower_collidable(args.tower_standing)  # before the tower is built the model's tower would only be in the way
    world.set_tool_state("standing")
    base = np.asarray(config.scene.robot_base_position)
    he = json.loads((ROOT / "camera" / "calibration" / "handeye.json").read_text())
    T_fc, T_base_board = np.array(he["T_flange_cam"]), np.array(he["T_base_board"])
    arm = DualArm(world, ip=args.ip, viewer=False, speed=args.speed)
    arm.world.set_tower_collidable(args.tower_standing)
    cam = D405()
    board = BoardDetector(cam.K, cam.dist)  # the calibration board still on the table: when it is in view it gives the camera pose directly

    # the board's centre (10 x 7 squares of 25 mm from its origin, along its x and y axes)
    bc = (T_base_board @ np.array([0.125, 0.0875, 0.0, 1.0]))[:2]

    def between(a, b, z):
        """A view centred between a and b with the picture's long side along a-b, so both are in it."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        return (tuple((a + b) / 2), z, math.atan2(b[1] - a[1], b[0] - a[0]))

    views = {"0": ("checkerboard", tuple(bc), 0.42, None), "1": ("overview", ((tx + ox) / 2, (ty + oy) / 2), 0.62, None),
             "2": ("tower + board", *between((tx, ty), bc, 0.52)), "3": ("tool + board", *between((ox, oy), bc, 0.68)),
             "4": ("above the tool", (ox, oy), CUBE_TOP + 0.20, None)}  # out of the tower's way; the pose for the tool capture

    def go(key):
        name, xy, z, wide = views[key]
        rng = np.random.default_rng(3)
        best = None
        rolls = np.radians(np.arange(0, 360, 30)) if wide is None else \
            [wide - math.pi / 2 + d for d in np.radians((0, 180, 15, -15, 195, 165, 30, -30))]  # camera x (the long side) along a-b
        for roll in rolls:
            yv = np.array([math.cos(roll), math.sin(roll), 0.0])
            R = np.column_stack([np.cross(yv, [0, 0, -1.0]), yv, [0, 0, -1.0]])
            for dz in (0.0, 0.05, -0.05, 0.10):
                q = world.solve_ik(np.array([xy[0], xy[1], z + dz]) + base, R, [arm.q, *[arm.q + rng.normal(0, 0.4, 7) for _ in range(3)]])
                if q is not None and not world.collisions(q):
                    c = float(np.max(np.abs(q - arm.q)))
                    if best is None or c < best[0]:
                        best = (c, q)
                    break
        if best is None:
            print(f"no camera pose for the {name} view", flush=True)
            return
        path = plan_path_ompl(world, arm.q, best[1], timeout=20, seed=5)
        if path is None:
            print(f"no collision-free path to the {name} view", flush=True)
            return
        print(f"moving to the {name} view (the arm moves slowly)", flush=True)
        world.set_tower_collidable(args.tower_standing)
        arm.run(path, f"{name} view", tower=args.tower_standing)
        print(f"at the {name} view", flush=True)

    plate = args.plate if args.plate is not None else float(getattr(config.scene, "tower_base", 0.0))
    tower = tower_footprint_base(tx, ty, tyaw)
    plate3 = np.hstack([densify(tower_footprint_base(tx, ty, tyaw, 0.152 + 0.020)), np.zeros((len(densify(tower)), 1))])
    band_o = tower_footprint_base(tx, ty, tyaw, 0.152 + 0.010)
    band_i = tower_footprint_base(tx, ty, tyaw, 0.152 - 0.010)
    z0 = np.full((len(densify(tower)), 1), plate)  # the tower's footprint on top of the plate
    tower3 = np.hstack([densify(tower), z0])
    band_o3 = np.hstack([densify(band_o), z0])
    band_i3 = np.hstack([densify(band_i), z0])
    c, s = math.cos(math.radians(tyaw)), math.sin(math.radians(tyaw))
    along0 = np.array([c, s])  # bottom layer (layer 0) blocks run along the tower x
    arrows = [np.array([[tx, ty, plate], [tx + 0.07 * along0[0], ty + 0.07 * along0[1], plate]]),
              np.array([[tx, ty, plate], [tx - 0.07 * along0[0], ty - 0.07 * along0[1], plate]])]
    socket_circle = np.array([[ox + 0.025 * math.cos(a), oy + 0.025 * math.sin(a), 0.0] for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)])
    sq = 0.020
    handle_sq = np.array([[ox - sq, oy - sq, CUBE_TOP], [ox + sq, oy - sq, CUBE_TOP], [ox + sq, oy + sq, CUBE_TOP], [ox - sq, oy + sq, CUBE_TOP]])
    dp = cv2.aruco.DetectorParameters()
    dp.adaptiveThreshWinSizeMin, dp.adaptiveThreshWinSizeMax, dp.adaptiveThreshWinSizeStep = 3, 53, 4  # a large marker with glare (close views)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250), dp)
    half = 0.02859 / 2
    obj = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], np.float32)
    hist = []
    corr = None  # T_true_base_cam @ inv(T_robot_base_cam) at the last board sighting
    live = Path(args.live_dir)
    live.mkdir(parents=True, exist_ok=True)
    (live / "view").unlink(missing_ok=True)
    current = [args.start_view]
    if args.goto:
        go(args.goto)
        cam.close()
        return
    go(args.start_view)
    t_live = 0.0
    tool_off = None
    try:
        while True:
            frame = cam.read_latest()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # detection on the clean picture, before anything is drawn on it
            raw = frame.copy()
            T_base_cam = flange_T_base(world, arm.q) @ T_fc
            source = "robot pose + hand-eye"
            res = board.detect(gray)
            if res is not None:
                T_board_based = inv(res[0] @ inv(T_base_board))
                diff = 1000 * np.linalg.norm(T_board_based[:3, 3] - T_base_cam[:3, 3])
                corr = T_board_based @ inv(T_base_cam)
                T_base_cam = T_board_based
                source = f"CHECKERBOARD ({res[2]} corners, {res[1]:.2f} px rms; the robot pose is {diff:.0f} mm off)"
            elif corr is not None:
                T_base_cam = corr @ T_base_cam
                source = "robot pose corrected by the last checkerboard view (board not in this picture)"
            T_cam_base = inv(T_base_cam)
            # plate (on the table) and tower (on the plate)
            if plate > 0:
                poly(frame, plate3, T_cam_base, cam, (255, 120, 255), 2)
            poly(frame, band_o3, T_cam_base, cam, YELLOW, 1)
            poly(frame, band_i3, T_cam_base, cam, YELLOW, 1)
            px, front = poly(frame, tower3, T_cam_base, cam, GREEN, 3)
            for a in arrows:
                pa, fa = project(a, T_cam_base, cam.K, cam.dist)
                if fa.all():
                    cv2.arrowedLine(frame, tuple(np.round(pa[0]).astype(int)), tuple(np.round(pa[1]).astype(int)), CYAN, 2, cv2.LINE_AA, tipLength=0.25)
            pc, fc = project(np.array([[tx, ty, 0.0]]), T_cam_base, cam.K, cam.dist)
            if fc[0]:
                p = tuple(np.round(pc[0]).astype(int))
                cv2.drawMarker(frame, p, GREEN, cv2.MARKER_CROSS, 30, 2, cv2.LINE_AA)
                text(frame, "TOWER (bottom layer along the blue arrows)", (p[0] + 14, p[1] - 14), GREEN, 0.55)
            # tool
            poly(frame, socket_circle, T_cam_base, cam, GREEN, 2)
            ps, fs = project(np.array([[ox, oy, 0.0]]), T_cam_base, cam.K, cam.dist)
            if fs[0]:
                p = tuple(np.round(ps[0]).astype(int))
                cv2.drawMarker(frame, p, GREEN, cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)
                text(frame, "SOCKET", (p[0] + 14, p[1] + 26), GREEN, 0.55)
            corners, ids, _ = det.detectMarkers(gray)
            msg, col = "tool marker 200 not in view", WHITE
            tool_off = None
            if ids is not None and 200 in ids.ravel():
                q4 = corners[list(ids.ravel()).index(200)].reshape(4, 2).astype(np.float32)
                _, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, q4, cam.K, cam.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                pts = [T_base_cam[:3, :3] @ t.ravel() + T_base_cam[:3, 3] for t in tvecs]
                p = min(pts, key=lambda v: abs(v[2] - CUBE_TOP))
                hist = (hist + [p])[-8:]
                p = np.median(hist, axis=0)
                dx, dy = 1000 * (ox - p[0]), 1000 * (oy - p[1])
                ok = math.hypot(dx, dy) <= 5.0
                col = GREEN if ok else RED
                tool_off = dict(dx_mm=round(dx, 1), dy_mm=round(dy, 1), z_mm=round(1000 * p[2], 1), in_place=bool(ok))
                msg = ("TOOL IN PLACE" if ok else "move the tool") + f": {dx:+.0f} mm away from the robot, {dy:+.0f} mm to its left (handle top at {1000 * p[2]:.0f} mm)"
                cv2.polylines(frame, [q4.astype(np.int32)], True, col, 2, cv2.LINE_AA)
            poly(frame, handle_sq, T_cam_base, cam, col if col != WHITE else GREEN, 2)
            h = frame.shape[0]
            text(frame, msg, (20, 40), col, 0.75)
            text(frame, f"tower: centre {100 * tx:.0f} cm ahead, {100 * ty:+.0f} cm left, {tyaw:.0f} deg;  socket: {100 * ox:.0f} cm ahead, {100 * oy:.0f} cm left",
                 (20, h - 50), WHITE, 0.6, 1)
            text(frame, f"camera pose from the {source}", (20, h - 80), WHITE, 0.55, 1)
            text(frame, "keys: 0 checkerboard   2 tower + board   3 tool + board   4 above the tool   1 overview   q quit (the arm stays)", (20, h - 20), WHITE, 0.6, 1)
            cv2.imshow("placement guide", frame)
            if time.time() - t_live > 1.0:
                t_live = time.time()
                cv2.imwrite(str(live / "frame.jpg"), frame)
                cv2.imwrite(str(live / "raw.png"), raw)
                (live / "status.json").write_text(json.dumps(dict(time=time.strftime("%H:%M:%S"), view=views[current[0]][0], pose_source=source,
                                                                  tool=tool_off,
                                                                  message=msg), indent=1))
            if (live / "view").exists():
                v = (live / "view").read_text().strip()
                (live / "view").unlink(missing_ok=True)
                if v in views:
                    current[0] = v
                    go(v)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if chr(k) in views:
                current[0] = chr(k)
                go(chr(k))
    finally:
        cam.close()
        cv2.destroyAllWindows()
        arm.close() if hasattr(arm, "close") else None


if __name__ == "__main__":
    main()
