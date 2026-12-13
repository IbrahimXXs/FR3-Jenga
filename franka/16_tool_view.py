"""Free-drive the arm while watching the tool marker live; saves the marker pose for the grasp planner.

    python franka/16_tool_view.py --ip 172.16.0.2                  # free-drive + live view of marker ID 200
    python franka/16_tool_view.py --ip 172.16.0.2 --no-freedrive   # read-only robot state

Hold the enabling device and guide the arm so the tool's marker is in view and fairly square to the camera (30-40 cm
away works well). The window shows the marker's pose in the robot base frame, how close the arm is to the tower (red
banner under 40 mm; the model includes hand, camera and the tower as reconstructed), and the marker's height computed
with the raw hand-eye and with the tower-derived correction (a tool lying on the table should read the cube height,
about 40 mm). Keys: s = save a snapshot, q = quit and save the averaged marker pose to results/tool-view/last_view.json.
"""

import argparse
import json
import math
import sys
import tempfile
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "camera"))

from fr_jenga.reconstruct import inv_T, make_T
from fr_jenga.survey import SurveyConfig, SurveyWorld
from hardware import D405, RobotState


def marker_pose(corners, K, dist, size):
    h = size / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, corners.reshape(4, 2).astype(np.float32), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return [(make_T(cv2.Rodrigues(r)[0], t.ravel()), float(np.ravel(e)[0])) for r, t, e in zip(rvecs, tvecs, errs)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", required=True)
    parser.add_argument("--id", type=int, default=200)
    parser.add_argument("--marker-mm", type=float, default=28.59, help="black square of the printed marker, measured from stereo depth (the 30 mm design printed at about 95 %)")
    parser.add_argument("--no-freedrive", action="store_true")
    parser.add_argument("--clearance-mm", type=float, default=40.0)
    parser.add_argument("--tower-state", default=str(ROOT / "results" / "scan-data-2" / "reconstruction" / "tower_state.json"))
    parser.add_argument("--config", default=str(ROOT / "configs" / "survey-real.json"))
    args = parser.parse_args()

    config = SurveyConfig.from_dict(json.loads(Path(args.config).read_text()))
    state = json.loads(Path(args.tower_state).read_text())
    cx, cy = state["tower"]["center_base_xy_m"]
    base = config.scene.robot_base_position
    scene = replace(config.scene, robot_base_position=(-cx, -cy, base[2]), tower_xy=(0.0, 0.0), tower_yaw=math.radians(state["tower"]["yaw_deg"]),
                    block_dimensions=(config.scene.block_dimensions[0], config.scene.block_dimensions[1], state["tower"]["layer_height_m"]))
    config = replace(config, scene=scene, planning=replace(config.planning, clearance=args.clearance_mm / 1000))
    world = SurveyWorld(config, Path(tempfile.mkdtemp()))
    # the camera mount of the model equals the hand-eye result; the correction found by the tower scans is applied on top
    he = json.loads((ROOT / "camera" / "calibration" / "handeye.json").read_text())
    T_fc = np.array(he["T_flange_cam"])
    D = np.array(json.loads((ROOT / "camera" / "calibration" / "reconstruction_globals.json").read_text())["globals"]["hand_eye_matrix"])
    size = args.marker_mm / 1000

    if not args.no_freedrive:
        input("FREE-DRIVE: the arm will go light and follow your hand. Hold the enabling device / keep the user stop in reach. Press Enter. ")
    cam = D405()
    robot = RobotState(args.ip, freedrive=not args.no_freedrive)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250), params)
    out = ROOT / "results" / "tool-view"
    out.mkdir(parents=True, exist_ok=True)
    history = deque(maxlen=30)  # (q, T_base_marker raw, corrected) while the marker is seen
    last_save = None
    print("live view open: guide the arm until the marker is seen; s = snapshot, q = quit + save")
    try:
        while True:
            frame = cam.read_latest()
            T_bf, _, _, q = robot.latest()
            corners, ids, _ = detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            found = world.collisions(q)
            close = found[0] if found else None
            line = "marker %d not in view" % args.id
            color = (0, 200, 255)
            if ids is not None and args.id in ids.ravel():
                c = corners[list(ids.ravel()).index(args.id)]
                cv2.aruco.drawDetectedMarkers(frame, [c], np.array([[args.id]], np.int32), (0, 255, 0))
                sols = marker_pose(c, cam.K, cam.dist, size)
                T_base_cam_raw = T_bf @ T_fc
                T_base_cam_cor = T_bf @ T_fc @ D
                # of the two IPPE solutions take the one whose normal points most upward (a tool lying flat: the marker faces up)
                up, err, T_cm = max(((T_base_cam_cor[:3, :3] @ T_cm[:3, 2])[2], err, T_cm) for T_cm, err in sols)
                Traw, Tcor = T_base_cam_raw @ T_cm, T_base_cam_cor @ T_cm
                history.append((q.copy(), Traw, Tcor))
                tilt = math.degrees(math.acos(np.clip(up, -1, 1)))
                line = (f"marker {args.id}: base xyz (corrected) {np.round(1000 * Tcor[:3, 3]).astype(int).tolist()} mm | z raw {1000 * Traw[2, 3]:.0f} / cor {1000 * Tcor[2, 3]:.0f} mm | "
                        f"tilt {tilt:.0f} deg | dist {100 * np.linalg.norm(T_cm[:3, 3]):.0f} cm")
                color = (0, 255, 0)
            banner = None
            if close:
                banner = f"CLOSE TO TOWER (< {args.clearance_mm:.0f} mm): {close}"
            cv2.putText(frame, line, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, line, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
            if banner:
                cv2.rectangle(frame, (0, 40), (frame.shape[1], 78), (0, 0, 200), -1)
                cv2.putText(frame, banner[:90], (14, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("tool marker (s snapshot, q quit + save)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                path = out / f"snapshot_{time.strftime('%H%M%S')}.png"
                cv2.imwrite(str(path), frame)
                print("saved", path)
            if key in (ord("q"), 27):
                break
    finally:
        if history:
            qs = np.array([h[0] for h in history])
            last_save = dict(
                time=time.strftime("%Y-%m-%d %H:%M:%S"), marker_id=args.id, marker_mm=args.marker_mm, q=qs[-1].tolist(), q_spread_rad=float(np.max(np.ptp(qs, axis=0))),
                frames=len(history), T_base_marker_corrected=np.mean([h[2] for h in history], axis=0).tolist(),
                T_base_marker_raw=np.mean([h[1] for h in history], axis=0).tolist(), T_flange_cam=T_fc.tolist(), hand_eye_correction=D.tolist())
            (out / "last_view.json").write_text(json.dumps(last_save, indent=1))
            print("saved", out / "last_view.json", "| marker xyz (corrected, mm):", np.round(1000 * np.array(last_save["T_base_marker_corrected"])[:3, 3], 1).tolist(),
                  "| z raw:", round(1000 * np.array(last_save["T_base_marker_raw"])[2, 3], 1))
        else:
            print("the marker was not seen: nothing saved")
        cam.close()
        robot.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
