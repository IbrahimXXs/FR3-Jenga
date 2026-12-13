"""Free-drive the arm (holding the tool) in front of a tower face and watch the tool tip relative to it.

    python franka/18_position_for_push.py --ip 172.16.0.2 --marker 91

The overlay shows, in the target block's own frame, how far the rod tip is in front of the face (gap), its sideways and
height offsets from the face centre, and the angle between the rod and the push axis, plus a red banner when the arm, hand,
camera or tool is within 25 mm of the tower. The cyan cross is the predicted rod tip, the red cross the face centre (both
projected into the camera image). Guide the tip to about 60-100 mm in front of the marker's face, roughly centred, with the rod
roughly level and along the block's axis, then press q: the pose is saved to results/push/<marker>_user_pose.json.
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

from fr_jenga.survey import SurveyConfig, SurveyWorld
from hardware import D405, RobotState

TIP = 0.1034 + 0.020 + 0.200  # flange to the rod tip along the hand's z axis
ROT_FH = np.array([[math.cos(math.radians(-45)), -math.sin(math.radians(-45)), 0], [math.sin(math.radians(-45)), math.cos(math.radians(-45)), 0], [0, 0, 1]])


def target_face(state: dict, marker: int):
    b = state["blocks"][str(marker // 2)]
    p = np.array(b["position_base_m"])
    yaw = math.radians(b["yaw_deg"])
    sign = 1.0 if marker % 2 else -1.0  # odd id = end B = +x of the block frame
    n = sign * np.array([math.cos(yaw), math.sin(yaw), 0.0])
    return p + n * 0.152 / 2, n, p, b


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", required=True)
    parser.add_argument("--marker", type=int, default=91)
    parser.add_argument("--no-freedrive", action="store_true")
    parser.add_argument("--tower-state", default=str(ROOT / "results" / "scan-data-2" / "reconstruction" / "tower_state.json"))
    args = parser.parse_args()

    state = json.loads(Path(args.tower_state).read_text())
    face, n, centre, block = target_face(state, args.marker)
    t_axis = np.array([-n[1], n[0], 0.0])
    config = SurveyConfig.from_dict(json.loads((ROOT / "configs" / "survey-real.json").read_text()))
    cx, cy = state["tower"]["center_base_xy_m"]
    b0 = config.scene.robot_base_position
    scene = replace(config.scene, robot_base_position=(-cx, -cy, b0[2]), tower_xy=(0.0, 0.0), tower_yaw=math.radians(state["tower"]["yaw_deg"]),
                    block_dimensions=(config.scene.block_dimensions[0], config.scene.block_dimensions[1], state["tower"]["layer_height_m"]))
    config = replace(config, scene=scene, hand=replace(config.hand, tool=True, gripper_width=0.040),
                     planning=replace(config.planning, clearance=0.025))
    world = SurveyWorld(config, Path(tempfile.mkdtemp()))
    he = json.loads((ROOT / "camera" / "calibration" / "handeye.json").read_text())
    D = np.array(json.loads((ROOT / "camera" / "calibration" / "reconstruction_globals.json").read_text())["globals"]["hand_eye_matrix"])
    T_fc = np.array(he["T_flange_cam"]) @ D  # horizontal views of the tower: the tower-derived correction

    print(f"target: marker {args.marker}, block {args.marker // 2} layer {block['layer']}, face centre {np.round(1000 * face, 1).tolist()} mm, "
          f"outward normal {np.round(n[:2], 3).tolist()}, push direction {np.round(-n[:2], 3).tolist()}")
    if not args.no_freedrive:
        input("FREE-DRIVE: the arm goes light and follows your hand while it holds the tool. Hold the enabling device. Enter to start. ")
    cam = D405()
    robot = RobotState(args.ip, freedrive=not args.no_freedrive)
    out = ROOT / "results" / "push"
    out.mkdir(parents=True, exist_ok=True)
    last = None
    try:
        while True:
            frame = cam.read_latest()
            T_bf, _, _, q = robot.latest()
            R_bh = T_bf[:3, :3] @ ROT_FH
            z_h = R_bh[:, 2]
            tip = T_bf[:3, 3] + z_h * TIP
            d = tip - face
            gap, lat, hgt = float(d @ n), float(d @ t_axis), float(d[2])
            ang = math.degrees(math.acos(np.clip(z_h @ (-n), -1, 1)))
            level = math.degrees(math.asin(np.clip(z_h[2], -1, 1)))
            found = world.collisions(q)
            ok = 0.01 < gap < 0.14 and abs(lat) < 0.010 and abs(hgt) < 0.008 and ang < 4.0
            last = dict(q=q.tolist(), tip_m=tip.tolist(), gap_mm=1000 * gap, lateral_mm=1000 * lat, height_mm=1000 * hgt, angle_deg=ang, level_deg=level)
            T_bc = T_bf @ T_fc
            T_cb = np.linalg.inv(T_bc)
            for name, point, color in (("tip", tip, (255, 255, 0)), ("face", face, (0, 0, 255))):
                pc = T_cb[:3, :3] @ point + T_cb[:3, 3]
                if pc[2] > 0.03:
                    uv = cv2.projectPoints(pc.reshape(1, 1, 3), np.zeros(3), np.zeros(3), cam.K, cam.dist)[0].ravel()
                    if 0 <= uv[0] < frame.shape[1] and 0 <= uv[1] < frame.shape[0]:
                        cv2.drawMarker(frame, (int(uv[0]), int(uv[1])), color, cv2.MARKER_CROSS, 36, 3, cv2.LINE_AA)
                        cv2.putText(frame, name, (int(uv[0]) + 10, int(uv[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
            line = f"tip: gap {1000 * gap:5.0f} mm | sideways {1000 * lat:+5.0f} | height {1000 * hgt:+5.0f} | rod vs push axis {ang:4.1f} deg | rod level {level:+4.1f} deg"
            col = (0, 255, 0) if ok else (0, 200, 255)
            cv2.putText(frame, line, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, line, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2, cv2.LINE_AA)
            if found:
                cv2.rectangle(frame, (0, 42), (frame.shape[1], 80), (0, 0, 200), -1)
                cv2.putText(frame, ("CLOSE TO TOWER: " + found[0])[:92], (14, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("position the tool tip (q = save and quit)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        if last:
            last["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
            last["marker"] = args.marker
            (out / f"{args.marker}_user_pose.json").write_text(json.dumps(last, indent=1))
            print("saved", out / f"{args.marker}_user_pose.json", {k: round(v, 1) for k, v in last.items() if k.endswith("_mm") or k.endswith("_deg")})
        cam.close()
        robot.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
