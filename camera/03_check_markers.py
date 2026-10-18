"""Read the real tower's ArUco markers with the wrist camera and compare them with the nominal tower.

    python camera/03_check_markers.py --ip 172.16.0.2 --freedrive    # hand-guide the arm, watch the markers
    python camera/03_check_markers.py --ip 172.16.0.2                # read-only robot state

Each detected marker (20 mm, DICT_5X5_250) gets a pose from solvePnP (IPPE_SQUARE) and is moved into the robot
base frame with the hand-eye result and the live robot pose. The expected position comes from the simulation's
tower at the tape mark (default 0.60 m ahead, yaw 45 deg, board plane = table). With >= 3 markers the script
fits a planar rigid offset (dx, dy, dyaw) of the real tower relative to that nominal pose; SPACE appends the
frame's detections to camera/calibration/marker_check.csv, q quits.

Residuals mix hand-eye error (~5 mm), marker-sticker placement error and tower error, so treat one frame as a
smoke test; the statistics over many frames and poses are what matter.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from fr_jenga.markers import MarkerConfig, markers_for_blocks  # noqa: E402
from fr_jenga.scene import _blocks  # noqa: E402
from fr_jenga.survey import real_tower_scene  # noqa: E402

from geometry import inv, lift_to_plane, pose  # noqa: E402
from hardware import D405, RobotState  # noqa: E402

HERE = Path(__file__).parent
CSV = HERE / "calibration" / "marker_check.csv"


def marker_pose(corners, K, dist, size):
    h = size / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, corners.reshape(4, 2).astype(np.float32), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if n == 0:
        return None
    T = pose(cv2.Rodrigues(rvecs[0])[0], tvecs[0].ravel())
    return T, float(np.ravel(errs[0])[0])


def fit_planar(expected, measured):
    """Rigid 2D fit measured ~ R(dyaw) expected + t; returns (dx, dy, dyaw_deg, residual rms mm)."""
    ce, cm = expected.mean(axis=0), measured.mean(axis=0)
    H = (expected - ce).T @ (measured - cm)
    yaw = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    t = cm - R @ ce
    res = measured - (expected @ R.T + t)
    return t[0], t[1], np.degrees(yaw), 1000 * float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", required=True)
    parser.add_argument("--freedrive", action="store_true")
    parser.add_argument("--distance", type=float, default=0.60)
    parser.add_argument("--lateral", type=float, default=0.0)
    parser.add_argument("--yaw", type=float, default=45.0)
    parser.add_argument("--calibration", default=str(HERE / "calibration" / "handeye.json"))
    args = parser.parse_args()

    cal = json.loads(Path(args.calibration).read_text())
    T_fc, T_base_board = np.array(cal["T_flange_cam"]), np.array(cal["T_base_board"])
    scene = real_tower_scene(tower_yaw=np.radians(args.yaw))
    mc = MarkerConfig()
    expected_world = {m.id: m for m in markers_for_blocks({b["name"]: b for b in _blocks(scene)}, mc, scene.tower_yaw)}
    # tower frame -> base frame: the tower centre is (distance, lateral) ahead/left; table height from the board plane
    z0 = lift_to_plane(np.array([[args.distance, args.lateral]]), T_base_board)[0, 2]
    shift = np.array([args.distance, args.lateral, z0 - scene.table_top])
    expected = {i: m.center + shift for i, m in expected_world.items()}

    cam = D405()
    robot = RobotState(args.ip, args.freedrive)
    detector = cv2.aruco.ArucoDetector(mc.aruco_dictionary(), cv2.aruco.DetectorParameters())
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector.setDetectorParameters(params)
    print(f"expected tower: centre {args.distance:.3f} m ahead, {args.lateral:+.3f} m left, yaw {args.yaw:g} deg; SPACE log, q quit")
    new_file = not CSV.exists()
    CSV.parent.mkdir(exist_ok=True)
    try:
        while True:
            frame = cam.read()
            corners, ids, _ = detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            T_base_cam = robot.latest()[0] @ T_fc
            rows = []
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                for c, i in zip(corners, ids.ravel()):
                    if int(i) not in expected:
                        continue
                    result = marker_pose(c, cam.K, cam.dist, mc.size)
                    if result is None:
                        continue
                    T_cm, err = result
                    p_base = (T_base_cam @ np.append(T_cm[:3, 3], 1))[:3]
                    normal_base = T_base_cam[:3, :3] @ T_cm[:3, 2]
                    incidence = np.degrees(np.arccos(np.clip(-normal_base @ (T_base_cam[:3, :3] @ T_cm[:3, 3]) / np.linalg.norm(T_cm[:3, 3]), -1, 1)))
                    side_px = float(np.mean(np.linalg.norm(c.reshape(4, 2) - np.roll(c.reshape(4, 2), -1, axis=0), axis=1)))
                    rows.append(dict(id=int(i), x=p_base[0], y=p_base[1], z=p_base[2], ex=expected[int(i)][0], ey=expected[int(i)][1],
                                     ez=expected[int(i)][2], dist_cm=100 * np.linalg.norm(T_cm[:3, 3]), incidence=incidence, side_px=side_px, reproj=err))
            text = f"markers {len(rows)}"
            if len(rows) >= 3:
                exp = np.array([[r["ex"], r["ey"]] for r in rows])
                mea = np.array([[r["x"], r["y"]] for r in rows])
                dx, dy, dyaw, rms = fit_planar(exp, mea)
                dz = np.mean([r["z"] - r["ez"] for r in rows])
                text += f"  tower offset dx {dx * 1000:+.1f} dy {dy * 1000:+.1f} dz {dz * 1000:+.1f} mm  dyaw {dyaw:+.1f} deg  fit rms {rms:.1f} mm"
            cv2.putText(frame, text, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow("tower markers (SPACE log, q quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" ") and rows:
                with CSV.open("a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=["time", *rows[0].keys()])
                    if new_file:
                        writer.writeheader()
                        new_file = False
                    for r in rows:
                        writer.writerow(dict(time=time.time(), **r))
                print(f"logged {len(rows)} markers; {text}")
    finally:
        cam.close()
        robot.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
