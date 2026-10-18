"""Live D405 view with the tower footprint drawn on the table, so you can place the tower exactly.

    python camera/02_tower_overlay.py                    # board visible: footprint from the board
    python camera/02_tower_overlay.py --ip 172.16.0.2    # also use the robot pose (works with the board hidden)
    python camera/02_tower_overlay.py --ip 172.16.0.2 --freedrive   # ...and hand-guide the arm while watching

Needs camera/calibration/handeye.json from 01_handeye.py. The default pose is the recommended one from
results/push-study/summary.json (0.60 m in front of the base, yaw 45 deg). Keep the board where it was during
calibration. Green = tower footprint (152 x 152 mm), yellow = +-tolerance band; place the tower's outer
corners on the green lines, then check by eye from the live view. Keys: s snapshot, q quit.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from board import BoardDetector
from geometry import TOWER_SIDE_M, densify, inv, lift_to_plane, project, tower_footprint_base
from hardware import D405, RobotState

HERE = Path(__file__).parent
SUMMARY = HERE.parent / "results" / "push-study" / "summary.json"


def draw_polyline(img, pts, front, color, thickness):
    ok = front & np.roll(front, -1)
    for a, b, good in zip(pts, np.roll(pts, -1, axis=0), ok):
        if good and np.all(np.isfinite([a, b])):
            cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), color, thickness, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", help="robot address; enables the robot-pose fallback and the agreement check")
    parser.add_argument("--freedrive", action="store_true", help="also hand-guide the arm (damping-only torque control, needs --ip)")
    parser.add_argument("--calibration", default=str(HERE / "calibration" / "handeye.json"))
    parser.add_argument("--distance", type=float, help="tower centre in front of the base [m]")
    parser.add_argument("--lateral", type=float, help="tower centre to the left of the base [m]")
    parser.add_argument("--yaw", type=float, help="tower yaw [deg, counter-clockwise from above]")
    parser.add_argument("--side", type=float, default=TOWER_SIDE_M, help="footprint side [m]")
    parser.add_argument("--tolerance", type=float, default=0.005, help="yellow band half-width [m]")
    args = parser.parse_args()

    default = json.loads(SUMMARY.read_text())["placement"] if SUMMARY.exists() else dict(distance=0.6, lateral=0.0, yaw_deg=45.0)
    distance = default["distance"] if args.distance is None else args.distance
    lateral = default["lateral"] if args.lateral is None else args.lateral
    yaw = default["yaw_deg"] if args.yaw is None else args.yaw

    cal = json.loads(Path(args.calibration).read_text())
    T_flange_cam, T_base_board = np.array(cal["T_flange_cam"]), np.array(cal["T_base_board"])
    cam = D405()
    detector = BoardDetector(cam.K, cam.dist)
    robot = RobotState(args.ip, args.freedrive) if args.ip else None
    print(f"tower centre {distance:.3f} m ahead, {lateral:+.3f} m left, yaw {yaw:g} deg; calibration quality: {cal['quality']} "
          f"({cal['trans_std_mm']:.1f} mm)")

    xy = tower_footprint_base(distance, lateral, yaw, args.side)
    outer = tower_footprint_base(distance, lateral, yaw, args.side + 2 * args.tolerance)
    center = lift_to_plane(np.array([[distance, lateral]]), T_base_board)
    face_a = lift_to_plane(tower_footprint_base(distance, lateral, yaw, 0.0)[:1] + _rot(yaw, [-args.side / 2, 0]), T_base_board)
    face_b = lift_to_plane(tower_footprint_base(distance, lateral, yaw, 0.0)[:1] + _rot(yaw, [0, args.side / 2]), T_base_board)
    poly, band = lift_to_plane(densify(xy), T_base_board), lift_to_plane(densify(outer), T_base_board)
    corners3 = lift_to_plane(xy, T_base_board)

    try:
        while True:
            frame = cam.read()
            result = detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            T_cam_base, source, note = None, "", ""
            if result is not None:
                T_cam_base, source = result[0] @ inv(T_base_board), "board"
                cv2.aruco.drawDetectedCornersCharuco(frame, result[3], None, (255, 160, 0))
            if robot is not None:
                T_robot = inv(robot.latest()[0] @ T_flange_cam)
                if T_cam_base is None:
                    T_cam_base, source = T_robot, "robot pose"
                else:
                    err = np.linalg.norm(inv(T_cam_base)[:3, 3] - inv(T_robot)[:3, 3]) * 1000
                    note = f"board vs robot camera position differ {err:.1f} mm"
            if T_cam_base is None:
                cv2.putText(frame, "board not visible: aim the camera at the board", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            else:
                for pts3, color, thick in ((band, (0, 255, 255), 1), (poly, (0, 255, 0), 2)):
                    px, front = project(pts3, T_cam_base, cam.K, cam.dist)
                    draw_polyline(frame, px, front, color, thick)
                px, front = project(np.vstack([corners3, center, face_a, face_b]), T_cam_base, cam.K, cam.dist)
                for k in range(4):
                    if front[k]:
                        cv2.circle(frame, tuple(np.round(px[k]).astype(int)), 6, (0, 255, 0), 2, cv2.LINE_AA)
                if front[4]:
                    c = tuple(np.round(px[4]).astype(int))
                    cv2.drawMarker(frame, c, (0, 255, 0), cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)
                for k, label in ((5, "push face A (even layers)"), (6, "push face B (odd layers)")):
                    if front[k]:
                        cv2.putText(frame, label, tuple(np.round(px[k]).astype(int) + [8, -8]), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
                cv2.putText(frame, f"footprint from {source}   {note}", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, f"tower centre {distance:.3f} m ahead {lateral:+.3f} m left, yaw {yaw:g} deg   (s snapshot, q quit)", (20, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("tower placement", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                path = HERE / "calibration" / f"placement_{time.strftime('%Y%m%d-%H%M%S')}.png"
                cv2.imwrite(str(path), frame)
                print("saved", path)
    finally:
        cam.close()
        if robot is not None:
            robot.close()
        cv2.destroyAllWindows()


def _rot(yaw_deg, v):
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return np.array([[c, -s], [s, c]]) @ np.asarray(v, float)


if __name__ == "__main__":
    main()
