"""Hand-eye calibration: where is the D405 relative to the gripper, and where is the board in the robot frame?

    python camera/01_handeye.py --ip 172.16.0.2 --freedrive     # hand-guide the arm (gravity-compensated)
    python camera/01_handeye.py --ip 172.16.0.2                 # read-only: you move the arm another way
    python camera/01_handeye.py --resolve                       # re-solve saved samples, no hardware

Tape the printed board flat on the table; it must not move until the tower is placed. Move the arm so the
board is fully visible, hold still, press SPACE. Take 15-25 samples that differ a lot: heights 20-40 cm,
tilt the camera +-25 deg left/right/forward/back, and rotate the gripper about its own axis. Press s to
solve and save camera/calibration/handeye.json, u to undo, q to quit.

The robot is only moved by you. --freedrive sends damping torques only (a 1 kHz torque loop in a child
process); keep the enabling device / user stop in your hand and expect it to stop if the process dies.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from board import BoardDetector, printed_scale
from geometry import average_poses, inv, pose, rotation_angle, rpy_deg, solve_hand_eye
from hardware import D405, RobotState

HERE = Path(__file__).parent
SAMPLES = HERE / "calibration" / "handeye_samples.npz"
OUT = HERE / "calibration" / "handeye.json"
MIN_SAMPLES = 10


def solve_and_save(samples, intrinsics, F_T_EE) -> None:
    T_bf, T_cb = list(samples["T_base_flange"]), list(samples["T_cam_board"])
    spread = max(rotation_angle(a[:3, :3].T @ b[:3, :3]) for a in T_bf for b in T_bf)
    print(f"\n{len(T_bf)} samples, largest rotation difference between two poses: {spread:.0f} deg")
    if spread < 40:
        print("WARNING: poses are too similar; the rotation part will be poorly determined. Tilt and rotate more.")
    results = solve_hand_eye(T_bf, T_cb)
    print("method      board-position spread [mm] rms / max   rotation spread [deg]")
    for r in results:
        print(f"{r['method']:<11} {r['trans_std_mm']:>8.2f} / {r['trans_max_mm']:<8.2f}            {r['rot_std_deg']:.2f}")
    best = results[0]
    T_fc = best["T_flange_cam"]
    T_ec = inv(F_T_EE) @ T_fc
    quality = "good" if best["trans_std_mm"] < 3 else ("usable" if best["trans_std_mm"] < 6 else "POOR: take more varied samples")
    print(f"\nbest: {best['method']} ({quality})")
    for label, T in (("flange", T_fc), ("gripper (EE / fingertip centre)", T_ec)):
        r, p, y = rpy_deg(T[:3, :3])
        print(f"camera in {label} frame: xyz = {np.round(T[:3, 3] * 1000, 1)} mm, rpy = ({r:.1f}, {p:.1f}, {y:.1f}) deg")
    print("(camera frame: x right, y down, z along the viewing direction; EE frame: z points out of the fingers)")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(dict(
        intrinsics=intrinsics, board_scale=printed_scale(), method=best["method"], quality=quality,
        trans_std_mm=best["trans_std_mm"], rot_std_deg=best["rot_std_deg"], samples=len(T_bf),
        T_flange_cam=T_fc.tolist(), T_ee_cam=T_ec.tolist(), F_T_EE=np.asarray(F_T_EE).tolist(),
        T_base_board=best["T_base_board"].tolist(),
        camera_in_ee_xyz_mm=(T_ec[:3, 3] * 1000).tolist(), camera_in_flange_xyz_mm=(T_fc[:3, 3] * 1000).tolist()), indent=1))
    print(f"saved {OUT}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", default="172.16.0.2")
    parser.add_argument("--freedrive", action="store_true", help="hand-guide mode (damping-only torque control)")
    parser.add_argument("--resolve", action="store_true", help="re-solve the saved samples without hardware")
    parser.add_argument("--fresh", action="store_true", help="ignore saved samples and start over")
    args = parser.parse_args()

    store = dict(T_base_flange=[], T_cam_board=[])
    if args.resolve and not SAMPLES.exists():
        parser.error(f"no saved samples at {SAMPLES}")
    if SAMPLES.exists() and not args.fresh:
        data = np.load(SAMPLES)
        store = dict(T_base_flange=list(data["T_base_flange"]), T_cam_board=list(data["T_cam_board"]))
        saved_F_T_EE, saved_intrinsics = data["F_T_EE"], json.loads(str(data["intrinsics"]))
        sample_scale = float(data["board_scale"]) if "board_scale" in data else 1.0
        factor = printed_scale() / sample_scale  # board pose translations scale with the board's real size
        if abs(factor - 1) > 1e-6:
            store["T_cam_board"] = [pose(T[:3, :3], T[:3, 3] * factor) for T in store["T_cam_board"]]
            print(f"samples were taken at board scale {sample_scale:.4f}; rescaled to {printed_scale():.4f}")
        print(f"loaded {len(store['T_base_flange'])} saved samples")
    if args.resolve:
        solve_and_save(store, saved_intrinsics, saved_F_T_EE)
        return

    if args.freedrive:
        input("Free-drive: the arm will become light and follow your hand. Hold the enabling device. Press Enter to start.")
    cam = D405()
    intrinsics = dict(K=cam.K.tolist(), dist=cam.dist.tolist(), width=cam.width, height=cam.height, serial=cam.serial)
    detector = BoardDetector(cam.K, cam.dist)
    robot = RobotState(args.ip, args.freedrive)
    F_T_EE = robot.latest()[2]
    print(f"{cam.name} {cam.serial} (USB {cam.usb}); robot connected. SPACE capture | u undo | s solve+save | q quit")

    def save() -> None:
        SAMPLES.parent.mkdir(exist_ok=True)
        np.savez(SAMPLES, T_base_flange=np.array(store["T_base_flange"]), T_cam_board=np.array(store["T_cam_board"]),
                 F_T_EE=F_T_EE, intrinsics=json.dumps(intrinsics), board_scale=detector.scale)

    message, message_until = "", 0.0
    try:
        while True:
            frame = cam.read()
            result = detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            if result is not None:
                cv2.aruco.drawDetectedCornersCharuco(frame, result[3], None, (0, 255, 0))
            status = "board not found" if result is None else f"board ok: {result[2]}/54 corners, {result[1]:.2f} px"
            cv2.putText(frame, f"samples {len(store['T_base_flange'])}   {status}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 0, 255) if result is None else (0, 255, 0), 2)
            if time.time() < message_until:
                cv2.putText(frame, message, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
            cv2.imshow("hand-eye (SPACE capture, s solve, u undo, q quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("u") and store["T_base_flange"]:
                store["T_base_flange"].pop(), store["T_cam_board"].pop()
                save()
            if key == ord("s"):
                if len(store["T_base_flange"]) < MIN_SAMPLES:
                    message, message_until = f"need at least {MIN_SAMPLES} samples", time.time() + 3
                else:
                    solve_and_save(store, intrinsics, F_T_EE)
            if key == ord(" "):
                poses_robot, poses_board, rms_values = [], [], []
                first = robot.latest()[0]
                for _ in range(15):
                    r = detector.detect(cv2.cvtColor(cam.read(), cv2.COLOR_BGR2GRAY))
                    if r is not None:
                        poses_board.append(r[0]), rms_values.append(r[1])
                last = robot.latest()[0]
                moved = np.linalg.norm(last[:3, 3] - first[:3, 3]) * 1000, rotation_angle(first[:3, :3].T @ last[:3, :3])
                if len(poses_board) < 12:
                    message = "board lost during capture; hold still with the board in view"
                elif moved[0] > 1.0 or moved[1] > 0.3:
                    message = f"arm moved ({moved[0]:.1f} mm, {moved[1]:.1f} deg) during capture; hold still"
                elif np.mean(rms_values) > 1.0:
                    message = f"board fit is poor ({np.mean(rms_values):.2f} px): blur, glare or a bent board?"
                else:
                    store["T_base_flange"].append(average_poses([first, last]))
                    store["T_cam_board"].append(average_poses(poses_board))
                    save()
                    message = f"sample {len(store['T_base_flange'])} saved"
                print(message)
                message_until = time.time() + 3
    finally:
        cam.close()
        robot.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
