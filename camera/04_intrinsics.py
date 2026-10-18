"""Calibrate the D405 colour intrinsics from board views and cross-check them against the camera's own depth.

    python camera/04_intrinsics.py          # hold the printed board in front of the (stationary) camera

Move the board slowly through the view: near and far (15-40 cm), tilted up to ~40 deg both ways, and into all
corners of the image. A view is stored automatically when the board is still and differs from the previous one;
SPACE stores one by hand, c calibrates, q quits. About 40 well spread views are plenty; the robot does not move.

Reports (1) the calibrated parameters against the factory ones with standard errors, (2) the reprojection error of
held-out views with each set, and (3) the board depth from the pose fit against the D405's factory-calibrated
stereo depth at the same corners. Saves camera/calibration/intrinsics.json.
"""

import json
import time
from pathlib import Path

import cv2
import numpy as np

from board import BoardDetector, make_board
from hardware import D405

HERE = Path(__file__).parent
OUT = HERE / "calibration" / "intrinsics.json"
MIN_CORNERS = 20
TARGET_VIEWS = 40


def pose_of(obj, img, K, dist):
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    proj = cv2.projectPoints(obj, rvec, tvec, K, dist)[0].reshape(-1, 2)
    return rvec, tvec, float(np.sqrt(np.mean(np.sum((proj - img.reshape(-1, 2)) ** 2, axis=1))))


def heldout_rms(views, K, dist):
    errs = [pose_of(o, i, K, dist)[2] for o, i in views]
    return float(np.sqrt(np.mean(np.square(errs))))


def depth_ratio(view, depth, K, dist):
    obj, img = view
    rvec, tvec, _ = pose_of(obj, img, K, dist)
    z_pnp = (obj.reshape(-1, 3) @ cv2.Rodrigues(rvec)[0].T + tvec.ravel())[:, 2]
    uv = np.round(img.reshape(-1, 2)).astype(int)
    z_depth = np.array([np.median(depth[max(v - 2, 0):v + 3, max(u - 2, 0):u + 3]) for u, v in uv])
    ok = z_depth > 0.05
    return float(np.median(z_depth[ok] / z_pnp[ok])) if ok.sum() > 8 else float("nan")


def calibrate(views, depths, size, K0, dist0) -> dict:
    rng = np.random.default_rng(0)
    order = rng.permutation(len(views))
    train, test = [views[i] for i in order[::2]], [views[i] for i in order[1::2]]
    flags = cv2.CALIB_USE_INTRINSIC_GUESS
    rms, K, dist, _, _, std, _, _ = cv2.calibrateCameraExtended([v[0] for v in views], [v[1] for v in views], size, K0.copy(), dist0.copy(), flags=flags)
    _, Kt, distt, *_ = cv2.calibrateCameraExtended([v[0] for v in train], [v[1] for v in train], size, K0.copy(), dist0.copy(), flags=flags)
    ratios_f = [depth_ratio(v, d, K0, dist0) for v, d in zip(views, depths)]
    ratios_c = [depth_ratio(v, d, K, dist) for v, d in zip(views, depths)]
    print(f"\n{len(views)} views, calibration reprojection rms {rms:.3f} px")
    names = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"]
    factory = [K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2], *dist0[:5]]
    new = [K[0, 0], K[1, 1], K[0, 2], K[1, 2], *dist.ravel()[:5]]
    print("param     factory      calibrated   (+- std)")
    for n, f, c, sd in zip(names, factory, new, std.ravel()[:9]):
        print(f"{n:<6} {f:>12.5f} {c:>12.5f}   {sd:.5f}")
    print(f"held-out reprojection rms: factory {heldout_rms(test, K0, dist0):.3f} px, "
          f"calibrated on the other half {heldout_rms(test, Kt, distt):.3f} px")
    print(f"board depth from pose fit / D405 stereo depth: factory {1 / np.nanmedian(ratios_f):.4f}, calibrated {1 / np.nanmedian(ratios_c):.4f} "
          f"(1.0000 = identical; spread {np.nanstd(ratios_f):.4f})")
    return dict(K=K.tolist(), dist=dist.ravel()[:5].tolist(), rms_px=float(rms), views=len(views), factory_K=K0.tolist(),
                factory_dist=dist0.tolist(), std=std.ravel()[:9].tolist(), width=size[0], height=size[1],
                depth_ratio_factory=float(np.nanmedian(ratios_f)), depth_ratio_calibrated=float(np.nanmedian(ratios_c)))


def main() -> None:
    cam = D405(depth=True)
    board = make_board()
    detector = BoardDetector(cam.K, cam.dist)
    views, depths, last_pose, last_img, still_since = [], [], None, None, None
    print("hold the board in front of the camera; move slowly through near/far/tilted/corner poses. SPACE store, c calibrate, q quit")
    try:
        while True:
            frame, depth = cam.read_rgbd()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            result = detector.detect(gray)
            store = False
            if result is not None and result[2] >= MIN_CORNERS:
                T, rms, n, corners, ids = result
                cv2.aruco.drawDetectedCornersCharuco(frame, corners, None, (0, 255, 0))
                img = corners.reshape(-1, 2)
                moving = last_img is None or last_img.shape != img.shape or np.max(np.abs(img - last_img)) > 1.5
                last_img = img
                still_since = time.time() if moving or still_since is None else still_since
                different = last_pose is None or np.linalg.norm(T[:3, 3] - last_pose[:3, 3]) > 0.015 or \
                    np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ last_pose[:3, :3]) - 1) / 2, -1, 1))) > 7
                store = time.time() - still_since > 0.4 and different
            else:
                last_img, still_since = None, None
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" ") and result is not None and result[2] >= MIN_CORNERS:
                store = True
            if store:
                obj, img = board.matchImagePoints(result[3], result[4])
                views.append((obj, img))
                depths.append(depth.copy())
                last_pose, still_since = result[0], None
                print(f"stored view {len(views)} ({result[2]} corners)")
            if key == ord("c") or len(views) >= TARGET_VIEWS:
                if len(views) < 12:
                    print("need at least 12 views")
                else:
                    OUT.parent.mkdir(exist_ok=True)
                    OUT.write_text(json.dumps(calibrate(views, depths, (cam.width, cam.height), cam.K, cam.dist), indent=1))
                    print(f"saved {OUT}")
                    break
            cv2.putText(frame, f"views {len(views)}/{TARGET_VIEWS}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow("intrinsics (SPACE store, c calibrate, q quit)", frame)
    finally:
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
