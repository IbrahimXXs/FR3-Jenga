"""Save a new tool placement from where the arm stands (after franka/16_tool_view.py: the operator guided the camera over the tool marker).
Read-only: the robot does not move.

    python franka/16_tool_view.py --ip 172.16.0.2               # 1. free-drive the camera over the tool marker, q saves
    python franka/22_tool_placement.py --ip 172.16.0.2           # 2. capture from there (read-only)
    python franka/22_tool_placement.py --plan                    # 3. plan the pick-up at that place (twin only)
    python franka/22_tool_placement.py --test [--ip 172.16.0.2]  # 4. pick the tool up and put it back (dry run without --ip)

Writes (the previous files are kept in results/tool-view/old-socket-2026-10/):
  results/tool-view/scene_top.npz        depth points in the base frame around the tool (obstacle height map for the planner), marker corners
  results/tool-view/tool_scene.json      handle top centre (stereo inside the marker quad, raw hand-eye): the grasp position
  results/tool-view/tool_view_pose.json  these joints: the viewpoint from which the tool is checked before every pick-up
  results/tool-view/socket_marker_reference.json   where marker 200 reads from that viewpoint with the tool in its socket
The position is fixed by this capture; the handle's turn is read from the marker at every pick-up.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "camera"))
from hardware import D405, RobotState  # noqa: E402

OUT = ROOT / "results" / "tool-view"


def plan_pickup():
    """The vertical grasp line at the saved place, both closing axes of the square handle, several IK seeds; writes pickup_pose_socket.json."""
    import runpy, glob, os, argparse
    g = runpy.run_path("franka/21_calibrate.py", run_name="lib")
    Cal, push19, ROOT = g["Calibrator"], g["push19"], g["ROOT"]
    import glob, os
    state = max(glob.glob("results/calibration/states/state_*.json"), key=os.path.getmtime)
    args = argparse.Namespace(ip=None, dry_run=True, state=state, look=False, extract=None, output=None, go_pre=False, plan_only=False,
                              experiments=None, tool_in_hand=False, tip_cam_mm=None, snap_level=0)
    Cal.extra_keepout = lambda self: []  # the tower collapsed; the pick-up is far from it anyway
    cal = Cal(args)
    cal.world.set_tower_collidable(False)
    top = np.array(json.load(open(ROOT / "results/tool-view/tool_scene.json"))["top_center_base_m"])
    from fr_jenga.toolgrasp import load_scene
    sc = load_scene(ROOT / "results/tool-view/scene_top.npz", cal.D, 28.59)
    q_view = cal.q_top.copy()
    cube = np.array([top[0], top[1], cal.GRASP_TCP_Z])
    cam = cal.world.config.camera
    print("marker axes (base xy):", np.round(sc.axes, 3).tolist(), "| grasp TCP", np.round(1000 * cube, 1).tolist(), flush=True)
    best = None
    rng = np.random.default_rng(0)
    cal.world.set_gripper(0.065)
    cal.world.set_tool_state("standing", collide_standing=False)
    for ax in sc.axes:
        for sgn in (1.0, -1.0):
            ax_y = sgn * ax / np.linalg.norm(ax)
            R_WH = np.column_stack([np.cross(list(ax_y) + [0.0], [0, 0, -1.0]), list(ax_y) + [0.0], [0, 0, -1.0]])
            R_WF = R_WH @ push19.R_FH.T
            for seed0 in [q_view, *[q_view + rng.normal(0, 0.4, 7) for _ in range(30)]]:
                out, q_prev, ok = [], seed0, True
                for hh in np.arange(0.120, -1e-9, -push19.STEP):
                    p_F = cube + np.array([0.0, 0.0, hh]) - 0.1034 * R_WH[:, 2]
                    q = push19.precise_ik(cal.world, p_F + R_WF @ np.asarray(cam.mount_position) + cal.base_pos, R_WF @ cam.mount_rotation(), q_prev)
                    if q is None or (out and np.max(np.abs(q - out[-1])) > 0.02):
                        ok = False; break
                    out.append(q); q_prev = q
                if not ok:
                    continue
                line = np.array(out)
                coll = [i for i in range(0, len(line), 3) if cal.world.collisions(line[i])]
                if coll:
                    print(f"  axis {np.round(ax_y, 2).tolist()}: line in collision ({cal.world.collisions(line[coll[-1]])[:2]})", flush=True)
                    break
                cost = float(np.max(np.abs(line[0] - q_view)))
                if best is None or cost < best[0]:
                    best = (cost, line, R_WH, ax_y)
                break
    if best is None:
        sys.exit("no clean vertical grasp line at the new place")
    cost, line, R_WH, ax_y = best
    cal.world.set_gripper(0.08)
    path = cal.plan(q_view, line[0], "viewpoint -> pre-grasp", seed=5)
    print(f"chosen closing axis {np.round(ax_y, 3).tolist()}: pre-grasp {cost:.2f} rad from the viewpoint; path {len(path)} waypoints", flush=True)
    old = json.load(open(ROOT / "results/tool-view/pickup_pose_socket.json"))
    new = dict(old, label=f"new place 2026-11-12: close along {np.round(ax_y, 3).tolist()}", cube_center_m=[round(float(top[0]), 4), round(float(top[1]), 4), round(float(top[2]) - 0.020, 4)],
               q_start=q_view.tolist(), path_to_pre=[np.asarray(p).tolist() for p in path], q_pre=line[0].tolist(), q_grasp=line[-1].tolist(), hand_R=R_WH.tolist())
    json.dump(new, open(ROOT / "results/tool-view/pickup_pose_socket.json", "w"), indent=1)
    print("saved pickup_pose_socket.json: cube", new["cube_center_m"], flush=True)


def test_pickup(a):
    """Pick the tool up at the saved place and put it back (the tower model is ignored: the pick-up place is away from it)."""
    import runpy, glob, os
    g = runpy.run_path("franka/21_calibrate.py", run_name="lib")
    Cal = g["Calibrator"]
    # the tower stands (newest scan in results/calibration/states): it and its padding count
    state = max(glob.glob("results/calibration/states/state_*.json"), key=os.path.getmtime)
    args = argparse.Namespace(ip=a.ip, dry_run=not a.ip, state=state, look=False, extract=None, output=None, go_pre=False, plan_only=False,
                              experiments=None, tool_in_hand=False, tip_cam_mm=None, snap_level=0)
    cal = Cal(args)
    try:
        cal.arm_open()
        cal.step2_tool()
        print("PICKED UP", flush=True)
        cal.measure_tip()
        cal.step4_return()
        print("RETURNED", flush=True)
    finally:
        cal.finish()


def near_robot(P, q, radius=0.09):
    """Mask of base-frame points within ``radius`` of the robot's link chain (base, links 1-7, hand) at joints ``q``."""
    import tempfile

    import mujoco

    sys.path.insert(0, str(ROOT / "src"))
    from fr_jenga.survey import SurveyConfig, SurveyWorld

    cfg = SurveyConfig.from_dict(json.loads((ROOT / "configs" / "survey-real.json").read_text()))
    w = SurveyWorld(cfg, Path(tempfile.mkdtemp()))
    w.set_q(np.asarray(q))
    mujoco.mj_forward(w.model, w.data)
    base = np.asarray(cfg.scene.robot_base_position)
    names = ["fr3_link0", *[f"fr3_link{i}" for i in range(1, 8)], "fh_hand"]
    pts = []
    for nm in names:
        try:
            pts.append(w.data.xpos[w.model.body(nm).id] - base)
        except KeyError:
            continue
    pts = [np.array([pts[0][0], pts[0][1], 0.0])] + pts  # the base column down to the table
    hb = w.model.body("fh_hand").id
    pts.append(w.data.xpos[hb] - base + w.data.xmat[hb].reshape(3, 3)[:, 2] * 0.115)  # on to the fingertips (they hang ~16 cm below the camera)
    mask = np.zeros(len(P), bool)
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
        mask |= np.linalg.norm(P - (a + t[:, None] * ab), axis=1) < radius
    return mask


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--id", type=int, default=200)
    ap.add_argument("--frames", type=int, default=15)
    args = ap.parse_args()
    if args.plan:
        return plan_pickup()
    if args.test:
        return test_pickup(args)
    if not args.ip:
        ap.error("give --ip for the capture")
    he = json.loads((ROOT / "camera" / "calibration" / "handeye.json").read_text())
    T_fc = np.array(he["T_flange_cam"])
    D = np.array(json.loads((ROOT / "camera" / "calibration" / "reconstruction_globals.json").read_text())["globals"]["hand_eye_matrix"])
    robot = RobotState(args.ip, freedrive=False)
    cam = D405(depth=True, fps=15)
    time.sleep(1.0)
    T_bf, _, _, q = robot.latest()
    colors, depths = [], []
    for _ in range(args.frames):
        c, d = cam.read_rgbd()
        colors.append(c)
        depths.append(d)
    T_bf2, _, _, q2 = robot.latest()
    cam.close()
    robot.close()
    if np.max(np.abs(q2 - q)) > 1e-3:
        sys.exit("the arm moved during the capture: hold it still and run again")
    color = colors[len(colors) // 2]
    depth = np.nanmedian(np.where(np.array(depths) > 0, np.array(depths), np.nan), axis=0)
    dp = cv2.aruco.DetectorParameters()
    dp.adaptiveThreshWinSizeMin, dp.adaptiveThreshWinSizeMax, dp.adaptiveThreshWinSizeStep = 3, 53, 4  # a large marker with glare (close views)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250), dp)
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY))
    if ids is None or args.id not in ids.ravel():
        sys.exit(f"marker {args.id} is not in view from here")
    quad = corners[list(ids.ravel()).index(args.id)].reshape(4, 2)
    K = cam.K
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    # clean depth: no pixel closer than 15 cm (only the robot's own fingers can be closer to the camera than the handle top) and no pixel on a
    # depth edge (stereo smears the drop from the handle to the table into false columns beside it: 2026-11-12, 30-40 mm from the handle)
    filled = np.nan_to_num(depth, nan=0.0).astype(np.float32)
    med = cv2.medianBlur(filled, 5)
    edge = cv2.dilate((np.abs(filled - med) > 0.008).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    # no depth from dark, texture-less patches either: stereo cannot match there (2026-11-12: the arm's shadow on the table gave 7-28 cm
    # columns between the tool and the tower)
    g = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY).astype(np.float32)
    local_std = np.sqrt(np.maximum(cv2.blur(g * g, (15, 15)) - cv2.blur(g, (15, 15)) ** 2, 0))
    # 2026-11-13: bright bare table gives false 3-13 cm speckles near the robot base as well: no texture, no depth, whatever the brightness
    blind = cv2.dilate(((g < 70) & (local_std < 6)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    blind |= local_std < 6
    # nor from the top band of the picture (2026-11-13, camera 20 cm over the handle: stereo gave 10-27 cm columns there over the bare table
    # between the robot base and the tool; nothing stands there and it is not the arm)
    band = v < 80
    ok = np.isfinite(depth) & (depth > 0.15) & (depth < 1.2) & ~edge & ~blind & ~band
    z = depth[ok]
    P_cam = np.column_stack([(u[ok] - K[0, 2]) / K[0, 0] * z, (v[ok] - K[1, 2]) / K[1, 1] * z, z])
    T_bc_cor = T_bf @ T_fc @ D  # load_scene() undoes D
    T_bc_raw = T_bf @ T_fc
    P = P_cam @ T_bc_cor[:3, :3].T + T_bc_cor[:3, 3]
    # handle top: stereo points inside the marker quad (shrunk by 15 % against edge pixels), raw hand-eye as for the old socket
    centre = quad.mean(axis=0)
    inner = (centre + 0.85 * (quad - centre)).astype(np.float32)
    mask = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(mask, inner.astype(np.int32), 1)
    sel = ok & (mask > 0)
    zq = depth[sel]
    Pm = np.column_stack([(u[sel] - K[0, 2]) / K[0, 0] * zq, (v[sel] - K[1, 2]) / K[1, 1] * zq, zq])
    top = np.median(Pm @ T_bc_raw[:3, :3].T + T_bc_raw[:3, 3], axis=0)
    print(f"marker {args.id}: {len(zq)} depth points on the marker; handle top (raw hand-eye) {np.round(1000 * top, 1).tolist()} mm, "
          f"camera {100 * float(np.median(zq)):.0f} cm above it", flush=True)
    # the robot itself is not an obstacle either (2026-11-12: its base and forearm, in view from above the tool, became 10-28 cm columns
    # between the tool and the tower and blocked the low pushes): drop points within 9 cm of the arm's link axes at this pose
    P = P[~near_robot(P, q)]
    # the tool itself (handle cube and rod: within 50 mm of its axis and higher than 150 mm) is not an obstacle; its side faces seen at an angle
    # read up to 12 mm outside the cube
    tool = (np.max(np.abs(P[:, :2] - top[:2]), axis=1) < 0.050) & (P[:, 2] > 0.150)
    P = P[~tool]
    # nor the tower (2026-11-13: it stands in the corner of the picture; every planner has its own padded tower model, and the scan planner's
    # tool keep-out does not leave the tower out): drop points within 14 cm of the tower centre in configs/survey-real.json
    sc = json.loads((ROOT / "configs" / "survey-real.json").read_text())["scene"]
    tower_b = np.array(sc.get("tower_xy", [0.0, 0.0])[:2]) - np.array(sc["robot_base_position"][:2])
    in_tower = np.linalg.norm(P[:, :2] - tower_b, axis=1) < 0.14
    print(f"tower at {np.round(tower_b, 3).tolist()} (base frame): {int(in_tower.sum())} depth points on it left out", flush=True)
    P = P[~in_tower]
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    np.savez_compressed(OUT / "scene_top.npz", points=P.astype(np.float32), T_bc=T_bc_cor, q=q, corners=quad.reshape(1, 4, 2).astype(np.float32)[0], K=K)
    cv2.imwrite(str(OUT / "top_color.png"), color)
    old = json.loads((OUT / "tool_scene.json").read_text())
    (OUT / "tool_scene.json").write_text(json.dumps(dict(old, note=f"Top-down capture of the upright tool at its new place, {stamp}: stereo plane centre "
                                                         "of the marker (raw hand-eye)", top_center_base_m=np.round(top, 4).tolist()), indent=1))
    (OUT / "tool_view_pose.json").write_text(json.dumps(dict(time=stamp, q=q.tolist(), note="viewpoint over the tool marker, guided by the operator; "
                                                              "the tool is checked from here before every pick-up"), indent=1))
    (OUT / "socket_marker_reference.json").write_text(json.dumps(dict(
        comment="Where marker 200 reads (raw hand-eye, base frame, centre of the marker plane) with the tool standing in its socket, seen from "
                "tool_view_pose.json. The socket position is fixed; the handle's turn is read live.", time=stamp, marker_center_m=np.round(top, 4).tolist()), indent=1))
    # the twin's tool stand (configs/survey-real.json): position, marker plane height and the marker's x axis
    R_cm = None
    obj = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], np.float32) * (28.59 / 2000)
    _, rvecs, _, _ = cv2.solvePnPGeneric(obj, quad.astype(np.float32), K, np.zeros(5), flags=cv2.SOLVEPNP_IPPE_SQUARE)
    R_bm = max((T_bc_raw[:3, :3] @ cv2.Rodrigues(r)[0] for r in rvecs), key=lambda R: R[2, 2])
    yaw = float(np.degrees(np.arctan2(R_bm[1, 0], R_bm[0, 0])))
    cfg_path = ROOT / "configs" / "survey-real.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["tool_stand"] = dict(cfg.get("tool_stand", {}), enabled=True, x=round(float(top[0]), 4), y=round(float(top[1]), 4), cube_top=round(float(top[2]), 4),
                             marker_yaw_deg=round(yaw, 1))
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(f"twin tool stand: {cfg['tool_stand']}", flush=True)
    print("saved scene_top.npz, tool_scene.json, tool_view_pose.json, socket_marker_reference.json, configs/survey-real.json (tool_stand)", flush=True)
    print("next: plan the pick-up at this place (python franka/22_tool_placement.py --plan)", flush=True)


if __name__ == "__main__":
    main()
