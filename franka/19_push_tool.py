"""Straight push of one block with the held tool, then return the tool to its socket. Stages, one command each:

    python franka/19_push_tool.py --stage plan        # compute the poses and the straight stroke; moves nothing
    python franka/19_push_tool.py --stage approach    # to 30 mm in front of the face (rod level, along the block axis)
    python franka/19_push_tool.py --stage check       # camera picture with the predicted tip / face centre drawn
    python franka/19_push_tool.py --stage push        # straight stroke, slow, force-limited, logged
    python franka/19_push_tool.py --stage retract     # straight back to the standoff
    python franka/19_push_tool.py --stage return      # carry the tool above the socket, descend, release, lift
    python franka/19_push_tool.py --stage reseat      # (after an aborted insertion) straight vertical descent into the socket, release, lift

The push is a Cartesian straight line along the block's axis with the rod level (IK at every millimetre, tight tolerance;
the plan reports the true deviation from the line). The tower pose is the reconstruction's. The tool is the 240 mm tool in
the fingers: a 32 mm handle at the TCP and a 15 mm rod along the hand's z axis.
"""

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "camera"))
sys.path.insert(0, str(ROOT / "scripts"))

from fr_jenga.dual import DT, Trajectory, DualArm
from fr_jenga.planner import plan_path_ompl
from fr_jenga.survey import SurveyConfig, _rotation_error
from fr_jenga.toolgrasp import load_scene, obstacle_boxes
from plan_tool_pick import build_world

IP = "172.16.0.2"
TIP = 0.1034 + 0.020 + 0.200  # flange to rod tip along the hand's z axis
STANDOFF = 0.030  # m, tip to face
PUSH = 0.025  # m beyond the face plane
STEP = 0.001
R_FH = np.array([[math.cos(math.radians(-45)), -math.sin(math.radians(-45)), 0], [math.sin(math.radians(-45)), math.cos(math.radians(-45)), 0], [0, 0, 1]])
OUT = ROOT / "results" / "push"


def face_geometry(state, marker):
    b = state["blocks"][str(marker // 2)]
    p = np.array(b["position_base_m"])
    yaw = math.radians(b["yaw_deg"])
    n = (1.0 if marker % 2 else -1.0) * np.array([math.cos(yaw), math.sin(yaw), 0.0])
    return p + n * 0.152 / 2, n, b


def hand_rotation(d, quarter):
    z = np.asarray(d, float)
    x = np.array([0.0, 0.0, 1.0])
    for _ in range(quarter):  # turn the hand about the rod axis by 90 degrees each
        x = np.cross(z, x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def camera_pose_for_tip(world, tip, R_WH):
    cam = world.config.camera
    R_WF = R_WH @ R_FH.T
    p_F = tip - TIP * R_WH[:, 2]
    base = np.asarray(world.config.scene.robot_base_position)
    return p_F + R_WF @ np.asarray(cam.mount_position) + base, R_WF @ cam.mount_rotation()


def precise_ik(world, position, rotation, q0, tol_p=2e-5, tol_r=2e-4, iters=200):
    """Damped least squares on the camera site (rigidly tied to the hand) down to a hundredth of a millimetre."""
    q = np.array(q0, float)
    lo, hi = world.lo + 0.05, world.hi - 0.05
    for _ in range(iters):
        world.data.qpos[world.qadr] = q
        mujoco.mj_kinematics(world.model, world.data)
        mujoco.mj_comPos(world.model, world.data)
        ep = position - world.data.site_xpos[world.site]
        er = _rotation_error(rotation, world.data.site_xmat[world.site].reshape(3, 3))
        if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
            return q
        mujoco.mj_jacSite(world.model, world.data, world._jacp, world._jacr, world.site)
        jac = np.vstack((world._jacp[:, world.dadr], world._jacr[:, world.dadr]))
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(6), np.r_[ep, er])
        q = np.clip(q + np.clip(dq, -0.1, 0.1), lo, hi)
    return None


def tip_pose(world, q):
    pos, rot = world.flange_pose(q)
    base = np.asarray(world.config.scene.robot_base_position)
    R_WH = rot @ R_FH
    return pos - base + TIP * R_WH[:, 2], R_WH


def speed_profile(length, v, accel=0.003):
    """s(t) at 1 kHz: linear ramps to the speed ``v`` and back to rest over ``length`` metres."""
    t_ramp = v / accel
    if length < v * t_ramp:  # short stroke: triangular
        t_ramp = math.sqrt(length / accel)
        v = accel * t_ramp
    total = (length - v * t_ramp) / v + 2 * t_ramp
    t = np.arange(0, total + DT, DT)
    s = np.where(t < t_ramp, 0.5 * accel * t ** 2,
                 np.where(t < total - t_ramp, 0.5 * accel * t_ramp ** 2 + v * (t - t_ramp),
                          length - 0.5 * accel * np.maximum(total - t, 0) ** 2))
    s[-1] = length
    return np.clip(s, 0, length)


def insert_straight(arm, world, pick, args):
    """Lower the held tool into its socket along the exact vertical pickup line (IK at every millimetre), slowly and
    force-limited, then open the fingers and lift off. The pick-up descent was a straight line in joint space, which is
    a few millimetres off vertical: fine around an open hand, too much for a socket."""
    centre = np.array(pick["cube_center_m"])
    R_WH = np.array(pick["hand_R"])
    cam = world.config.camera
    R_WF = R_WH @ R_FH.T
    base = np.asarray(world.config.scene.robot_base_position)

    def target(h):
        tcp = centre + np.array([0.0, 0.0, h])
        p_F = tcp - 0.1034 * R_WH[:, 2]
        return p_F + R_WF @ np.asarray(cam.mount_position) + base, R_WF @ cam.mount_rotation()

    heights = np.arange(0.040, -1e-9, -STEP)
    qs, q_prev = [], arm.q
    for h in heights:
        p, Rc = target(h)
        q = precise_ik(world, p, Rc, q_prev)
        if q is None or (qs and np.max(np.abs(q - qs[-1])) > 0.02):
            sys.exit(f"no clean vertical line at {1000 * h:.0f} mm above the seated pose")
        qs.append(q)
        q_prev = q
    qs = np.array(qs)
    print(f"vertical line: {len(qs)} mm, first pose {np.max(np.abs(qs[0] - arm.q)):.3f} rad from here")
    arm.speed = 0.05
    print(arm.run([arm.q, qs[0]], "align above the socket", validate=False))
    spline = CubicSpline(np.arange(len(qs)) * STEP, qs, axis=0)
    s_t = speed_profile((len(qs) - 1) * STEP, 0.003)
    traj = Trajectory(spline(s_t), [0, len(s_t) - 1])
    print(f"insert: {len(qs) - 1} mm at 3 mm/s, force limit 10 N")
    print(arm.run([], "insert the tool", force_limit=10.0, traj=traj, validate=False))
    arm.set_gripper(pick["opening"])
    print("released; gripper opening", round(1000 * arm.gripper_width, 1), "mm")
    print(arm.run([qs[-1], np.array(pick["q_pre"])], "lift off", validate=False))


def make_world(args, with_tool=True, target_block_free=False, clearance=0.025):
    base = SurveyConfig.from_dict(json.loads((ROOT / "configs" / "survey-real.json").read_text()))
    state = json.loads((ROOT / "results" / "scan-data-2" / "reconstruction" / "tower_state.json").read_text())
    meta = json.loads((ROOT / "results" / "tool-view" / "tool_scene.json").read_text())
    D = np.array(json.loads((ROOT / "camera" / "calibration" / "reconstruction_globals.json").read_text())["globals"]["hand_eye_matrix"])
    scene = load_scene(ROOT / "results" / "tool-view" / "scene_top.npz", D, meta["marker_mm"])
    scene.top_center = np.array(meta["top_center_base_m"])
    boxes, _ = obstacle_boxes(scene, tower_xy=state["tower"]["center_base_xy_m"])
    hand = replace(base.hand, tool=with_tool, gripper_width=0.040)
    world, _ = build_world(base, state, boxes, clearance, hand=hand)
    if target_block_free:
        name = state["blocks"][str(args.marker // 2)]["scene_block"]
        gid = world.model.geom(name + "_geom").id
        world.model.geom_contype[gid] = 0
        world.tower_geoms = [g for g in world.tower_geoms if g != gid]
    return world, state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=["plan", "approach", "check", "push", "retract", "return", "reseat"])
    parser.add_argument("--marker", type=int, default=91)
    parser.add_argument("--speed", type=float, default=0.1, help="joint speed fraction for the free-space moves")
    parser.add_argument("--push-speed", type=float, default=0.004, help="m/s along the stroke")
    parser.add_argument("--force-limit", type=float, default=12.0, help="N deviation of the force estimate that aborts the push")
    parser.add_argument("--push-mm", type=float, default=25.0)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    plan_file = OUT / f"{args.marker}_push_plan.npz"

    if args.stage == "plan":
        world, state = make_world(args, target_block_free=True, clearance=0.003)  # the rod threads a 31 mm gap: 8 mm each side
        face, n, block = face_geometry(state, args.marker)
        d = -n
        user = json.loads((OUT / f"{args.marker}_user_pose.json").read_text())
        q_user = np.array(user["q"])
        push = args.push_mm / 1000
        best = None
        for quarter in range(4):
            R = hand_rotation(d, quarter)
            q_prev, qs, ok = q_user, [], True
            s_values = np.arange(0.0, STANDOFF + push + 1e-9, STEP)
            for k, s in enumerate(s_values):
                tip = face + n * (STANDOFF - s)
                p, Rc = camera_pose_for_tip(world, tip, R)
                q = precise_ik(world, p, Rc, q_prev)
                if q is None and k == 0:  # the first pose may need a few random starts
                    rng = np.random.default_rng(quarter)
                    for _ in range(40):
                        q = precise_ik(world, p, Rc, q_user + rng.normal(0, 0.3, 7))
                        if q is not None:
                            break
                if q is None or (qs and np.max(np.abs(q - qs[-1])) > 0.02):
                    ok = False
                    break
                qs.append(q)
                q_prev = q
            if not ok:
                print(f"hand turned {90 * quarter:3d} deg about the rod: no clean straight stroke")
                continue
            qs = np.array(qs)
            bad = next((i for i in range(0, len(qs), 5) if world.collisions(qs[i])), None)
            if bad is not None:
                print(f"hand turned {90 * quarter:3d} deg about the rod: collision at s = {1000 * s_values[bad]:.0f} mm: {world.collisions(qs[bad])[0]}")
                continue
            dist = float(np.max(np.abs(qs[0] - q_user)))
            print(f"hand turned {90 * quarter:3d} deg about the rod: straight stroke OK, joint distance from your pose {dist:.2f} rad")
            if best is None or dist < best[0]:
                best = (dist, quarter, qs, s_values)
        if best is None:
            sys.exit("no collision-free straight stroke found")
        _, quarter, qs, s_values = best
        # straightness: tip deviation from the ideal line and rod direction error along the stroke
        dev, ang = [], []
        for q, s in zip(qs, s_values):
            tip, R_WH = tip_pose(world, q)
            ideal = face + n * (STANDOFF - s)
            dev.append(np.linalg.norm(tip - ideal))
            ang.append(math.degrees(math.acos(np.clip(R_WH[:, 2] @ d, -1, 1))))
        print(f"chosen: hand turned {90 * quarter} deg; straightness: max tip deviation from the line {1000 * max(dev):.3f} mm, max rod direction error {max(ang):.4f} deg")
        print(f"standoff tip at {np.round(1000 * (face + n * STANDOFF), 1).tolist()} mm; stroke {1000 * (STANDOFF + push):.0f} mm "
              f"({1000 * STANDOFF:.0f} to the face plane + {args.push_mm:.0f} beyond); standoff q {np.round(qs[0], 3).tolist()}")
        np.savez(plan_file, qs=qs, s=s_values, face=face, n=n, quarter=quarter, standoff=STANDOFF, push=push)
        return

    plan = np.load(plan_file)
    qs, face, n = plan["qs"], plan["face"], plan["n"]
    pick = json.loads((ROOT / "results" / "tool-view" / "pickup_pose_socket.json").read_text())
    world, state = make_world(args, with_tool=True)
    arm = DualArm(world, ip=IP, viewer=False, speed=args.speed)
    try:
        q = arm.q
        print("current q", np.round(q, 3).tolist(), "| gripper width", round(1000 * arm.gripper_width, 1), "mm")
        if args.stage == "approach":
            path = plan_path_ompl(world, q, qs[0], timeout=30, seed=11)
            if path is None:
                sys.exit("no collision-free path to the standoff pose")
            print(f"to the standoff pose: {len(path) - 1} segment(s), max joint move {max(float(np.max(np.abs(b - a))) for a, b in zip(path, path[1:])):.2f} rad")
            print(arm.run(path, "approach"))
        elif args.stage == "check":
            import cv2
            from hardware import D405

            he = json.loads((ROOT / "camera" / "calibration" / "handeye.json").read_text())
            D = np.array(json.loads((ROOT / "camera" / "calibration" / "reconstruction_globals.json").read_text())["globals"]["hand_eye_matrix"])
            pos, rot = world.flange_pose(q)
            T_bf = np.eye(4)
            T_bf[:3, :3], T_bf[:3, 3] = rot, pos - np.asarray(world.config.scene.robot_base_position)
            T_bc = T_bf @ np.array(he["T_flange_cam"]) @ D
            cam = D405()
            for _ in range(5):
                frame = cam.read()
            cam.close()
            tip, R_WH = tip_pose(world, q)
            T_cb = np.linalg.inv(T_bc)
            for name, pt, col in (("predicted tip", tip, (255, 255, 0)), ("face centre", face, (0, 0, 255))):
                pc = T_cb[:3, :3] @ pt + T_cb[:3, 3]
                uv = cv2.projectPoints(pc.reshape(1, 1, 3), np.zeros(3), np.zeros(3), cam.K, cam.dist)[0].ravel()
                cv2.drawMarker(frame, (int(uv[0]), int(uv[1])), col, cv2.MARKER_CROSS, 40, 3, cv2.LINE_AA)
                cv2.putText(frame, name, (int(uv[0]) + 12, int(uv[1]) - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
                print(name, "at pixel", np.round(uv).astype(int).tolist())
            cv2.imwrite(str(OUT / f"{args.marker}_standoff_check.png"), frame)
            print("saved", OUT / f"{args.marker}_standoff_check.png")
        elif args.stage in ("push", "retract"):
            if args.stage == "push":
                samples, v, label = qs, args.push_speed, "push"
                if np.max(np.abs(q - qs[0])) > 0.01:
                    sys.exit("the arm is not at the standoff pose")
                length_idx = int(round((plan["standoff"] + args.push_mm / 1000) / STEP))
                samples = qs[:length_idx + 1]
            else:
                length_idx = int(round((plan["standoff"] + plan["push"]) / STEP))
                j = int(np.argmin([np.max(np.abs(q - x)) for x in qs]))
                if np.max(np.abs(q - qs[j])) > 0.01:
                    sys.exit("the arm is not on the stroke")
                samples, v, label = qs[:j + 1][::-1], args.push_speed * 2, "retract"
            s_nodes = np.arange(len(samples)) * STEP
            spline = CubicSpline(s_nodes, samples, axis=0)
            s_t = speed_profile(s_nodes[-1], v)
            traj = Trajectory(spline(s_t), [0, len(s_t) - 1])
            print(f"{label}: {1000 * s_nodes[-1]:.0f} mm at {1000 * v:.0f} mm/s, {len(s_t) * DT:.0f} s, force limit {args.force_limit:.0f} N")
            log = []

            def tick(qc, err):
                log.append((time.perf_counter(), *qc, err, *(arm.shared[15:21] if hasattr(arm, 'shared') else [0] * 6)))

            result = None
            try:
                result = arm.run([], label, tower=True, on_tick=tick, force_limit=args.force_limit, traj=traj, validate=False)
            finally:
                stamp = time.strftime("%H%M%S")
                with open(OUT / f"{args.marker}_{label}_{stamp}.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["t", *[f"q{i + 1}" for i in range(7)], "tracking_err", "Fx", "Fy", "Fz", "Mx", "My", "Mz"])
                    w.writerows(log)
                print("log saved to", OUT / f"{args.marker}_{label}_{stamp}.csv")
            print(result)
            if args.stage == "push":
                arm.hold(1.0)
        elif args.stage == "reseat":
            insert_straight(arm, world, pick, args)
        elif args.stage == "return":
            q_pre, q_grasp = np.array(pick["q_pre"]), np.array(pick["q_grasp"])
            path = plan_path_ompl(world, q, q_pre, timeout=30, seed=12)
            if path is None:
                sys.exit("no collision-free path to the pre-grasp pose above the socket")
            print(f"to above the socket: {len(path) - 1} segment(s), max joint move {max(float(np.max(np.abs(b - a))) for a, b in zip(path, path[1:])):.2f} rad")
            print(arm.run(path, "to above the socket"))
            insert_straight(arm, world, pick, args)
    finally:
        arm.close()


if __name__ == "__main__":
    main()
