"""Plan picking up the upright tool: pre-grasp above the cube, vertical descent, grasp, lift. Plans only, moves nothing.

    python scripts/plan_tool_pick.py --ip 172.16.0.2        # reads the robot pose for the start

Obstacles: the reconstructed tower, the table, and a height map of the surroundings from the top-down depth capture
(results/tool-view/scene_top.npz). The hand (Franka Hand mesh), camera and arm are the collision model; the tool cube
may only be approached by the fingers within 6 mm. All four (closing axis, camera side) grasps and two finger openings
are tried; the best valid one (smallest joint motion, largest clearance) is saved to results/tool-view/pick_plan.json.
"""

import argparse
import json
import math
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "camera"))

from fr_jenga.planner import plan_path_ompl
from fr_jenga.survey import SurveyConfig, SurveyWorld
from fr_jenga.toolgrasp import CUBE_HALF, ToolScene, camera_target_for_tcp, hand_rotation, load_scene, obstacle_boxes

PRE_HEIGHT = 0.12  # m above the grasp pose


def build_world(base: SurveyConfig, state: dict, boxes, clearance: float, tool_boxes=(), hand=None, marker_ids=None):
    cx, cy = state["tower"]["center_base_xy_m"]
    b = base.scene.robot_base_position
    n_layers = max(18, 1 + max((b["layer"] for b in state["blocks"].values()), default=17))  # blocks stacked on top add layers
    scene = replace(base.scene, robot_base_position=(-cx, -cy, b[2]), tower_xy=(0.0, 0.0), tower_yaw=math.radians(state["tower"]["yaw_deg"]),
                    block_dimensions=(base.scene.block_dimensions[0], base.scene.block_dimensions[1], state["tower"]["layer_height_m"]), tower_layers=n_layers, tower_base=float(state["tower"].get("riser_m", 0.0)),
                    # blocks that are no longer in the tower (extracted) leave their slot empty in the planning world
                    absent_blocks=tuple(sorted({f"block_{l:02d}_{k}" for l in range(n_layers) for k in range(3)} - {b["scene_block"] for b in state["blocks"].values()})))
    # (2026-11-13) blocks stacked on top by the robot (above the original 18 levels) can sit centimetres off their nominal slot (marker 63
    # was set down 35 mm from marker 83 in layer 19): the planning worlds put them where the scan saw them (xy and yaw; the height stays
    # the nominal stacking). The original tower keeps the nominal layout.
    from fr_jenga.reconstruct import wrap_pi
    from fr_jenga.scene import _blocks, _yaw_rotation

    # (17:20) and so are blocks of the original tower that moved clearly (more than 8 mm or 4 deg from their slot): a block pushed out,
    # a neighbour dragged with it (markers 76/77 turned 30 deg by marker 71's push). Smaller deviations stay nominal (scan noise, build tolerance).
    nominal = {nb["name"]: nb for nb in _blocks(scene)}
    R = _yaw_rotation(scene.tower_yaw)
    measured = dict(scene.measured_blocks)
    for s in state["blocks"].values():
        nb = nominal.get(s["scene_block"])
        if nb is None:
            continue
        world_xy = np.array([s["position_base_m"][0] - cx, s["position_base_m"][1] - cy, 0.0])
        nominal_xy = np.array([nb["position"][0], nb["position"][1], 0.0])
        off = R.T @ (world_xy - nominal_xy) + np.asarray(nb["position_offset"], float)
        delta = wrap_pi(math.radians(s["yaw_deg"]) - (scene.tower_yaw + (s["layer"] % 2) * math.pi / 2))
        if abs(delta) > math.pi / 2:
            delta = wrap_pi(delta + math.pi)
        moved = float(np.linalg.norm(world_xy - nominal_xy)) > 0.008 or abs(delta) > math.radians(4.0)
        if s["layer"] >= 18 or moved:
            measured[s["scene_block"]] = {**measured.get(s["scene_block"], {}), "position_offset": off.tolist(), "yaw_offset": float(delta)}
    scene = replace(scene, measured_blocks=measured)
    # keep-out boxes are given in the robot base frame, so re-express them relative to the (moved) base position
    planning = replace(base.planning, clearance=clearance, keep_out=tuple(tuple(map(float, bx)) for bx in (*boxes, *tool_boxes)))
    world = SurveyWorld(replace(base, scene=scene, planning=planning, hand=hand if hand is not None else base.hand), Path(tempfile.mkdtemp()), marker_ids=marker_ids)
    return world, np.array([cx, cy])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip")
    parser.add_argument("--scene", default=str(ROOT / "results" / "tool-view" / "tool_scene.json"))
    parser.add_argument("--clearance", type=float, default=0.03)
    parser.add_argument("--rod-radius", type=float, default=0.012, help="assumed rod radius for the collision model (m)")
    args = parser.parse_args()

    meta = json.loads(Path(args.scene).read_text())
    D = np.array(json.loads((ROOT / "camera" / "calibration" / "reconstruction_globals.json").read_text())["globals"]["hand_eye_matrix"])
    scene = load_scene(ROOT / "results" / "tool-view" / "scene_top.npz", D, meta["marker_mm"])
    scene.top_center = np.array(meta["top_center_base_m"])
    c = scene.cube_center
    print(f"cube centre {np.round(1000 * c, 1).tolist()} mm, marker x axis {np.round(scene.axes[0], 3).tolist()}, y axis {np.round(scene.axes[1], 3).tolist()}")

    base = SurveyConfig.from_dict(json.loads((ROOT / "configs" / "survey-real.json").read_text()))
    state = json.loads((ROOT / "results" / "scan-data-2" / "reconstruction" / "tower_state.json").read_text())
    tower_xy = state["tower"]["center_base_xy_m"]
    boxes, H = obstacle_boxes(scene, tower_xy=tower_xy)
    tall = [b for b in boxes if 2 * b[5] > 0.12]
    print(f"{len(boxes)} obstacle boxes from the height map ({len(tall)} taller than 120 mm); tallest {1000 * max(2 * b[5] for b in boxes):.0f} mm")
    # the tool: cube and rod (the rod is the part the camera cannot see: assume a column under the cube down to the table)
    tool = [(c[0], c[1], c[2], CUBE_HALF, CUBE_HALF, CUBE_HALF),
            (c[0], c[1], (c[2] - CUBE_HALF) / 2, args.rod_radius, args.rod_radius, (c[2] - CUBE_HALF) / 2)]
    W1, _ = build_world(base, state, boxes, args.clearance)
    W2, _ = build_world(base, state, boxes, 0.006, tool)
    cam = W1.config.camera
    mount_p, mount_R = np.asarray(cam.mount_position), cam.mount_rotation()

    if args.ip:
        from fr_jenga.dual import DualArm

        arm = DualArm(W1, ip=args.ip, viewer=False)
        q_now = arm.q
        arm.close()
    else:
        q_now = np.array(json.loads((ROOT / "results" / "tool-view" / "last_view.json").read_text())["q"])
    print("start q", np.round(q_now, 3).tolist())
    rng = np.random.default_rng(0)

    results = []
    for axis_idx, axis_name in ((0, "marker x"), (1, "marker y")):
        for side in (+1, -1):
            R = hand_rotation(scene.axes[axis_idx], side)
            for opening in (0.080, 0.065):
                W1.set_gripper(opening)
                W2.set_gripper(opening)
                label = f"close along {axis_name}, camera side {'+' if side > 0 else '-'}, opening {1000 * opening:.0f} mm"
                sols = {}
                for name, tcp in (("grasp", c), ("pre", c + np.array([0, 0, PRE_HEIGHT]))):
                    p, Rc = camera_target_for_tcp(tcp, R, mount_p, mount_R)
                    p_world = p + np.asarray(W1.config.scene.robot_base_position)
                    starts = [q_now, *(q_now + rng.normal(0, 0.35, 7) for _ in range(30))]
                    cand = [q for q in (W1.solve_ik(p_world, Rc, [s0]) for s0 in starts) if q is not None]
                    sols[name] = min(cand, key=lambda q: float(np.max(np.abs(q - q_now)))) if cand else None
                if sols["grasp"] is None or sols["pre"] is None:
                    results.append((label, "no IK", None))
                    continue
                qg, qp = sols["grasp"], sols["pre"]
                if np.max(np.abs(qg - qp)) > 0.6:
                    results.append((label, "pre/grasp IK on different branches", None))
                    continue
                bad = W2.collisions(qg)
                if bad:
                    results.append((label, f"hand vs tool/obstacle at the grasp: {bad[0]}", None))
                    continue
                steps = max(2, int(np.max(np.abs(qg - qp)) / 0.004))
                descent_bad = next((W2.collisions(qp + (qg - qp) * s) for s in np.linspace(0, 1, steps) if W2.collisions(qp + (qg - qp) * s)), None)
                if descent_bad:
                    results.append((label, f"descent: {descent_bad[0]}", None))
                    continue
                results.append((label, "ok", (qp, qg, opening, R)))
    for label, status, _ in results:
        print(f"  {label:<62} {status}")
    ok = [r for r in results if r[2] is not None]
    if not ok:
        sys.exit("no valid grasp found")
    label, _, (qp, qg, opening, R) = min(ok, key=lambda r: float(np.max(np.abs(r[2][1] - q_now))))
    print("chosen:", label)
    W1.set_gripper(opening)
    path = plan_path_ompl(W1, q_now, qp, timeout=20, seed=3)
    if path is None:
        sys.exit("no collision-free path from the current pose to the pre-grasp pose")
    print(f"path to pre-grasp: {len(path) - 1} segment(s), max joint move {max(float(np.max(np.abs(b - a))) for a, b in zip(path, path[1:])):.2f} rad")
    out = ROOT / "results" / "tool-view" / "pick_plan.json"
    out.write_text(json.dumps(dict(label=label, opening=opening, cube_center_m=c.tolist(), q_start=q_now.tolist(), path_to_pre=[p.tolist() for p in path],
                                   q_pre=qp.tolist(), q_grasp=qg.tolist(), hand_R=R.tolist(), obstacle_boxes=len(boxes)), indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
