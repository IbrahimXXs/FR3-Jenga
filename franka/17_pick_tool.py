"""Pick up the upright tool in stages (plan from scripts/plan_tool_pick.py). Each stage moves the real robot and the twin.

    python franka/17_pick_tool.py --stage pre       # to the pre-grasp pose above the cube (hand open), then re-detect the marker
    python franka/17_pick_tool.py --stage descend   # straight down to the grasp pose (slow)
    python franka/17_pick_tool.py --stage grasp     # close on the 40 mm cube, check the width
    python franka/17_pick_tool.py --stage lift      # straight up to the pre-grasp height, check the hold

Run them one after another and look at the robot between stages. Safety as in 11-15: low speed, collision-checked
paths (tower, table, height-map obstacles), abort on tracking error; keep the user stop in hand.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "camera"))
sys.path.insert(0, str(ROOT / "scripts"))

from fr_jenga.dual import DualArm
from fr_jenga.planner import plan_path_ompl
from fr_jenga.reconstruct_sim import flange_T_base
from fr_jenga.survey import SurveyConfig
from fr_jenga.toolgrasp import CUBE, load_scene, obstacle_boxes
from plan_tool_pick import build_world

IP = "172.16.0.2"


def detect_cube_top(world, q, marker_mm):
    """Marker plane centre (base frame, raw hand-eye) from the live camera: stereo depth inside the marker quad."""
    from hardware import D405

    he = json.loads((ROOT / "camera" / "calibration" / "handeye.json").read_text())
    T_bc = flange_T_base(world, q) @ np.array(he["T_flange_cam"])
    cam = D405(depth=True)
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250), p)
    centres, last = [], None
    try:
        for _ in range(30):
            color, dep = cam.read_rgbd()
            corners, ids, _ = det.detectMarkers(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY))
            if ids is None or 200 not in ids.ravel():
                continue
            quad = corners[list(ids.ravel()).index(200)].reshape(4, 2)
            m = np.zeros(dep.shape, np.uint8)
            cv2.fillConvexPoly(m, quad.astype(np.int32), 1)
            m = cv2.erode(m, np.ones((5, 5), np.uint8))
            v, u = np.nonzero((m > 0) & (dep > 0.05))
            if len(v) < 50:
                continue
            z = dep[v, u]
            X = np.column_stack([(u - cam.K[0, 2]) / cam.K[0, 0] * z, (v - cam.K[1, 2]) / cam.K[1, 1] * z, z]).mean(axis=0)
            centres.append(T_bc[:3, :3] @ X + T_bc[:3, 3])
            last = color
    finally:
        cam.close()
    if len(centres) < 5:
        return None, last
    return np.median(centres, axis=0), last


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=["pre", "descend", "grasp", "lift"])
    parser.add_argument("--speed", type=float, default=0.1)
    parser.add_argument("--force", type=float, default=20.0, help="grasp force [N]")
    parser.add_argument("--plan", default=str(ROOT / "results" / "tool-view" / "pick_plan.json"))
    args = parser.parse_args()

    plan = json.loads(Path(args.plan).read_text())
    meta = json.loads((ROOT / "results" / "tool-view" / "tool_scene.json").read_text())
    base = SurveyConfig.from_dict(json.loads((ROOT / "configs" / "survey-real.json").read_text()))
    state = json.loads((ROOT / "results" / "scan-data-2" / "reconstruction" / "tower_state.json").read_text())
    D = np.array(json.loads((ROOT / "camera" / "calibration" / "reconstruction_globals.json").read_text())["globals"]["hand_eye_matrix"])
    scene = load_scene(ROOT / "results" / "tool-view" / "scene_top.npz", D, meta["marker_mm"])
    scene.top_center = np.array(meta["top_center_base_m"])
    boxes, _ = obstacle_boxes(scene, tower_xy=state["tower"]["center_base_xy_m"])
    world, _ = build_world(base, state, boxes, 0.03)
    q_pre, q_grasp, opening = np.array(plan["q_pre"]), np.array(plan["q_grasp"]), plan["opening"]
    world.set_gripper(0.08 if args.stage == "pre" else opening)  # the approach is planned with the fingers fully open
    # the twin now has the tool standing in its socket: an obstacle for the approach, but the open fingers must straddle it later
    world.set_tool_state("standing", collide_standing=(args.stage == "pre"))
    arm = DualArm(world, ip=IP, viewer=False, speed=args.speed)
    try:
        q = arm.q
        print("current q", np.round(q, 3).tolist(), "| gripper width", None if arm.gripper_width is None else round(1000 * arm.gripper_width, 1), "mm")
        if args.stage == "pre":
            path = plan_path_ompl(world, q, q_pre, timeout=20, seed=3)
            if path is None:
                sys.exit("no collision-free path to the pre-grasp pose")
            print(f"to the pre-grasp pose: {len(path) - 1} segment(s), max joint move {max(float(np.max(np.abs(b - a))) for a, b in zip(path, path[1:])):.2f} rad")
            print(arm.run(path, "to pre-grasp"))
            arm.set_gripper(opening)  # above the cube: narrow the fingers to the planned opening (real hand and twin)
            top, img = detect_cube_top(world, arm.q, meta["marker_mm"])
            if top is None:
                sys.exit("PRE-GRASP REACHED but the marker was not seen from here: check before descending")
            planned = np.array(meta["top_center_base_m"])
            d = 1000 * (top - planned)
            print(f"cube top seen from the pre-grasp pose: {np.round(1000 * top, 1).tolist()} mm; planned {np.round(1000 * planned, 1).tolist()} mm; difference {np.round(d, 1).tolist()} mm")
            cv2.imwrite(str(ROOT / "results" / "tool-view" / "pre_grasp_view.png"), img)
            if np.linalg.norm(d[:2]) > 10 or abs(d[2]) > 10:
                print("WARNING: more than 10 mm from the plan; do not descend without re-planning")
        elif args.stage == "descend":
            if np.max(np.abs(q - q_pre)) > 0.02:
                sys.exit("the arm is not at the pre-grasp pose")
            print(arm.run([q_pre, q_grasp], "descend to the grasp pose", tower=True))
        elif args.stage == "grasp":
            if np.max(np.abs(q - q_grasp)) > 0.02:
                sys.exit("the arm is not at the grasp pose")
            res = arm.grasp(CUBE, speed=0.03, force=args.force, eps_inner=0.02, eps_outer=0.02)
            print("grasp:", res)
            if not res["success"] or abs(res["width"] - CUBE) > 0.01:
                print("WARNING: the grasp did not close on a 40 mm object")
        elif args.stage == "lift":
            if np.max(np.abs(q - q_grasp)) > 0.02:
                sys.exit("the arm is not at the grasp pose")
            print(arm.run([q_grasp, q_pre], "lift", tower=True))
            print("gripper width after the lift:", None if arm.gripper_width is None else round(1000 * arm.gripper_width, 1), "mm")
    finally:
        arm.close()


if __name__ == "__main__":
    main()
