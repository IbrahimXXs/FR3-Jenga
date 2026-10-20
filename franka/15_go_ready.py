"""Move the real FR3 (and the twin) to the standard Franka "ready" rest pose, avoiding the standing tower.

    python franka/15_go_ready.py --ip 172.16.0.2              # plan only, nothing moves
    python franka/15_go_ready.py --ip 172.16.0.2 --go         # move, low speed

The tower is taken from a reconstruction (tower_state.json: centre, yaw, layer pitch) so the clearance is checked
against where it really stands; the model uses 40 mm clearance for this move. Same executor and safety as 11/12/13.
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

from fr_jenga.dual import DualArm, build_trajectory
from fr_jenga.planner import plan_path_ompl
from fr_jenga.survey import SurveyConfig, SurveyWorld

READY = np.array([0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4])  # libfranka's ready pose


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", required=True)
    parser.add_argument("--go", action="store_true")
    parser.add_argument("--speed", type=float, default=0.1)
    parser.add_argument("--clearance", type=float, default=0.04)
    parser.add_argument("--tower-state", default=str(ROOT / "results" / "scan-data-2" / "reconstruction" / "tower_state.json"))
    parser.add_argument("--config", default=str(ROOT / "configs" / "survey-real.json"))
    args = parser.parse_args()

    config = SurveyConfig.from_dict(json.loads(Path(args.config).read_text()))
    state = json.loads(Path(args.tower_state).read_text())
    cx, cy = state["tower"]["center_base_xy_m"]
    pitch = state["tower"]["layer_height_m"]
    base = config.scene.robot_base_position
    scene = replace(config.scene, robot_base_position=(-cx, -cy, base[2]), tower_xy=(0.0, 0.0),
                    tower_yaw=math.radians(state["tower"]["yaw_deg"]),
                    block_dimensions=(config.scene.block_dimensions[0], config.scene.block_dimensions[1], pitch))
    config = replace(config, scene=scene, planning=replace(config.planning, clearance=args.clearance))
    world = SurveyWorld(config, Path(tempfile.mkdtemp()))
    print(f"tower in the model: centre ({cx:.3f}, {cy:.3f}) m from the base, yaw {state['tower']['yaw_deg']:.1f} deg, {18 * pitch * 1000:.0f} mm tall")
    if world.collisions(READY):
        sys.exit(f"the ready pose itself is not clear in the model: {world.collisions(READY)[:3]}")
    arm = DualArm(world, ip=args.ip, viewer=False, speed=args.speed)
    q_now = arm.q
    print("current q =", np.round(q_now, 3).tolist())
    if world.collisions(q_now):
        sys.exit(f"the current pose has less than {args.clearance * 1000:.0f} mm clearance in the model: {world.collisions(q_now)[:3]}")
    path = plan_path_ompl(world, q_now, READY, timeout=15, seed=7)
    if path is None:
        sys.exit("no collision-free path to the ready pose")
    traj = build_trajectory(path, args.speed)
    print(f"path: {len(path) - 1} segment(s), max joint move {max(float(np.max(np.abs(b - a))) for a, b in zip(path, path[1:])):.2f} rad, "
          f"{traj.duration:.1f} s at speed {args.speed}; minimum clearance checked {args.clearance * 1000:.0f} mm")
    if not args.go:
        print("plan only (add --go to move)")
        arm.close()
        return
    stats = arm.run(path, "go to ready pose", tower=True)
    print(f"done in {stats['wall_s']:.1f} s, max tracking error {stats['max_tracking_error_rad']:.4f} rad")
    arm.close()


if __name__ == "__main__":
    main()
