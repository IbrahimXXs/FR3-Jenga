"""Move the wrist camera to a pose given in the robot base frame (twin and real robot, same command).

    python franka/12_goto_camera_pose.py --x 0.30 --y -0.25 --height 0.45              # plan only
    python franka/12_goto_camera_pose.py --x 0.30 --y -0.25 --height 0.45 --ip 172.16.0.2 --go

The camera looks straight down by default (--tilt 0); --tilt tilts it forward (away from the robot) in degrees,
--roll turns it about the optical axis. x ahead of the base, y to its left, height above the table, all in metres.
The tower is assumed standing (use --no-tower only if it is not on the table). Joint solution: IK for the camera
frame, checked against the table, hand, camera and tower; path: OMPL RRTConnect; executed by dual.DualArm at low
speed with the user-stop in your hand.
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
from fr_jenga.survey import SurveyConfig, SurveyWorld, _rot_x, _rot_z


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--x", type=float, required=True)
    parser.add_argument("--y", type=float, required=True)
    parser.add_argument("--height", type=float, required=True, help="camera height above the table [m]")
    parser.add_argument("--tilt", type=float, default=0.0, help="degrees from straight down toward +x (away from the robot)")
    parser.add_argument("--roll", type=float, default=0.0, help="degrees about the optical axis")
    parser.add_argument("--config", default=str(ROOT / "configs" / "survey-real.json"))
    parser.add_argument("--tower-state", help="tower_state.json: use the reconstructed tower pose instead of the nominal tape mark")
    parser.add_argument("--ip")
    parser.add_argument("--go", action="store_true", help="actually move (needs --ip)")
    parser.add_argument("--no-tower", action="store_true")
    parser.add_argument("--speed", type=float, default=0.1)
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()

    config = SurveyConfig.from_dict(json.loads(Path(args.config).read_text()))
    if args.tower_state:
        state = json.loads(Path(args.tower_state).read_text())
        cx, cy = state["tower"]["center_base_xy_m"]
        base = config.scene.robot_base_position
        config = replace(config, scene=replace(config.scene, robot_base_position=(-cx, -cy, base[2]), tower_xy=(0.0, 0.0),
                                               tower_yaw=math.radians(state["tower"]["yaw_deg"]),
                                               block_dimensions=(config.scene.block_dimensions[0], config.scene.block_dimensions[1], state["tower"]["layer_height_m"])),
                         planning=replace(config.planning, clearance=max(config.planning.clearance, 0.04)))
    world = SurveyWorld(config, Path(tempfile.mkdtemp()))
    arm = DualArm(world, ip=args.ip, viewer=False, speed=args.speed)
    q_now = arm.q if arm.q is not None else np.array([0.298, 1.017, 0.17, -1.057, -0.997, 1.503, -0.112])
    world.set_tower_collidable(not args.no_tower)
    if world.collisions(q_now):
        sys.exit(f"current pose collides in the model: {world.collisions(q_now)[:3]}")

    base = np.asarray(config.scene.robot_base_position)
    base = np.asarray(world.config.scene.robot_base_position)
    position = base + np.array([args.x, args.y, args.height])  # table top is at the base height
    # Camera frame (OpenCV): z forward = straight down tilted toward +x, image up = +x for tilt 0.
    forward = np.array([math.sin(math.radians(args.tilt)), 0.0, -math.cos(math.radians(args.tilt))])
    down_img = np.array([-math.cos(math.radians(args.tilt)), 0.0, -math.sin(math.radians(args.tilt))])
    right = np.cross(down_img, forward)
    rotation = np.column_stack([right, down_img, forward]) @ _rot_z(math.radians(args.roll))
    rng = np.random.default_rng(0)
    starts = [q_now, *(q_now + rng.normal(0, 0.3, 7) for _ in range(40))]
    solutions = [q for q in (world.solve_ik(position, rotation, [s0]) for s0 in starts) if q is not None]
    if not solutions:
        sys.exit("no collision-free joint solution for that camera pose; try another position, height or tilt")
    q_goal = min(solutions, key=lambda q: float(np.max(np.abs(q - q_now))))  # the arm configuration nearest the current one
    cam_p, _ = world.camera_pose(q_goal)
    print(f"goal q = {np.round(q_goal, 3).tolist()}  camera at base-frame {np.round(cam_p - base, 3).tolist()}")
    path = plan_path_ompl(world, q_now, q_goal, timeout=10, seed=5)
    if path is None:
        sys.exit("no collision-free path found")
    traj = build_trajectory(path, args.speed)
    print(f"path: {len(path) - 1} segment(s), max joint move {max(float(np.max(np.abs(b - a))) for a, b in zip(path, path[1:])):.2f} rad, "
          f"{traj.duration:.1f} s at speed {args.speed}")
    if not (args.go and args.ip):
        print("plan only (add --ip and --go to move)")
        return
    print("moving the real robot and the twin together...")
    stats = arm.run(path, "goto camera pose", tower=not args.no_tower)
    print(f"done in {stats['wall_s']:.1f} s, max tracking error {stats['max_tracking_error_rad']:.4f} rad")
    arm.close()


if __name__ == "__main__":
    main()
