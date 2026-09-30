"""franky, Cartesian-pose motion generator: move the end effector 2 cm up and back.

Mode: motion generator (Cartesian pose), internal controller = joint impedance.
Targets are absolute poses in the robot base frame (x forward, z up); orientation is held.
"""

import franky
import numpy as np

from franka_common import check_cartesian_delta, confirm, make_parser


def pose_with_offset(pose: franky.Affine, offset) -> franky.RobotPose:
    return franky.RobotPose(franky.Affine(pose.translation + np.asarray(offset, float), pose.quaternion))


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--offset", type=float, nargs=3, default=[0.0, 0.0, 0.02], metavar=("DX", "DY", "DZ"), help="base-frame offset [m]")
    parser.add_argument("--speed", type=float, default=0.05, help="relative dynamics factor (0, 1]")
    args = parser.parse_args()
    try:
        check_cartesian_delta(args.offset)
    except ValueError as exc:
        parser.error(str(exc))

    robot = franky.Robot(args.ip, realtime_config=franky.RealtimeConfig.Ignore)
    robot.relative_dynamics_factor = args.speed
    robot.recover_from_errors()

    start = robot.current_cartesian_state.pose.end_effector_pose
    confirm(f"End effector at {np.round(start.translation, 3)} m: offset {args.offset} m and back, speed factor {args.speed}.", args.yes)

    try:
        robot.move(franky.CartesianMotion(pose_with_offset(start, args.offset), franky.ReferenceType.Absolute))
        robot.move(franky.CartesianMotion(pose_with_offset(start, [0, 0, 0]), franky.ReferenceType.Absolute))
    except franky.ControlException as exc:
        print("Motion aborted:", exc)
        robot.recover_from_errors()
    end = robot.current_cartesian_state.pose.end_effector_pose
    print("return error [mm]:", np.round(1000 * (end.translation - start.translation), 2))


if __name__ == "__main__":
    main()
