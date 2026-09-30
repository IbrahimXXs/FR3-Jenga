"""franky, velocity motion generators: joint 7 at 0.05 rad/s, then the tool at 1 cm/s.

Modes: motion generator (joint velocity) and (Cartesian velocity).
Velocity targets ramp within the dynamics limits and are held for `duration`.
Both moves are finished by an absolute move back, so the pose returns exactly.
"""

import franky
import numpy as np

from franka_common import confirm, make_parser


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--seconds", type=int, default=1, help="hold time of each velocity [s]")
    parser.add_argument("--speed", type=float, default=0.05, help="relative dynamics factor (0, 1]")
    args = parser.parse_args()
    if args.seconds > 3:
        parser.error("--seconds above 3 refused for the tiny-motion examples")

    robot = franky.Robot(args.ip, realtime_config=franky.RealtimeConfig.Ignore)
    robot.relative_dynamics_factor = args.speed
    robot.recover_from_errors()

    q0 = np.array(robot.current_joint_positions)
    start = robot.current_cartesian_state.pose.end_effector_pose
    hold = franky.Duration(1000 * args.seconds)
    confirm(f"Joint 7 at +0.05 rad/s for {args.seconds} s, then tool +z at 0.01 m/s for {args.seconds} s, then back to the start pose.", args.yes)

    try:
        robot.move(franky.JointVelocityMotion(np.array([0, 0, 0, 0, 0, 0, 0.05]), hold))
        robot.move(franky.JointMotion(franky.JointState(q0)))
        robot.move(franky.CartesianVelocityMotion(franky.RobotVelocity(franky.Twist([0.0, 0.0, 0.01], [0.0, 0.0, 0.0])), hold))
        robot.move(franky.CartesianMotion(franky.RobotPose(start), franky.ReferenceType.Absolute))
    except franky.ControlException as exc:
        print("Motion aborted:", exc)
        robot.recover_from_errors()


if __name__ == "__main__":
    main()
