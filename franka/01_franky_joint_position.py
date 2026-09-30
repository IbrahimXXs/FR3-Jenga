"""franky, joint-position motion generator: rotate the last joint 0.1 rad and back.

Mode: motion generator (joint position), internal controller = joint impedance.
Only joint 7 (the flange) turns, so the arm barely changes shape.
"""

import franky
import numpy as np

from franka_common import check_joint_target, confirm, make_parser


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--delta", type=float, default=0.1, help="joint-7 offset [rad]")
    parser.add_argument("--speed", type=float, default=0.05, help="relative dynamics factor (0, 1]")
    args = parser.parse_args()

    robot = franky.Robot(args.ip, realtime_config=franky.RealtimeConfig.Ignore)
    robot.relative_dynamics_factor = args.speed  # scales max velocity/acceleration/jerk
    robot.recover_from_errors()

    q0 = np.array(robot.current_joint_positions)
    q1 = q0.copy()
    q1[6] += args.delta
    try:
        check_joint_target(q1, q0)
    except ValueError as exc:
        parser.error(str(exc))
    confirm(f"Joint 7: {q0[6]:+.3f} -> {q1[6]:+.3f} rad and back, speed factor {args.speed}.", args.yes)

    try:
        robot.move(franky.JointMotion(franky.JointState(q1)))  # absolute target, blocks until done
        robot.move(franky.JointMotion(franky.JointState(q0)))
    except franky.ControlException as exc:
        print("Motion aborted:", exc)
        robot.recover_from_errors()
    print("final q7 error [rad]:", float(robot.current_joint_positions[6] - q0[6]))


if __name__ == "__main__":
    main()
