"""pylibfranka (official libfranka bindings), 1 kHz joint-position loop.

Mode: motion generator (joint position), internal controller = joint impedance.
Joint 7 follows a raised-cosine 0 -> amplitude -> 0, so velocity is zero at both ends.
You own the loop: every command must be continuous with the robot's current state,
otherwise libfranka aborts with a discontinuity error.
"""

import math

import numpy as np
import pylibfranka as pf

from franka_common import set_impedance, check_joint_target, confirm, make_parser


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--amplitude", type=float, default=0.1, help="joint-7 excursion [rad]")
    parser.add_argument("--duration", type=float, default=4.0, help="out-and-back time [s]")
    args = parser.parse_args()
    if args.duration < 2.0:
        parser.error("--duration below 2 s refused for the tiny-motion examples")

    robot = pf.Robot(args.ip, pf.RealtimeConfig.kIgnore)
    robot.automatic_error_recovery()
    set_impedance(robot)
    q0 = np.array(robot.read_once().q)
    q_peak = q0.copy()
    q_peak[6] += args.amplitude
    try:
        check_joint_target(q_peak, q0)
    except ValueError as exc:
        parser.error(str(exc))
    peak_speed = args.amplitude * math.pi / args.duration
    confirm(f"Joint 7 out {args.amplitude:+.3f} rad and back in {args.duration} s (peak {peak_speed:.3f} rad/s).", args.yes)

    control = robot.start_joint_position_control(pf.ControllerMode.JointImpedance)
    t = 0.0
    while True:
        state, period = control.readOnce()
        t += period.to_sec()
        s = min(t / args.duration, 1.0)
        q_cmd = q0.copy()
        q_cmd[6] += 0.5 * args.amplitude * (1.0 - math.cos(2.0 * math.pi * s))
        command = pf.JointPositions(q_cmd.tolist())
        command.motion_finished = s >= 1.0
        control.writeOnce(command)
        if command.motion_finished:
            break
    print("final q7 error [rad]:", float(robot.read_once().q[6] - q0[6]))


if __name__ == "__main__":
    main()
