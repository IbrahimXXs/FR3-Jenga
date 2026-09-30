"""pylibfranka, 1 kHz Cartesian-velocity loop: the tool rises ~1 cm and returns.

Mode: motion generator (Cartesian velocity), internal controller = Cartesian impedance.
v_z(t) = v_peak * sin(2*pi*t/T): the integral over one period is zero, so the tool
comes back to where it started, with zero velocity at both ends. The command is a
twist [vx, vy, vz, wx, wy, wz] in the robot base frame (m/s, rad/s).
"""

import math

import numpy as np
import pylibfranka as pf

from franka_common import set_impedance, check_cartesian_delta, confirm, make_parser


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--peak", type=float, default=0.01, help="peak tool speed [m/s]")
    parser.add_argument("--duration", type=float, default=4.0, help="period T [s]")
    args = parser.parse_args()
    if args.duration < 2.0:
        parser.error("--duration below 2 s refused for the tiny-motion examples")
    rise = args.peak * args.duration / math.pi  # max displacement, reached at T/2
    try:
        check_cartesian_delta([0.0, 0.0, rise])
    except ValueError as exc:
        parser.error(str(exc))

    robot = pf.Robot(args.ip, pf.RealtimeConfig.kIgnore)
    robot.automatic_error_recovery()
    set_impedance(robot)
    z0 = np.array(robot.read_once().O_T_EE)[14]  # column-major 4x4: element (2, 3)
    confirm(f"Tool z = {z0:.3f} m rises {rise * 1000:.1f} mm and returns in {args.duration} s.", args.yes)

    control = robot.start_cartesian_velocity_control(pf.ControllerMode.CartesianImpedance)
    t = 0.0
    while True:
        state, period = control.readOnce()
        t += period.to_sec()
        vz = args.peak * math.sin(2.0 * math.pi * min(t, args.duration) / args.duration)
        command = pf.CartesianVelocities([0.0, 0.0, vz, 0.0, 0.0, 0.0])
        command.motion_finished = t >= args.duration
        control.writeOnce(command)
        if command.motion_finished:
            break
    z1 = np.array(robot.read_once().O_T_EE)[14]
    print(f"return error in z [mm]: {1000 * (z1 - z0):.2f}")


if __name__ == "__main__":
    main()
