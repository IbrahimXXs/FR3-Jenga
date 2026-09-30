"""pylibfranka, 1 kHz torque control: a soft joint-space PD that wiggles joint 7 by +-0.05 rad.

Mode: torque control. The robot compensates gravity itself; you send the rest.
    tau = K (q_d - q) - D dq
Gains are about a third of the usual libfranka examples, torques are clipped and
rate-limited, and the loop aborts if tracking error exceeds 0.2 rad. There is no
friction or Coriolis compensation, so expect a little sag. This mode is the most
dangerous one: a bad gain or a stalled loop applies torque directly.
"""

import math

import numpy as np
import pylibfranka as pf

from franka_common import confirm, make_parser

K = np.array([200.0, 200.0, 200.0, 200.0, 100.0, 60.0, 30.0])  # Nm/rad
D = np.array([20.0, 20.0, 20.0, 20.0, 10.0, 8.0, 5.0])  # Nm s/rad
TAU_MAX = np.array([10.0, 10.0, 10.0, 10.0, 5.0, 5.0, 3.0])  # Nm
TAU_STEP = 0.5  # Nm per 1 ms step (libfranka's own limit is 1 Nm/ms)
MAX_ERROR = 0.2  # rad


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--amplitude", type=float, default=0.05, help="joint-7 sine amplitude [rad]")
    parser.add_argument("--duration", type=float, default=6.0, help="run time [s]")
    args = parser.parse_args()
    if abs(args.amplitude) > 0.1 or args.duration > 15:
        parser.error("amplitude above 0.1 rad or duration above 15 s refused")

    robot = pf.Robot(args.ip, pf.RealtimeConfig.kIgnore)
    robot.automatic_error_recovery()
    q_hold = np.array(robot.read_once().q)
    confirm(f"Torque control for {args.duration} s: hold the pose, joint 7 sine +-{args.amplitude} rad. The arm will feel compliant.", args.yes)

    control = robot.start_torque_control()
    tau_prev = np.zeros(7)
    t = 0.0
    while True:
        state, period = control.readOnce()
        t += period.to_sec()
        q, dq = np.array(state.q), np.array(state.dq)
        q_d = q_hold.copy()
        q_d[6] += args.amplitude * math.sin(2.0 * math.pi * 0.5 * t)  # 0.5 Hz
        tau = np.clip(K * (q_d - q) - D * dq, -TAU_MAX, TAU_MAX)
        tau = tau_prev + np.clip(tau - tau_prev, -TAU_STEP, TAU_STEP)
        tau_prev = tau
        command = pf.Torques(tau.tolist())
        command.motion_finished = t >= args.duration or np.max(np.abs(q_d - q)) > MAX_ERROR
        control.writeOnce(command)
        if command.motion_finished:
            break
    print("finished after %.2f s" % t)


if __name__ == "__main__":
    main()
