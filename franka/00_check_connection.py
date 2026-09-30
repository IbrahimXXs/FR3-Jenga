"""Read-only check: connect over FCI, print the state. The robot does not move.

    python franka/00_check_connection.py                 # pylibfranka (default)
    python franka/00_check_connection.py --lib franky

Use one library per process; each bundles its own libfranka build.
"""

import json
import os
import ssl
import urllib.request

import numpy as np

from franka_common import describe_margins, make_parser


def system_version(ip: str) -> str:
    ctx = ssl.create_default_context()
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
    try:
        raw = urllib.request.urlopen(f"https://{ip}/admin/api/system-version", context=ctx, timeout=5).read()
        return json.loads(raw).splitlines()[0]
    except Exception as exc:  # Desk unreachable is not fatal for FCI
        return f"unknown ({exc})"


def host_report() -> None:
    rt = "PREEMPT_RT" in os.uname().version
    try:
        governor = open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
    except OSError:
        governor = "n/a"
    print(f"real-time kernel: {'yes' if rt else 'NO (examples use RealtimeConfig ignore)'}")
    print(f"cpu governor:     {governor}" + ("" if governor == "performance" else "  (use 'performance' for control loops)"))


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--lib", choices=["pylibfranka", "franky"], default="pylibfranka")
    args = parser.parse_args()

    print(f"robot {args.ip}, system version {system_version(args.ip)}")
    host_report()
    if args.lib == "pylibfranka":
        import pylibfranka as pf

        state = pf.Robot(args.ip, pf.RealtimeConfig.kIgnore).read_once()
        q, pose, mode = np.array(state.q), np.array(state.O_T_EE).reshape(4, 4, order="F"), state.robot_mode
    else:
        import franky

        robot = franky.Robot(args.ip, realtime_config=franky.RealtimeConfig.Ignore)
        ee = robot.current_cartesian_state.pose.end_effector_pose
        q, pose, mode = np.array(robot.current_joint_positions), None, robot.state.robot_mode
        print("end-effector xyz [m]:", np.round(ee.translation, 4))
    print("joint positions [rad]:", np.round(q, 4))
    print(describe_margins(q))
    if pose is not None:
        print("end-effector xyz [m]:", np.round(pose[:3, 3], 4))
    print("robot mode:", mode)


if __name__ == "__main__":
    main()
