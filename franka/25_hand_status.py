"""Read the robot's joints and the gripper, move nothing: prints one JSON line and exits.

    python franka/25_hand_status.py --ip 172.16.0.2

{"q": [...], "mode": "...", "gripper_width": 0.0795, "is_grasped": false, "hand": "open" | "closed-empty" | "holding" | "unknown"}

Used by scripts/two_step_auto.py before it restarts the extraction loop on its own: only an empty hand may be restarted (a hand that holds
the tool or a block waits for the operator). Exit code 0 = empty hand, 3 = something may be held, 4 = could not read.
"""

import argparse
import json
import sys


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", required=True)
    a = ap.parse_args()
    try:
        import pylibfranka as pf

        robot = pf.Robot(a.ip, pf.RealtimeConfig.kIgnore)
        state = robot.read_once()
        out = dict(q=list(state.q), mode=str(state.robot_mode))
        g = pf.Gripper(a.ip).read_once()
        out.update(gripper_width=float(g.width), is_grasped=bool(g.is_grasped))
    except Exception as exc:  # noqa: BLE001
        print(json.dumps(dict(hand="unknown", error=str(exc))))
        sys.exit(4)
    w = out["gripper_width"]
    # open (65 mm after the tool is let go in its socket, 75-80 mm after a block) or closed on nothing (~0 mm) = empty; anything between
    # (the tool's handle ~32 mm, a block 25 mm) may be held
    out["hand"] = "open" if w >= 0.055 and not out["is_grasped"] else ("closed-empty" if w < 0.004 and not out["is_grasped"] else "holding")
    print(json.dumps(out))
    sys.exit(0 if out["hand"] in ("open", "closed-empty") else 3)


if __name__ == "__main__":
    main()
