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
    ap.add_argument("--home", action="store_true",
                    help="(2026-11-16) home the fingers first when the width reading is impossible (> 85 mm: after a power cycle the hand read "
                         "159 mm) and nothing is grasped; the fingers close fully and open again, so the hand must be in free space")
    a = ap.parse_args()
    try:
        import pylibfranka as pf

        robot = pf.Robot(a.ip, pf.RealtimeConfig.kIgnore)
        state = robot.read_once()
        out = dict(q=list(state.q), mode=str(state.robot_mode))
        grip = pf.Gripper(a.ip)
        g = grip.read_once()
        if a.home and float(g.width) > 0.085 and not bool(g.is_grasped):
            grip.homing()
            g = grip.read_once()
            out["homed"] = True
        out.update(gripper_width=float(g.width), is_grasped=bool(g.is_grasped), max_width=float(g.max_width))
    except Exception as exc:  # noqa: BLE001
        print(json.dumps(dict(hand="unknown", error=str(exc))))
        sys.exit(4)
    w = out["gripper_width"]
    if w > 0.085:  # an impossible width (the hand opens to 80 mm): the hand is not homed, nothing can be told from it
        out["hand"] = "unknown"
        out["error"] = f"gripper width {1000 * w:.0f} mm: the hand needs homing (--home)"
        print(json.dumps(out))
        sys.exit(4)
    # open (65 mm after the tool is let go in its socket, 75-80 mm after a block) or closed on nothing (~0 mm) = empty; anything between
    # (the tool's handle ~32 mm, a block 25 mm) may be held
    out["hand"] = "open" if w >= 0.055 and not out["is_grasped"] else ("closed-empty" if w < 0.004 and not out["is_grasped"] else "holding")
    print(json.dumps(out))
    sys.exit(0 if out["hand"] in ("open", "closed-empty") else 3)


if __name__ == "__main__":
    main()
