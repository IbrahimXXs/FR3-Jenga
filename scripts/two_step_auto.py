"""Run the two-step extraction loop unattended: restart it on its own after a stop that left the robot safe.

    python scripts/two_step_auto.py --session ts2 [--state results/calibration/states/state_NNN.json] [--max-restarts 5] [loop options]

(operator, 2026-11-13: problems met once must be handled by the scripts on their own, without supervision.) After the loop
(scripts/two_step_loop.py) ends, this decides:

* stop for good when the outcome says the tower or the plan is the problem: the operator asked to stop (<session>/stop_request), the tower
  collapsed or could not be scanned, no block passes the go rule, no block is reachable;
* otherwise (the robot process stopped, or the loop itself crashed) restart, with a fresh scan, ONLY when
  1. the hand is empty (franka/25_hand_status.py reads the gripper; moves nothing) - a hand that may hold the tool or a block waits
     for the operator,
  2. the tool stands in its socket (franka/21_calibrate.py --check-tool looks at marker 200 from above the socket),
  3. the same failure did not just happen twice in a row, and fewer than --max-restarts restarts were made.

Every decision goes into <session>/run.log with the prefix AUTO.
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
IP = "172.16.0.2"
STOP_FOR_GOOD = ("stopped by the operator", "collapse", "no scan", "no safe candidate", "nothing reachable",
                 "dragged neighbour", "max blocks", "carried block")  # (2026-12-13) a block carried out on top that could not be restacked  # (2026-11-17) --max-blocks reached: done, never a restart for more  # a dragged neighbour that could not be taken out: the target stays half out, never restart past it


import resource as _resource

LOAD_MAX = 40.0 if _resource.getrlimit(_resource.RLIMIT_RTPRIO)[0] > 0 else 10.0  # as two_step_loop.LOAD_MAX


def wait_for_quiet(log, limit=LOAD_MAX):
    """(2026-11-14) No robot start while other users' jobs load the machine (load ~20: every scan leg stopped on a timing reflex)."""
    import os

    t0, said = time.time(), -1
    while os.getloadavg()[0] > limit:
        k = int((time.time() - t0) // 600)
        if k != said:
            said = k
            log(f"machine load {os.getloadavg()[0]:.1f} (limit {limit:.0f}; other users' jobs): waiting before the robot starts "
                f"({int(time.time() - t0) // 60} min so far)")
        time.sleep(30)


def latest_state():
    return max((ROOT / "results" / "calibration" / "states").glob("state_*.json"), key=lambda p: int(re.search(r"(\d+)", p.name).group(1)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--state", help="first run only: start from this fresh scan instead of scanning first")
    ap.add_argument("--max-restarts", type=int, default=5)
    args, passthrough = ap.parse_known_args()
    session = ROOT / "results" / "extraction" / args.session
    session.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] AUTO: {msg}"
        print(line, flush=True)
        with open(session / "run.log", "a") as f:
            f.write(line + "\n")

    restarts, last_reason, first = 0, None, True
    log(f"unattended two-step extraction, session {args.session} (at most {args.max_restarts} automatic restarts)")
    # (2026-11-16) after a power cycle the hand read 159 mm: home it (empty, in free space) before anything relies on its width
    home = subprocess.run([PY, "franka/25_hand_status.py", "--ip", IP, "--home"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    if home.returncode != 0:
        log(f"the hand state cannot be read or it may hold something ({home.stdout.strip()[-200:]}): stopping for the operator")
        return
    if '"homed": true' in home.stdout:
        log(f"the gripper was homed (its width read impossibly wide): {home.stdout.strip()[-120:]}")
    # (2026-11-16/17) after the hand hit the tool socket, Desk showed "End Effector: Not connected" and the robot reported its hand wrench
    # O_F_ext_hat_K as exactly zero (a controller reboot did not help; End Effector power off/on plus "Franka Hand: Reinitialize" did). The
    # loop can run on the wrench computed from the joint torques (dual.ext_wrench), but the robot's own cartesian collision reflex relies on
    # the dead estimate: stop for the operator, it is a 10 s fix in Desk
    # (2026-11-17) after the Desk reset the estimate came back by itself within minutes: re-check every 30 s for 10 min before giving up
    t_fc = time.time()
    while True:
        fc = subprocess.run([PY, "franka/26_force_check.py", "--ip", IP, "--n", "100"], cwd=ROOT, capture_output=True, text=True, timeout=120)
        if fc.returncode == 0:
            break
        if time.time() - t_fc > 120:
            # (2026-11-17) the estimate came back during the next real motion both times today, never while the arm stood still; the force
            # computed from the joint torques matched it exactly (dual.ext_wrench). Go on with that; the joint torque reflexes stay on
            log("the robot's hand force estimate is still zero after 2 min: going on with the force computed from the joint torques (it "
                "matched the robot's own to the 0.01 N); the robot's own cartesian force reflex is off until the estimate comes back")
            break
        if time.time() - t_fc < 1:
            log("the robot's hand force estimate is exactly zero (or unreadable): in Franka Desk switch End Effector power off and on, then "
                "Franka Hand -> Reinitialize ('End Effector' must not read 'Not connected'); checking again every 30 s for 2 min")
        time.sleep(30)
    if fc.returncode == 0:
        log(f"force estimate: alive{'' if time.time() - t_fc < 1 else f' (after {(time.time() - t_fc) / 60:.1f} min)'}")
    # (2026-12-13) a new Claude session started without the real-time permission (granted by sudo prlimit to the old process; the realtime
    # group needs a new login): every robot run went at normal priority for hours, load limit 10, one timing reflex. Say it loudly.
    if _resource.getrlimit(_resource.RLIMIT_RTPRIO)[0] <= 0:
        log("WARNING: no real-time permission (ulimit -r is 0): the robot control runs at normal priority (timing reflexes under load). "
            "OPERATOR: sudo prlimit --pid <PID of the claude process> --rtprio=99:99 --memlock=unlimited:unlimited, then restart this run "
            "(or log out and in once: the realtime group then applies)")
    else:
        log("real-time permission: yes (the robot control runs SCHED_FIFO)")
    while True:
        wait_for_quiet(log)
        t0 = time.time()
        # (2026-12-13) --new-tower only on the first start: a restart would archive this session's own no-go list and check the build
        # order of a tower already partly taken out
        extra = passthrough if first else [x for x in passthrough if x != "--new-tower"]
        cmd = [PY, "scripts/two_step_loop.py", "--session", args.session, *(["--state", args.state] if first and args.state else []), *extra]
        out = session / f"loop_stdout_{time.strftime('%H%M%S')}.txt"
        with open(out, "w") as f:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        summary = session / "summary.json"
        if summary.exists() and summary.stat().st_mtime >= t0:
            outcome = json.loads(summary.read_text()).get("outcome", "?")
        else:
            outcome = f"the loop crashed (exit {rc})"
        text = out.read_text(errors="replace")
        reason = next((ln.strip() for ln in reversed(text.splitlines()) if "Error" in ln or "stopping" in ln.lower()), outcome)
        log(f"the loop ended: {outcome} ({reason[-200:]})")
        if (session / "stop_request").exists():
            log("the operator asked to stop: not restarting")
            return
        if outcome.startswith(STOP_FOR_GOOD):
            log(f"'{outcome}' is about the tower or the plan, not a robot hiccup: not restarting")
            return
        if restarts >= args.max_restarts:
            log(f"{restarts} automatic restarts already: stopping for the operator")
            return
        key = re.sub(r"[-+]?\d+(\.\d+)?", "#", reason)  # the same failure with other numbers is the same failure
        if key == last_reason:
            log("the same failure twice in a row: stopping for the operator")
            return
        hand = subprocess.run([PY, "franka/25_hand_status.py", "--ip", IP], cwd=ROOT, capture_output=True, text=True, timeout=60)
        if hand.returncode != 0:
            log(f"the hand may hold the tool or a block ({hand.stdout.strip()[-160:]}): stopping for the operator")
            return
        # the empty hand may stand inside the tower's padded box (2026-11-13: a failed grasp ended at a look pose near the tower, and the
        # socket check could not plan from there): first above the socket, planned without the padding
        pre = subprocess.run([PY, "franka/21_calibrate.py", "--ip", IP, "--state", str(latest_state()), "--go-pre"], cwd=ROOT, capture_output=True,
                             text=True, timeout=600)
        if pre.returncode != 0:  # (16:55) the hand was within the box's 6 cm above the top: lift it straight up, then home in the gripper world
            pre = subprocess.run([PY, "franka/23_two_step.py", "--ip", IP, "--state", str(latest_state()), "--marker", "0", "--recover-home"],
                                 cwd=ROOT, capture_output=True, text=True, timeout=600)
        if pre.returncode != 0:
            log(f"the empty hand could not be brought above the socket ({(pre.stdout + pre.stderr).strip()[-160:]}): stopping for the operator")
            return
        check = subprocess.run([PY, "franka/21_calibrate.py", "--ip", IP, "--state", str(latest_state()), "--check-tool", "--tower-pad", "0.05"],
                               cwd=ROOT, capture_output=True, text=True, timeout=600)
        seen = next((ln for ln in reversed(check.stdout.splitlines()) if "TOOL" in ln), check.stdout.strip()[-160:])
        if check.returncode != 0:
            log(f"the tool is not confirmed in its socket ({seen}): stopping for the operator")
            return
        restarts += 1
        last_reason, first = key, False
        log(f"hand empty, {seen}: restarting the loop with a fresh scan (automatic restart {restarts} of {args.max_restarts})")


if __name__ == "__main__":
    main()
