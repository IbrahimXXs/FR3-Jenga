"""Unattended push-observe-update calibration with safety stops.

    python scripts/calibration_auto.py --state results/calibration/states/state_014.json --layers 8 9 11 13 7 6 5 --max-minutes 100

Policy: layers in the given order, one block per cycle (``calibration_cycle.py``). In a layer the middle block goes first with a
half-size push (10 mm); if it carries no load (force < 4 N) the side blocks follow at 10 mm, alternating the side so that the torque on
the tower changes sign; once a load-carrying block has been found the remaining blocks of the layer are pushed 20 mm. A full re-scan and
reconstruction follows every loaded push (force >= 6 N) and every third push, and the run STOPS if: a block is missing, the settle test
fails, the tower yaw drifts below ``--min-yaw`` degrees, a block tilts by more than 4 degrees, an unpushed block moved by more than 40 mm,
a cycle fails (the tool is put back first), or the time is up. Everything is logged to results/calibration/auto/<time>.log.
"""
import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATES = ROOT / "results/calibration/states"
RUNS = ROOT / "results/calibration/runs"
LOG = None


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG:
        with open(LOG, "a") as f:
            f.write(line + "\n")


def sh(cmd, timeout=None):
    return subprocess.run([str(c) for c in cmd], cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def latest_state():
    return max(STATES.glob("state_*.json"), key=lambda p: int(re.search(r"(\d+)", p.name).group(1)))


def front_marker(block):
    """The sticker of this block whose end face looks towards the robot side (the faces the rod can reach)."""
    yaw = math.radians(block["yaw_deg"])
    for m in block["sticker_ids"]:
        nx = (1 if m % 2 else -1) * math.cos(yaw)
        if nx < -0.5:
            return m
    return None


def layer_blocks(state, layer):
    out = {}
    for n, b in state["blocks"].items():
        if b["layer"] == layer:
            out[b["slot"]] = (int(n), front_marker(b))
    return out


def twist_deg(state):
    """Turn of the top three layers relative to layer 0, degrees in (-90, 90]: the tower body twisting on its base."""
    import statistics

    def med(layers):
        ys = [(b["yaw_deg"] - 90 * (b["layer"] % 2)) % 180 for b in state["blocks"].values() if b["layer"] in layers]
        return statistics.median(ys)

    return (med({15, 16, 17}) - med({0}) + 90) % 180 - 90


def torque_z(state, block, marker):
    """Sign and size of the torque about the vertical axis through the tower centre that pushing this face applies to the tower."""
    c = state["tower"]["center_base_xy_m"]
    b = state["blocks"][str(block)]
    yaw = math.radians(b["yaw_deg"])
    sgn = 1 if marker % 2 else -1
    n = (sgn * math.cos(yaw), sgn * math.sin(yaw))
    face = (b["position_base_m"][0] + n[0] * 0.076 - c[0], b["position_base_m"][1] + n[1] * 0.076 - c[1])
    d = (-n[0], -n[1])
    return face[0] * d[1] - face[1] * d[0]


def rescan(tag, state):
    """Scan and reconstruct. A scan leg can be aborted by libfranka when control packets arrive late (the machine is shared: 2026-10-28, view 5 -> 6
    twice, "communication_constraints_violation"); then the arm goes back above the tool socket and the scan is repeated, up to three times."""
    import shutil

    out = ROOT / f"results/scan-data-{tag}"
    for attempt in range(3):
        shutil.rmtree(out, ignore_errors=True)
        log(f"re-scan -> {out.name} (about 5-25 minutes){'' if attempt == 0 else f', attempt {attempt + 1}'}")
        r = sh([sys.executable, "franka/14_capture_scan.py", "--ip", "172.16.0.2", "-y", "--from-state", "--output", out], timeout=3600)
        if r.returncode == 0 and (out / "dataset.json").exists():
            break
        log("scan failed:\n" + r.stdout[-300:] + r.stderr[-500:])
        g = sh([sys.executable, "franka/21_calibrate.py", "--ip", "172.16.0.2", "--go-pre", "--state", state], timeout=900)
        if g.returncode != 0:
            log("could not move back above the tool socket:\n" + g.stdout[-400:] + g.stderr[-400:])
            return None
    else:
        return None
    r = sh([sys.executable, "scripts/reconstruct_tower.py", out], timeout=1800)
    state_file = out / "reconstruction/tower_state.json"
    if not state_file.exists():
        log("reconstruction failed:\n" + r.stdout[-600:] + r.stderr[-600:])
        return None
    return state_file


def check_tower(old: Path, new: Path, pushed_blocks, min_yaw):
    a, b = json.loads(old.read_text()), json.loads(new.read_text())
    problems = []
    if b.get("missing_blocks"):
        problems.append(f"missing blocks {b['missing_blocks']}")
    if len(b["blocks"]) < 54:
        problems.append(f"only {len(b['blocks'])} blocks found")
    tw = twist_deg(b)
    yaw = b["tower"]["yaw_deg"]
    if abs(tw) > min_yaw:  # the argument is the largest allowed twist now
        problems.append(f"the tower body is twisted {tw:+.1f} deg against its base (limit {min_yaw})")
    worst_tilt, worst_move = 0.0, 0.0
    for n, blk in b["blocks"].items():
        worst_tilt = max(worst_tilt, abs(blk["roll_deg"]), abs(blk["pitch_deg"]))
        o = a["blocks"].get(n)
        if o and int(n) not in pushed_blocks:
            d = math.dist(blk["position_base_m"][:2], o["position_base_m"][:2])
            worst_move = max(worst_move, d)
    if worst_tilt > 4.0:
        problems.append(f"a block is tilted by {worst_tilt:.1f} deg")
    if worst_move > 0.040:
        problems.append(f"an unpushed block moved {1000 * worst_move:.0f} mm")
    log(f"tower check: twist {tw:+.1f} deg, yaw {yaw:.1f} deg, worst tilt {worst_tilt:.1f} deg, worst unpushed move {1000 * worst_move:.1f} mm, blocks {len(b['blocks'])}")
    return problems


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--max-minutes", type=float, default=100)
    ap.add_argument("--min-yaw", type=float, default=14.0, help="largest allowed twist of the top layers against layer 0, degrees (name kept from an earlier version)")
    ap.add_argument("--scan-tag", type=int, default=7)
    ap.add_argument("--rescan-first", action="store_true", help="the tower was touched (a block put back): move above the tool socket and re-scan before the first push")
    ap.add_argument("--skip-blocks", type=int, nargs="*", default=[], help="blocks already pushed in this tower")
    ap.add_argument("--wait-tool-minutes", type=float, default=0, help="first wait (checking marker 200 from above the socket every minute) until the tool stands in its socket")
    ap.add_argument("--carrier-layers", type=int, nargs="*", default=[], help="layers where a load-carrying block has already been found")
    args = ap.parse_args()
    (ROOT / "results/calibration/auto").mkdir(parents=True, exist_ok=True)
    LOG = ROOT / f"results/calibration/auto/{time.strftime('%Y%m%d-%H%M%S')}.log"
    t_end = time.time() + 60 * args.max_minutes
    state = Path(args.state)
    last_scan = state
    pushed = set()
    since_scan = 0
    tag = args.scan_tag
    last_side = 0
    failures = 0
    log(f"start: state {state.name}, layers {args.layers}, up to {args.max_minutes:.0f} minutes")
    waited = time.time() + 60 * args.wait_tool_minutes
    while args.wait_tool_minutes:
        r = sh([sys.executable, "franka/21_calibrate.py", "--ip", "172.16.0.2", "--check-tool", "--state", state], timeout=600)
        if r.returncode == 0:
            log("the tool stands in its socket")
            break
        if time.time() > waited:
            log("the tool never appeared in its socket: stopping\n" + r.stdout[-300:] + r.stderr[-300:])
            return
        time.sleep(60)
    if args.rescan_first:
        r = sh([sys.executable, "franka/21_calibrate.py", "--ip", "172.16.0.2", "--go-pre", "--state", state], timeout=900)
        if r.returncode != 0:
            log("could not move above the tool socket:\n" + r.stdout[-600:] + r.stderr[-600:])
            return
        tag += 1
        scan_state = rescan(tag, state)
        if scan_state is None:
            log("no usable scan: stopping")
            return
        problems = check_tower(state, scan_state, set(range(54)), args.min_yaw)  # every block may have moved: only the absolute checks count
        k = int(re.search(r"(\d+)", latest_state().name).group(1)) + 1
        nxt = STATES / f"state_{k:03d}.json"
        nxt.write_text(scan_state.read_text())
        state, last_scan = nxt, nxt
        if problems:
            log("STOP: " + "; ".join(problems))
            return
    for layer in args.layers:
        carrier_found = layer in args.carrier_layers
        blocks = layer_blocks(json.loads(state.read_text()), layer)
        cur = json.loads(state.read_text())
        tw = twist_deg(cur)
        sides = [sl for sl in (0, 2) if sl in blocks and blocks[sl][1] is not None]
        # the side whose torque turns the tower back towards straight goes first (twist > 0 needs a negative torque)
        sides.sort(key=lambda sl: torque_z(cur, blocks[sl][0], blocks[sl][1]) * (1 if tw > 0 else -1))
        order = [1] + sides
        log(f"layer {layer}: twist {tw:+.1f} deg, side order {sides} by torque")
        for slot in order:
            if slot not in blocks or blocks[slot][1] is None:
                continue
            n, marker = blocks[slot]
            if n in args.skip_blocks:
                continue
            if time.time() > t_end:
                log("time is up, stopping")
                return
            push_mm = 15 if carrier_found else 10  # 20 mm shook the loose top block off on 2026-10-28
            log(f"layer {layer} slot {slot}: marker {marker} (block {n}), {push_mm} mm")
            skipped, force_scan = False, False
            while True:
                r = sh([sys.executable, "scripts/calibration_cycle.py", "--state", state, "--marker", marker, "--push-mm", push_mm], timeout=1500)
                new = latest_state()
                (ROOT / "results/calibration/auto" / f"cycle_{time.strftime('%Y%m%d-%H%M%S')}_m{marker}.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
                if new == state or "pushed block" not in r.stdout:
                    text = r.stdout + r.stderr
                    log("cycle failed:\n" + r.stdout[-800:] + r.stderr[-400:])
                    heavy = "aborted: push" in text  # the force limit or the robot's reflex stopped the push: the rod is still in the tower
                    if heavy:
                        log(f"the push of marker {marker} was stopped by the force limit (block too heavy for a 17 N push): backing the rod out")
                        back = sh([sys.executable, "franka/21_calibrate.py", "--ip", "172.16.0.2", "--retreat", f"{marker}:{push_mm}", "--state", state], timeout=900)
                    else:
                        log("putting the tool back")
                        back = sh([sys.executable, "franka/21_calibrate.py", "--ip", "172.16.0.2", "--return-tool", "--state", state], timeout=900)
                    log("  " + (back.stdout.strip().splitlines() or ["(no output)"])[-1])
                    if back.returncode != 0:
                        log("the tool could not be put back:\n" + back.stdout[-500:] + back.stderr[-300:] + "\nstopping")
                        return
                    if heavy:
                        skipped, force_scan = True, True
                        break
                    if "no collision-free straight stroke" in text and "pushed block" not in r.stdout:
                        log(f"marker {marker} cannot be pushed in a straight line in this tower: skipping that block")
                        skipped = True
                        break
                    failures += 1
                    if failures >= 2:
                        log("two cycles failed in a row: stopping")
                        return
                    log("the tool is back; trying this block once more")
                    continue
                break
            if "TOOL-RETURN-FAILED" in r.stdout and not skipped:  # the push is good data but the tool was left in the hand: put it back now
                log("the cycle ended with the tool still in the hand: putting it back")
                back = sh([sys.executable, "franka/21_calibrate.py", "--ip", "172.16.0.2", "--return-tool", "--state", latest_state()], timeout=900)
                log("  " + (back.stdout.strip().splitlines() or ["(no output)"])[-1])
                if back.returncode != 0:
                    log("the tool could not be put back:\n" + back.stdout[-500:] + back.stderr[-300:] + "\nstopping")
                    return
            if skipped and not force_scan:
                continue
            failures = 0
            if force_scan:
                force = 99.0  # scan right away, the tower was loaded to the limit; no new state from this run
                new = state
            else:
                runs = sorted(RUNS.glob("*"))
                analysis = json.loads((runs[-1] / "analysis.json").read_text())
                force = analysis.get("contact_force_N") or 0.0
                log(f"  contact force {force:.2f} N; new state {new.name}")
                state = new
                pushed.add(n)
            if slot != 1:
                last_side = slot
            if force >= 4.0 and not force_scan:
                carrier_found = True
            since_scan += 1
            if force >= 6.0 or since_scan >= 3:
                tag += 1
                scan_state = rescan(tag, state)
                if scan_state is None:
                    log("no usable scan: stopping")
                    return
                problems = check_tower(last_scan, scan_state, pushed, args.min_yaw)
                k = int(re.search(r"(\d+)", latest_state().name).group(1)) + 1
                nxt = STATES / f"state_{k:03d}.json"
                nxt.write_text(scan_state.read_text())
                state, last_scan, since_scan = nxt, nxt, 0
                pushed = set()
                if problems:
                    log("STOP: " + "; ".join(problems))
                    return
    log("all layers done")


if __name__ == "__main__":
    main()
