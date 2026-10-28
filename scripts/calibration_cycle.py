"""One push-observe-update cycle: push one block, analyse the run, update the tower state, print the result.

    python scripts/calibration_cycle.py --state results/calibration/states/state_000.json --marker 93 [--push-mm 20] [--speed 4]

Runs ``franka/21_calibrate.py`` for the one push (tool picked up and put back each time), then
``calibration_analyze_run.py`` and ``calibration_update_state.py``; the new state is the next ``state_NNN.json`` next to the input.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd):
    print("$", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", required=True)
    parser.add_argument("--marker", type=int, required=True)
    parser.add_argument("--push-mm", type=float, default=20.0)
    parser.add_argument("--speed", type=float, default=4.0)
    parser.add_argument("--ip", default="172.16.0.2")
    args = parser.parse_args()
    state = Path(args.state)
    before = set((ROOT / "results/calibration/runs").glob("*"))
    r = run([sys.executable, "franka/21_calibrate.py", "--ip", args.ip, "--state", str(state), "--experiments", f"{args.marker}:{args.push_mm}:{args.speed}"])
    print(r.stdout[-1500:], r.stderr[-800:])
    new = sorted(set((ROOT / "results/calibration/runs").glob("*")) - before)
    if not new or not (new[-1] / "after.npz").exists():
        sys.exit("no complete run was produced (see the output above)")
    if r.returncode != 0:
        print("TOOL-RETURN-FAILED: the run was recorded but the script ended with an error; the tool may still be in the hand")
    runp = new[-1]
    print(run([sys.executable, "scripts/calibration_analyze_run.py", str(runp)]).stdout)
    k = int(re.search(r"state_(\d+)", state.name).group(1)) + 1 if re.search(r"state_(\d+)", state.name) else 1
    out = state.parent / f"state_{k:03d}.json"
    print(run([sys.executable, "scripts/calibration_update_state.py", str(runp), str(out)]).stdout)


if __name__ == "__main__":
    main()
