"""Replay one real calibration push (``franka/21_calibrate.py`` run) in the twin and compare force and block displacements.

    python scripts/calibration_replay_run.py results/calibration/runs/<run> [--mu 0.4 ...] [--mass 0.155]

Real quantities come from ``analysis.json`` (``scripts/calibration_analyze_run.py``). The twin is built from the reconstruction the run
used, every block at the given mass; the rod follows the measured tip path (own forward kinematics of the logged joints).
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fr_jenga.calibration import PushSim, PushSpec, read_push_log, scene_from_state
from fr_jenga.survey import SurveyConfig


def replay(run: Path, mu: float, mass: float = 0.155, extra: dict | None = None, thickness: dict | None = None):
    meta = json.loads((run / "meta.json").read_text())
    analysis = json.loads((run / "analysis.json").read_text())
    state = json.loads((ROOT / meta["state_file"]).read_text())
    base = SurveyConfig.from_dict(json.loads((ROOT / "configs/survey-real.json").read_text())).scene
    scene, names, _ = scene_from_state(state, base, default_mass=mass, thickness=thickness)
    scene = replace(scene, block_block_friction=(mu, 0.005, 0.0001), **(extra or {}))
    log = read_push_log(run / "push.csv")
    cx, cy = state["tower"]["center_base_xy_m"]
    shift = np.array([-cx, -cy, base.robot_base_position[2]])
    d = np.array(meta["d"])
    tip = log["tip"]
    s = (tip - tip[0]) @ d
    spec = PushSpec(target=meta["block"], direction=d, tip_start=tip[0] + shift, s=s, t=log["t"])
    layer = meta["layer"]
    sim = PushSim(scene, spec, freeze_below=max(0, layer - 2))
    skip = max(0.0, sim.face_distance() - 0.006)
    sim = PushSim(scene, spec.trimmed(skip), freeze_below=max(0, layer - 2))
    out = sim.run()
    ss = out["s"] + skip
    push = meta["push_mm"] / 1000
    late = ss > 0.030 + 0.6 * push
    force = float(out["force"][late].mean())
    moved = (out["final"][:, :2] - out["rest"][:, :2]) @ d[:2]
    by_name = dict(zip(sim.names, moved))
    pred = {}
    for row in analysis.get("displacements", []):
        n = row["marker"] // 2
        pred[row["marker"]] = (row["along_mm"], 1000 * float(by_name[names[n]]))
    return force, analysis.get("contact_force_N"), pred, 1000 * float(by_name[meta["block"]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--mu", type=float, nargs="+", default=[0.4])
    parser.add_argument("--mass", type=float, default=0.155)
    parser.add_argument("--thin", nargs="*", default=[], help="block=mm (negative): thinner than the layer's thickest block by that many mm")
    args = parser.parse_args()
    for mu in args.mu:
        thick = {int(a.split('=')[0]): float(a.split('=')[1]) / 1000 for a in args.thin}
        f, f_real, pred, tgt = replay(Path(args.run), mu, args.mass, thickness=thick)
        err = np.array([[a, b] for a, b in pred.values()])
        rms = float(np.sqrt(np.mean((err[:, 0] - err[:, 1]) ** 2))) if len(err) else float("nan")
        print(f"mu {mu:.2f}: twin contact force {f:5.2f} N (real {f_real:5.2f} N); displacement along the push, real vs twin, rms difference {rms:.2f} mm; target {tgt:.1f} mm")
        if len(args.mu) == 1:
            for m, (a, b) in pred.items():
                print(f"   marker {m:3d}: real {a:5.2f} mm   twin {b:5.2f} mm")


if __name__ == "__main__":
    main()
