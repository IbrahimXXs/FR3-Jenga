"""Replay the first real push (block 45, 25 mm) in the twin with nominal parameters and print what the twin does."""
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fr_jenga.calibration import PushSim, PushSpec, flange_pose, read_push_log, rod_tip, scene_from_state
from fr_jenga.config import SceneConfig
from fr_jenga.survey import SurveyConfig


def main():
    state = json.loads((ROOT / "results/scan-data-2/reconstruction/tower_state.json").read_text())
    base = SurveyConfig.from_dict(json.loads((ROOT / "configs/survey-real.json").read_text())).scene
    scene, names, proj = scene_from_state(state, base, default_mass=0.155)
    print("projection:", proj)
    log = read_push_log(ROOT / "results/push/91_push_114715.csv")
    tip = log["tip"]
    cx, cy = state["tower"]["center_base_xy_m"]
    shift = np.array([-cx, -cy, base.robot_base_position[2]])
    moving = np.linalg.norm(np.diff(tip, axis=0), axis=1) > 2e-6
    i0, i1 = np.argmax(moving), len(moving) - np.argmax(moving[::-1])
    print(f"log: {len(tip)} samples, {log['t'][-1]:.1f} s; moving samples {i0}..{i1}; tip travel {1000 * np.linalg.norm(tip[i1] - tip[i0]):.1f} mm")
    d = tip[i1] - tip[i0]
    d[2] = 0
    d /= np.linalg.norm(d)
    n_face = np.array([0.61, -0.79, 0.0])
    print("direction", np.round(d, 3), "expected push direction (0.61,-0.79); angle between", round(math.degrees(math.acos(float(d @ n_face / np.linalg.norm(n_face)))), 1), "deg")
    s = (tip[i0:i1 + 1] - tip[i0]) @ d
    spec = PushSpec(target=names[45], direction=d, tip_start=tip[i0] + shift, s=s, t=log["t"][i0:i1 + 1] - log["t"][i0])
    sim = PushSim(scene, spec)
    out = sim.run()
    k = sim.names.index(spec.target)
    print("settle drift of the reconstruction (mm):", round(out["settle_drift_mm"], 2))
    print("target moved along the push (mm):", round(1000 * float((out["final"][k, :2] - out["rest"][k, :2]) @ d[:2]), 1), " rod travel", round(1000 * s[-1], 1))
    print("twin peak force (N):", round(float(out["force"].max()), 2), "  plateau (median of the middle half):", round(float(np.median(out["force"][len(out["force"]) // 4: 3 * len(out["force"]) // 4])), 2))
    F = log["wrench"][i0:i1 + 1, :3] @ d
    F0 = float(np.median(log["wrench"][:i0, :3] @ d)) if i0 > 5 else 0.0
    print("real force along the push: before motion", round(F0, 2), " plateau", round(float(np.median(F[len(F) // 4: 3 * len(F) // 4])), 2), " max", round(float(F.max()), 2))
    moved = np.linalg.norm(out["final"][:, :3] - out["rest"][:, :3], axis=1)
    order = np.argsort(-moved)[:6]
    print("blocks moved most (mm):", [(sim.names[j], round(1000 * float(moved[j]), 1)) for j in order])


if __name__ == "__main__":
    main()
