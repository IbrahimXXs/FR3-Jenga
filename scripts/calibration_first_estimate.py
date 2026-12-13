"""First estimate of block-block friction from the one real push with force data (block 45, 25 mm, 4 mm/s).

Real: the arm's moving-friction bias is taken from the free-air part of the same stroke (rod 10-27 mm), the contact force is the
rise after the rod touches the face (rod 36-50 mm). Twin: same quantity from a replay driven by the measured rod path.
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fr_jenga.calibration import PushSim, PushSpec, load_masses, read_push_log, scene_from_state
from fr_jenga.survey import SurveyConfig


def main():
    masses_path = ROOT / "results" / "calibration" / "block_masses.csv"
    masses = load_masses(masses_path) if masses_path.exists() else None
    state = json.loads((ROOT / "results/scan-data-2/reconstruction/tower_state.json").read_text())
    base = SurveyConfig.from_dict(json.loads((ROOT / "configs/survey-real.json").read_text())).scene
    log = read_push_log(ROOT / "results/push/91_push_114715.csv")
    tip = log["tip"]
    cx, cy = state["tower"]["center_base_xy_m"]
    shift = np.array([-cx, -cy, base.robot_base_position[2]])
    d = tip[-1] - tip[0]
    d[2] = 0
    d /= np.linalg.norm(d)
    s = (tip - tip[0]) @ d
    F = log["wrench"][:, :3] @ d
    free = (s > 0.010) & (s < 0.027)
    contact = (s > 0.036) & (s < 0.050)
    bias, bias_sd = float(F[free].mean()), float(F[free].std())
    rise, rise_sd = float(F[contact].mean()) - bias, float(F[contact].std())
    sigma = float(np.hypot(bias_sd, rise_sd) + 0.1)  # plus a drift allowance of the bias between the two segments
    print(f"real contact force {rise:.2f} N (sigma {sigma:.2f} N); masses: {'measured' if masses else '155 g for every block (user decision, 2026-10-27)'}")
    mus, forces, drags = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10], [], []
    for mu in mus:
        scene, names, _ = scene_from_state(state, base, masses=masses, default_mass=0.155)
        scene = replace(scene, block_block_friction=(mu, 0.005, 0.0001))
        spec = PushSpec(target=names[45], direction=d, tip_start=tip[0] + shift, s=s, t=log["t"])
        sim = PushSim(scene, spec, freeze_below=12)
        skip = max(0.0, sim.face_distance() - 0.006)
        sim = PushSim(scene, spec.trimmed(skip), freeze_below=12)
        out = sim.run()
        ss = out["s"] + skip
        forces.append(float(out["force"][(ss > 0.036) & (ss < 0.050)].mean()))
        moved = np.linalg.norm(out["final"][:, :2] - out["rest"][:, :2], axis=1)
        above = [i for i, n in enumerate(sim.names) if n.startswith(("block_15", "block_16", "block_17"))]
        drags.append(float(moved[above].max()))
        print(f"  mu_bb {mu:4.2f}: twin contact force {forces[-1]:5.2f} N, max drag of the blocks above {1000 * drags[-1]:5.1f} mm", flush=True)
    mus_f = np.linspace(mus[0], mus[-1], 2000)
    chi2 = ((np.interp(mus_f, mus, forces) - rise) / sigma) ** 2
    ok = mus_f[chi2 <= 1.0]
    best = mus_f[int(np.argmin(chi2))]
    print(f"best block-block friction {best:.3f}; 1-sigma range {ok.min():.3f}..{ok.max():.3f} (force only, one push, one block)")
    json.dump(dict(mu_bb_best=best, mu_bb_1sigma=[float(ok.min()), float(ok.max())], real_contact_force_N=rise, sigma_N=sigma, grid=dict(mu=mus, twin_force_N=forces, max_drag_above_m=drags),
                   masses="measured" if masses else "155 g per block"), open(ROOT / "results" / "calibration" / "first_estimate.json", "w"), indent=1)


if __name__ == "__main__":
    (ROOT / "results" / "calibration").mkdir(parents=True, exist_ok=True)
    main()
