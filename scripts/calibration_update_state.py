"""Update the tower state with what one calibration push moved (the 'observe and update' step between pushes).

    python scripts/calibration_update_state.py results/calibration/runs/<run> results/calibration/states/state_NNN.json

Input: the run's ``analysis.json`` (``scripts/calibration_analyze_run.py``) and the state file the run used. Every block whose marker
was seen before and after the push and moved by more than the noise (0.6 mm) is shifted by the measured vector; the pushed block
(its marker stays hidden behind the rod) is shifted along the push axis by the rod travel beyond the contact point (force rise). Blocks that were not in view keep their previous pose: a full re-scan replaces the state.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from calibration_analyze_run import marker_centres

NOISE_MM = 0.6


def main(run: Path, out: Path):
    meta = json.loads((run / "meta.json").read_text())
    analysis = json.loads((run / "analysis.json").read_text())
    state = json.loads((ROOT / meta["state_file"]).read_text())
    d = np.array(meta["d"])
    lat = np.cross([0, 0, 1.0], d)
    pushed = meta["marker"] // 2
    moved = {}
    for row in analysis.get("displacements", []):
        n = row["marker"] // 2
        vec = (row["along_mm"] * d + row["lateral_mm"] * lat + np.array([0, 0, row["vertical_mm"]])) / 1000
        if n == pushed or np.linalg.norm(vec) * 1000 < NOISE_MM or np.linalg.norm(vec) * 1000 > 40:
            continue
        moved.setdefault(n, []).append(vec)
    for n, vs in moved.items():
        blk = state["blocks"][str(n)]
        blk["position_base_m"] = (np.array(blk["position_base_m"]) + np.mean(vs, axis=0)).tolist()
    # the pushed block: its marker stays hidden behind the rod (the rod is centred on the face), so use the rod: it travelled from where
    # the force first rose above the free-air bias (contact) to the end of the push; with no force (a block that carries no load)
    # contact is where the reconstruction puts the face (30 mm after the start)
    from fr_jenga.calibration import read_push_log

    log = read_push_log(run / "push.csv")
    s_rod = (log["tip"] - log["tip"][0]) @ d
    F = log["wrench"][:, :3] @ d
    bias = analysis.get("bias_N", 2.6)
    rise = np.nonzero((s_rod > 0.012) & (F - bias > 0.35))[0]
    s_contact = float(s_rod[rise[0]]) if len(rise) and s_rod[rise[0]] > 0.012 else 0.030
    shift = float(np.clip(s_rod.max() - s_contact, 0.0, 0.035))
    blk = state["blocks"][str(pushed)]
    blk["position_base_m"] = (np.array(blk["position_base_m"]) + d * shift).tolist()
    state.setdefault("updates", []).append(dict(run=run.name, pushed_block=pushed, pushed_shift_mm=1000 * shift, contact_at_mm=1000 * s_contact,
                                                 neighbours_shifted=sorted(moved)))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(state, indent=1))
    print(f"pushed block {pushed}: contact at {1000 * s_contact:.1f} mm of rod travel, shifted {1000 * shift:.1f} mm along the push; {len(moved)} other blocks shifted by their markers -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
