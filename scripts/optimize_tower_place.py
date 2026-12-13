"""Where to stand the tower for the two-step extraction: a reconstructed full tower is moved and turned in the twin to each candidate place
and every candidate block (layers 2-16, the face towards the robot) is checked with franka/23_two_step.py --reach (40 % push line, far-side
grasp with the full straight pull, carry to the top); the place where the most blocks are doable wins.

    python scripts/optimize_tower_place.py --state results/calibration/states/state_170.json
Writes results/two-step/tower_place_study.json.
"""
import argparse
import copy
import itertools
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fr_jenga import extraction as X  # noqa: E402


def moved(state, dist, lateral, yaw_deg, riser=0.0):
    c = np.array(state["tower"]["center_base_xy_m"])
    yaw0 = state["tower"]["yaw_deg"] % 90.0
    da = math.radians(((yaw_deg - yaw0 + 45) % 90) - 45)
    Rz = np.array([[math.cos(da), -math.sin(da)], [math.sin(da), math.cos(da)]])
    newc = np.array([dist, lateral])
    st = copy.deepcopy(state)
    st["tower"]["center_base_xy_m"] = newc.tolist()
    st["tower"]["yaw_deg"] = state["tower"]["yaw_deg"] + math.degrees(da)
    st["tower"]["table_z_m"] = state["tower"]["table_z_m"] + riser  # the tower stands on a plate ``riser`` thick
    st["tower"]["riser_m"] = riser
    for b in st["blocks"].values():
        b["position_base_m"][2] = b["position_base_m"][2] + riser
        xy = Rz @ (np.array(b["position_base_m"][:2]) - c) + newc
        b["position_base_m"][0], b["position_base_m"][1] = float(xy[0]), float(xy[1])
        b["yaw_deg"] = b["yaw_deg"] + math.degrees(da)
    return st


def check(state_path, markers, procs):
    chunks = [markers[i::procs] for i in range(procs) if markers[i::procs]]
    ps = [subprocess.Popen([sys.executable, "franka/23_two_step.py", "--dry-run", "--state", str(state_path), "--reach", ",".join(map(str, c))],
                           cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for c in chunks]
    rows = []
    for p in ps:
        rows += [re.match(r"REACH (\d+) (yes|no) (.*)", ln).groups() for ln in p.communicate()[0].splitlines() if ln.startswith("REACH")]
    return {int(m): (ok == "yes", why) for m, ok, why in rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", required=True)
    ap.add_argument("--dists", default="0.40,0.43,0.46,0.49")
    ap.add_argument("--yaws", default="35,40,45,50,55")
    ap.add_argument("--laterals", default="-0.04,0,0.04")
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--risers", default="0", help="plate heights under the tower to try (m), e.g. 0,0.04,0.06")
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--tool", default=None, help="x,y of the tool socket: places closer than 30 cm to it are skipped")
    args = ap.parse_args()
    base = json.loads(Path(args.state).read_text())
    tool = np.array(json.loads((ROOT / "results/tool-view/tool_scene.json").read_text())["top_center_base_m"][:2]) if args.tool is None else \
        np.array([float(v) for v in args.tool.split(",")])
    poses = [(d, l, y, r) for d, y, l, r in itertools.product([float(v) for v in args.dists.split(",")], [float(v) for v in args.yaws.split(",")],
                                                              [float(v) for v in args.laterals.split(",")], [float(v) for v in args.risers.split(",")])
             if np.linalg.norm(np.array([d, l]) - tool) >= 0.30]
    tmp = Path(tempfile.mkdtemp())
    results = []
    t0 = time.time()

    def one(pose):
        d, l, y, rz = pose
        st = moved(base, d, l, y, rz)
        path = tmp / f"tower_{d:.2f}_{l:+.2f}_{y:.1f}_{rz:.2f}.json"
        path.write_text(json.dumps(st))
        marks = [X.front_marker(b) for b in st["blocks"].values() if X.front_marker(b) is not None and 2 <= b["layer"] <= 16]  # 45: not levels 0, 1, top
        r = check(path, marks, args.procs)
        ok = sorted(m for m, (good, _) in r.items() if good)
        res = dict(dist=d, lateral=l, yaw=y, riser=rz, doable=len(ok), of=len(marks), markers=ok,
                   failing={str(m): why for m, (good, why) in r.items() if not good})
        print(f"tower {100 * d:.0f} cm ahead, {100 * l:+.0f} cm left, yaw {y:.1f}, on a {100 * rz:.0f} cm plate: {len(ok)} of {len(marks)} doable "
              f"({time.time() - t0:.0f} s)", flush=True)
        return res

    with ThreadPoolExecutor(args.parallel) as ex:
        results = list(ex.map(one, poses))
    results.sort(key=lambda r: -r["doable"])
    out = ROOT / "results" / "two-step"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tower_place_study.json").write_text(json.dumps(dict(state=str(args.state), tool=tool.tolist(), results=results), indent=1))
    print("best:", [(round(100 * r["dist"]), round(100 * r["lateral"]), r["yaw"], round(100 * r["riser"]), r["doable"]) for r in results[:5]], flush=True)


if __name__ == "__main__":
    main()
