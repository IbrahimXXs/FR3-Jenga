"""Analyse one calibration push (``franka/21_calibrate.py`` output): force, bias, contact force, displacement of visible markers.

    python scripts/calibration_analyze_run.py results/calibration/runs/<run>

Force: the rod travels STANDOFF in free air before it touches the face, so the arm's moving-friction bias is the mean force over the
free-air part of the same stroke; the contact force is the mean force over the last part of the push minus that bias.
Displacement: stereo plane centres of every marker seen in both ``before.npz`` and ``after.npz`` (same robot pose), in the robot base
frame, projected on the push axis and the lateral axis.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fr_jenga.calibration import flange_pose, read_push_log

TOWER_MARKER_MM = 19.04


def marker_centres(npz, T_fc):
    """{marker id: (n frames, centre in base frame [m], sd [mm])}: stereo plane centre inside each detected sticker, median over frames."""
    z = np.load(npz)
    K, dist, q = z["K"], z["dist"], z["q"]
    pos, rot = flange_pose(q)
    T_bf = np.eye(4)
    T_bf[:3, :3], T_bf[:3, 3] = rot, pos
    T_bc = T_bf @ T_fc
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250), params)
    found: dict[int, list] = {}
    for color, depth in zip(z["color"], z["depth_mm"]):
        corners, ids, _ = det.detectMarkers(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY))
        if ids is None:
            continue
        for c, i in zip(corners, ids.ravel()):
            m = np.zeros(depth.shape, np.uint8)
            cv2.fillConvexPoly(m, c.reshape(4, 2).astype(np.int32), 1)
            m = cv2.erode(m, np.ones((5, 5), np.uint8))
            v, u = np.nonzero((m > 0) & (depth > 50))
            if len(v) < 40:
                continue
            zz = depth[v, u] / 1000.0
            X = np.column_stack([(u - K[0, 2]) / K[0, 0] * zz, (v - K[1, 2]) / K[1, 1] * zz, zz])
            found.setdefault(int(i), []).append(T_bc[:3, :3] @ X.mean(axis=0) + T_bc[:3, 3])
    return {i: (len(c), np.median(c, axis=0), 1000 * float(np.std(c, axis=0).max())) for i, c in found.items() if len(c) >= 5}


def main(run: Path):
    meta = json.loads((run / "meta.json").read_text())
    d = np.array(meta["d"])
    log = read_push_log(run / "push.csv") if (run / "push.csv").stat().st_size > 100 else None
    out = dict(meta=meta)
    if log is not None:
        tip = log["tip"]
        s = (tip - tip[0]) @ d
        F = log["wrench"][:, :3] @ d
        standoff = 0.030
        push = meta["push_mm"] / 1000
        free = (s > 0.010) & (s < standoff - 0.003)
        late = (s > standoff + 0.6 * push) & (s <= s.max() + 1e-9)
        bias, bias_sd = float(F[free].mean()), float(F[free].std())
        contact = float(F[late].mean()) - bias
        print(f"rod travel {1000 * s.max():.1f} mm; bias {bias:.2f} N (sd {bias_sd:.2f}); force at the end of the push {F[late].mean():.2f} N -> contact {contact:.2f} N")
        out.update(rod_travel_mm=1000 * float(s.max()), bias_N=bias, bias_sd_N=bias_sd, contact_force_N=contact, force_end_N=float(F[late].mean()))
    he = json.loads((ROOT / "camera/calibration/handeye.json").read_text())
    T_fc = np.array(he["T_flange_cam"])
    D = np.array(json.loads((ROOT / "camera/calibration/reconstruction_globals.json").read_text())["globals"]["hand_eye_matrix"])
    T_fc = T_fc @ D
    if (run / "before.npz").exists() and (run / "after.npz").exists():
        a, b = marker_centres(run / "before.npz", T_fc), marker_centres(run / "after.npz", T_fc)
        lat = np.cross([0, 0, 1.0], d)
        rows = []
        for i in sorted(set(a) & set(b)):
            dv = b[i][1] - a[i][1]
            rows.append((i, 1000 * float(dv @ d), 1000 * float(dv @ lat), 1000 * float(dv[2]), max(a[i][2], b[i][2])))
        print("marker  along-push[mm]  lateral[mm]  vertical[mm]  frame sd[mm]")
        for r in rows:
            print(f"{r[0]:5d}  {r[1]:12.2f}  {r[2]:11.2f}  {r[3]:12.2f}  {r[4]:9.2f}")
        out["displacements"] = [dict(marker=r[0], along_mm=r[1], lateral_mm=r[2], vertical_mm=r[3], sd_mm=r[4]) for r in rows]
    (run / "analysis.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
