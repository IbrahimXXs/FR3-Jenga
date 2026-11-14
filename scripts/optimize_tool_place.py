"""Where to put the tool socket: every spot on a grid of the table is tried in the twin with the tower at its (new) place.

    python scripts/optimize_tool_place.py --tower-dist 0.46            # ranks the spots, checks the scan tour for the best, draws a map

A spot qualifies when (1) the tool can be picked up there (vertical grasp line of the handle, any of four handle turns, collision-free) and
its marker can be looked at from above, (2) it keeps 25 cm from the tower (the push approach lines, the far-side grasps, the stacking and the
scan all happen within that), (3) the scan tour still plans with the tool standing there (checked for the best spots). Among those, the cost
is the arm's joint travel between the pose above the tool and the poses it works in at the tower (near side, far side, top): every pick-up
and return pays it. Writes results/tool-view/placement_study.{json,png}.
"""
import argparse
import json
import math
import multiprocessing as mp
import runpy
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

GRASP_TCP_Z = 0.2241
CUBE_TOP = 0.2381


def config_for(tower_dist, tool_xy=None, tool_yaw=0.0):
    from fr_jenga.survey import SurveyConfig

    cfg = SurveyConfig.from_dict(json.loads((ROOT / "configs" / "survey-real.json").read_text()))
    cfg = replace(cfg, scene=replace(cfg.scene, robot_base_position=(-tower_dist, 0.0, cfg.scene.robot_base_position[2])))
    if tool_xy is not None:
        cfg = replace(cfg, tool_stand=replace(cfg.tool_stand, enabled=True, x=float(tool_xy[0]), y=float(tool_xy[1]), cube_top=CUBE_TOP, marker_yaw_deg=tool_yaw))
    return cfg


def world_for(cfg):
    from fr_jenga.survey import SurveyWorld

    return SurveyWorld(replace(cfg, hand=replace(cfg.hand, tool=True, gripper_width=0.080)), Path(tempfile.mkdtemp()))


_P19 = None


def p19():
    global _P19
    if _P19 is None:
        _P19 = runpy.run_path(str(ROOT / "franka" / "19_push_tool.py"), run_name="lib")
    return _P19


def tcp_ik(world, tcp, R_WH, seed):
    g = p19()
    cam = world.config.camera
    R_WF = R_WH @ g["R_FH"].T
    p_F = np.asarray(tcp) - 0.1034 * R_WH[:, 2]
    return g["precise_ik"](world, p_F + R_WF @ np.asarray(cam.mount_position) + np.asarray(world.config.scene.robot_base_position),
                           R_WF @ cam.mount_rotation(), seed)


HOME = np.array([0, -0.3, 0, -2.0, 0, 1.8, 0.785])


def work_poses(world, tower_dist):
    """Joints the arm works in at the tower: camera looking at the near side (layers 5 and 12), at the far side, and down at the top."""
    base = np.asarray(world.config.scene.robot_base_position)
    h = world.config.scene.block_dimensions[2]
    out = []
    rng = np.random.default_rng(1)
    seeds = [HOME, *[HOME + rng.normal(0, 0.5, 7) for _ in range(30)]]
    c = np.array([tower_dist, 0.0])
    for name, p, v in (("near 5", [c[0] - 0.30, 0.0, 5.5 * h], [1, 0, 0]), ("near 12", [c[0] - 0.30, 0.0, 12.5 * h], [1, 0, 0]),
                       ("far", [c[0] + 0.10, 0.0, 14 * h + 0.15], [0.3, 0, -1]), ("top", [c[0] - 0.10, 0.0, 18 * h + 0.25], [0.35, 0, -1])):
        v = np.asarray(v, float) / np.linalg.norm(v)
        x = np.cross(v, [0, 0, 1.0])
        x = x / np.linalg.norm(x)
        R = np.column_stack([x, np.cross(v, x), v])
        q = world.solve_ik(np.asarray(p) + base, R, seeds)
        if q is not None:
            out.append((name, q))
    return out


def reference_poses(state_path, markers=(31, 47, 61, 73, 87, 97)):
    """The joints the arm really works in at the tower, from the robot code (franka/23_two_step.py) on a reconstructed tower at the new place:
    the start of the push line and the far-side grasp of a spread of blocks (layers 5-16)."""
    import argparse as _ap

    g = runpy.run_path(str(ROOT / "franka" / "23_two_step.py"), run_name="lib")
    X = g["extraction"]
    ts = g["TwoStep"](_ap.Namespace(ip=None, dry_run=True, state=str(state_path), look=False, extract=None, output=None, go_pre=False,
                                    plan_only=False, experiments=None, tool_in_hand=False, tip_cam_mm=None, snap_level=0))
    out = []
    for m in markers:
        if str(m // 2) not in ts.state["blocks"]:
            continue
        face, n, d, blk = ts.face_of(m)
        ts.stroke_world.set_tool_state("held")
        ts.stroke_world_for(blk["scene_block"])
        ts.arm.q = np.array(ts.pick["q_pre"])
        for back in (0.10, 0.15, 0.20):
            f = ts.plan_stroke(face, n, d, g["STANDOFF"] + 0.4 * X.BLOCK_LENGTH, back=back)
            if f is not None:
                out.append((f"push {m}", f[1][0]))
                break
        ts.stroke_world.set_tool_state("standing")
        ts.stroke_world.set_gripper(0.08)
        face0, nf, _, _ = ts.face_of(m ^ 1)
        fface = face0 + nf * 0.4 * X.BLOCK_LENGTH
        rng = np.random.default_rng(0)
        seeds = [HOME, *[HOME + rng.normal(0, 0.6, 7) for _ in range(40)]]
        for tilt in (0, 15, 25, 35):
            R = ts.grasp_rotation(nf, tilt, -1.0)
            grasp = fface - nf * 0.024 + np.array([0, 0, g["Z_UP"]])
            q = next((q for q in (ts.tcp_ik(grasp, R, sd) for sd in seeds) if q is not None and not ts.stroke_world.collisions(q)), None)
            if q is not None:
                out.append((f"grasp {m ^ 1}", q))
                break
    return out


REFS = None


def evaluate(a):
    """One spot: (x, y) -> dict(ok, why, cost, q_pre)."""
    x, y, tower_dist, refs = a
    try:
        best = None
        for yaw in (0.0, 45.0):  # the handle's turn: square, so 0 and 45 cover the cases
            cfg = config_for(tower_dist, (x, y), yaw)
            world = world_for(cfg)
            world.set_tool_state("standing", collide_standing=False)
            world.set_gripper(0.065)
            g = p19()
            rng = np.random.default_rng(2)
            seeds = [HOME, *[HOME + rng.normal(0, 0.6, 7) for _ in range(25)]]
            for k in range(4):
                ang = math.radians(yaw) + k * math.pi / 2
                ax = np.array([math.cos(ang), math.sin(ang), 0.0])
                R = np.column_stack([np.cross(ax, [0, 0, -1.0]), ax, [0, 0, -1.0]])
                q_g = next((q for q in (tcp_ik(world, (x, y, GRASP_TCP_Z), R, sd) for sd in seeds) if q is not None and not world.collisions(q)), None)
                if q_g is None:
                    continue
                qs, qp, ok = [], q_g, True
                for hh in np.arange(0.0, 0.1201, 0.004):
                    q = tcp_ik(world, (x, y, GRASP_TCP_Z + hh), R, qp)
                    if q is None or np.max(np.abs(q - qp)) > 0.08 or world.collisions(q):
                        ok = False
                        break
                    qp = q
                if not ok:
                    continue
                if best is None or float(np.max(np.abs(qp - HOME))) < best[1]:
                    best = (qp, float(np.max(np.abs(qp - HOME))), world)
            if best is not None:
                break
        if best is None:
            return dict(x=x, y=y, ok=False, why="no clean grasp line")
        q_pre, _, world = best
        # the marker seen from 25 cm above
        base = np.asarray(world.config.scene.robot_base_position)
        R_cam = np.column_stack([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
        view = None
        for roll in np.radians(np.arange(0, 360, 45)):
            Rz = np.array([[math.cos(roll), -math.sin(roll), 0], [math.sin(roll), math.cos(roll), 0], [0, 0, 1.0]])
            view = world.solve_ik(np.array([x, y, CUBE_TOP + 0.25]) + base, Rz @ R_cam, [q_pre, HOME])
            if view is not None:
                break
        if view is None:
            return dict(x=x, y=y, ok=False, why="marker cannot be looked at from above")
        poses = [(nm, np.asarray(q)) for nm, q in refs]
        travel = [float(np.max(np.abs(q - q_pre))) for _, q in poses]
        return dict(x=x, y=y, ok=True, cost=float(np.mean(travel)), travel={n: t for (n, _), t in zip(poses, travel)}, q_pre=q_pre.tolist())
    except Exception as exc:  # noqa: BLE001
        return dict(x=x, y=y, ok=False, why=f"{type(exc).__name__}: {exc}"[:120])


def scan_ok(a):
    """Does the scan tour plan with the tool standing at (x, y)? -> (x, y, ok, message)."""
    x, y, tower_dist, refs = a
    from fr_jenga.padding import padded_tower_boxes
    from fr_jenga.scan import plan_tour

    cfg = config_for(tower_dist, (x, y))
    sc = cfg.scene
    cx, cy = sc.tower_xy[0] - sc.robot_base_position[0], sc.tower_xy[1] - sc.robot_base_position[1]
    boxes = padded_tower_boxes(cx, cy, sc.tower_yaw, sc.block_dimensions[0] / 2, 0.10, 18 * sc.block_dimensions[2] + 0.06 + 0.05)
    cfg = replace(cfg, planning=replace(cfg.planning, keep_out=(*cfg.planning.keep_out, *boxes), views_per_marker=3))
    from fr_jenga.survey import SurveyWorld

    world = SurveyWorld(cfg, Path(tempfile.mkdtemp()))
    try:
        e = evaluate((x, y, tower_dist, refs))
        q0 = np.array(e["q_pre"]) if e.get("ok") else HOME
        tour = plan_tour(world, cfg, q0, tower_present=True)
        return x, y, True, f"{len(tour.viewpoints) if hasattr(tour, 'viewpoints') else '?'} viewpoints"
    except Exception as exc:  # noqa: BLE001
        return x, y, False, str(exc)[:100]


def draw(results, tower_dist, best, path):
    import cv2

    S, W = 600, 900  # px per metre, image size
    img = np.full((W, W, 3), 245, np.uint8)
    base_px = np.array([W // 2, W - 60])  # robot base near the bottom; robot x points up the picture, y to the left

    def px(x, y):
        return int(base_px[0] - y * S), int(base_px[1] - x * S)

    for r in np.arange(0.3, 0.81, 0.1):
        cv2.circle(img, px(0, 0), int(r * S), (215, 215, 215), 1)
        cv2.putText(img, f"{r:.1f} m", (px(r, 0)[0] + 4, px(r, 0)[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    costs = [r["cost"] for r in results if r.get("ok")]
    lo, hi = (min(costs), max(costs)) if costs else (0, 1)
    for r in results:
        p = px(r["x"], r["y"])
        if not r.get("ok"):
            cv2.circle(img, p, 4, (190, 190, 190), -1)
            continue
        f = (r["cost"] - lo) / max(hi - lo, 1e-6)
        col = (int(60 + 120 * f), int(200 - 140 * f), int(60 + 180 * f))
        cv2.circle(img, p, 9, col, -1)
    # tower (yaw 45 deg square of 152 mm) and robot base
    c = np.array([tower_dist, 0.0])
    half = 0.076
    corners = [c + np.array([math.cos(a), math.sin(a)]) * half * math.sqrt(2) for a in np.radians([0, 90, 180, 270])]
    cv2.fillPoly(img, [np.array([px(*k) for k in corners], np.int32)], (60, 110, 200))
    cv2.putText(img, "tower", (px(*c)[0] - 20, px(*c)[1] + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 90, 170), 2)
    cv2.circle(img, px(0, 0), 14, (40, 40, 40), -1)
    cv2.putText(img, "robot base", (px(0, 0)[0] - 40, px(0, 0)[1] + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1)
    for k, b in enumerate(best[:3]):
        p = px(b["x"], b["y"])
        cv2.circle(img, p, 14, (0, 0, 0), 2)
        cv2.putText(img, f"#{k + 1} ({100 * b['x']:.0f}, {100 * b['y']:.0f}) cm", (p[0] + 16, p[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    cv2.putText(img, "top view: robot x points UP the picture, y to the LEFT; green = short trips, red = long; grey = not possible",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.imwrite(str(path), img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tower-dist", type=float, default=0.46)
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--scan-check", nargs=2, type=float, metavar=("X", "Y"), help=argparse.SUPPRESS)
    ap.add_argument("--max-radius", type=float, default=0.60, help="spots further from the base are near the arm's reach limit")
    ap.add_argument("--min-tower", type=float, default=0.30, help="spots must keep this far from the tower centre")
    ap.add_argument("--ref-state", default=str(ROOT / "results" / "tool-view" / "tower_46cm_45deg_reference_state.json"),
                    help="a reconstructed tower moved to the new place (the reference poses are computed on it)")
    args = ap.parse_args()
    if args.scan_check:  # one scan-tour check in its own process (the tour planner starts processes of its own)
        x, y, good, msg = scan_ok((args.scan_check[0], args.scan_check[1], args.tower_dist, []))
        print("SCAN", "OK" if good else "BLOCKED", msg, flush=True)
        return
    c = np.array([args.tower_dist, 0.0])
    grid = []
    for x in np.arange(-0.35, 0.60, args.step):
        for y in np.arange(-0.60, 0.601, args.step):
            r = math.hypot(x, y)
            if 0.30 <= r <= 0.72 and np.linalg.norm(np.array([x, y]) - c) >= 0.25:
                grid.append((round(float(x), 3), round(float(y), 3), args.tower_dist))
    refs = [(nm, q.tolist()) for nm, q in reference_poses(args.ref_state)]
    print(f"{len(grid)} spots on the table to try (tower at {100 * args.tower_dist:.0f} cm); {len(refs)} reference poses at the tower: "
          f"{[nm for nm, _ in refs]}", flush=True)
    grid = [(*g, refs) for g in grid]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(evaluate, grid, chunksize=1)
    ok = sorted((r for r in results if r.get("ok")), key=lambda r: r["cost"])
    print(f"{len(ok)} spots allow the pick-up and the marker look", flush=True)
    ok = [r for r in ok if math.hypot(r["x"], r["y"]) <= args.max_radius and math.hypot(r["x"] - c[0], r["y"] - c[1]) >= args.min_tower
          and math.hypot(r["x"], r["y"]) >= 0.35]
    print(f"{len(ok)} of them within {100 * args.max_radius:.0f} cm of the base and {100 * args.min_tower:.0f} cm from the tower", flush=True)
    import subprocess

    procs = [(r, subprocess.Popen([sys.executable, __file__, "--tower-dist", str(args.tower_dist), "--scan-check", str(r["x"]), str(r["y"])],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)) for r in ok[:8]]
    scan = {}
    for r, pr in procs:
        out = pr.communicate()[0]
        line = next((ln for ln in out.splitlines() if ln.startswith("SCAN")), "SCAN BLOCKED " + out[-120:].replace("\n", " "))
        scan[(r["x"], r["y"])] = (line.split()[1] == "OK", line[len("SCAN OK "):])
    best = [dict(r, scan=scan[(r["x"], r["y"])][1]) for r in ok[:8] if scan.get((r["x"], r["y"]), (False,))[0]]
    for r in ok[:8]:
        good, msg = scan[(r["x"], r["y"])]
        print(f"  ({100 * r['x']:5.0f}, {100 * r['y']:5.0f}) cm: joint travel to the tower poses {r['cost']:.2f} rad (mean of "
              f"{', '.join(f'{k} {v:.2f}' for k, v in r['travel'].items())}); scan tour {'OK' if good else 'BLOCKED: ' + msg}", flush=True)
    out = ROOT / "results" / "tool-view"
    (out / "placement_study.json").write_text(json.dumps(dict(tower_dist=args.tower_dist, best=best, all=results), indent=1))
    draw(results, args.tower_dist, best, out / "placement_study.png")
    print(f"best: {[(round(100 * b['x']), round(100 * b['y'])) for b in best[:3]]} cm; map: {out / 'placement_study.png'}", flush=True)


if __name__ == "__main__":
    main()
