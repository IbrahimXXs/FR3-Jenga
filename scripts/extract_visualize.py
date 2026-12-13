"""Pictures of one extraction decision: the reconstructed tower as the twin sees it, and the imagined extractions behind the choice.

    python scripts/extract_visualize.py --session real8 --state results/calibration/states/state_148.json --chosen 95 --compare 75
    python scripts/extract_visualize.py --session real8 --top 3      # the best three candidates of the latest round, side by side

Writes to results/extraction/<session>/vis/: ``tower_<state>.png`` (the twin of the reconstruction from four sides; the chosen block green, blocks
outside the calibrated domain red, candidates excluded because they touch them orange, the real scan image next to it) and
``imagine_<state>.mp4`` (the chosen block and the comparison block pushed out in the twin side by side, with the forecast numbers of the
round; the slow part at 4x speed, the fast part slowed down 3x).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fr_jenga import extraction as X  # noqa: E402
from fr_jenga.calibration import PushSim, PushSpec  # noqa: E402
from fr_jenga.survey import SurveyConfig  # noqa: E402

BASE = SurveyConfig.from_dict(json.loads((ROOT / "configs/survey-real.json").read_text())).scene
GREEN, RED, ORANGE, GREY = (0.2, 0.8, 0.3, 1), (0.9, 0.15, 0.15, 1), (1.0, 0.55, 0.1, 1), (0.55, 0.55, 0.6, 1)


def label(img, text, org, scale=0.7, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1 if scale < 0.6 else 2, cv2.LINE_AA)


def push_sim(state, marker, particle, extract=True, level=0):
    """The PushSim of an imagined extraction exactly as ``extraction.imagine`` builds it, plus the rod path."""
    face, n, blk = X.face_geometry(state, marker)
    d = -n
    scene, names = X.build_scene(state, particle, BASE)
    cx, cy = state["tower"]["center_base_xy_m"]
    shift = np.array([-cx, -cy, BASE.robot_base_position[2]])
    lv = X.SNAP_LEVELS[level]  # as extraction.imagine
    length = X.STANDOFF + X.BLOCK_LENGTH + lv["overshoot"]
    s = X.two_speed_profile(length, switch=X.STANDOFF + X.BLOCK_LENGTH / 2, v2=lv["v_fast"], a2=lv["a_fast"], a_brake=lv["a_brake"])
    t = np.arange(len(s)) * 0.001
    spec = PushSpec(target=names[marker // 2], direction=d, tip_start=face + n * X.STANDOFF + shift, s=s, t=t)
    freeze, keep = max(0, blk["layer"] - 2), X.sticking_out_layers(state)  # as extraction.imagine
    sim = PushSim(scene, spec, freeze_below=freeze, keep_dynamic=keep)
    skip = max(0.0, sim.face_distance() - 0.006)
    return PushSim(scene, spec.trimmed(skip), freeze_below=freeze, keep_dynamic=keep), names, d


def colour(sim, names, state, chosen_block=None, abnormal=(), excluded=()):
    inv = {v: k for k, v in names.items()}
    for nm in sim.names:
        g = sim.model.geom(f"{nm}_geom").id
        n = inv.get(nm)
        if n == chosen_block:
            sim.model.geom_rgba[g] = GREEN
        elif n in abnormal:
            sim.model.geom_rgba[g] = RED
        elif n in excluded:
            sim.model.geom_rgba[g] = ORANGE


def camera_for(sim, d, elevation=-12.0, distance=0.75, side=90.0):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    b = sim.model.body(sim.spec.target).id
    mujoco.mj_forward(sim.model, sim.data)
    cam.lookat = sim.data.xpos[b].copy()
    cam.lookat[2] = sim.data.xpos[b][2] - 0.02
    cam.azimuth = math.degrees(math.atan2(d[1], d[0])) + side
    cam.elevation, cam.distance = elevation, distance
    return cam


def tower_image(state, particle, chosen, out, scan_dir=None):
    abnormal = X.abnormal_blocks(state)
    excluded = {int(m) // 2 for m in range(108) if str(m // 2) in state["blocks"] and X.front_marker(state["blocks"][str(m // 2)]) == m
                and X.hazards(state, m, abnormal)}
    sim, names, d = push_sim(state, chosen, particle)
    colour(sim, names, state, chosen // 2, abnormal, excluded)
    mujoco.mj_forward(sim.model, sim.data)
    tiles = []
    with mujoco.Renderer(sim.model, 480, 640) as r:
        for k, az in enumerate((0, 90, 180, 270)):
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat = np.array([0.0, 0.0, BASE.robot_base_position[2] + 0.27])
            cam.distance, cam.elevation = 1.05, -15
            cam.azimuth = math.degrees(math.atan2(d[1], d[0])) + az
            r.update_scene(sim.data, camera=cam)
            img = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
            label(img, ["seen from the robot", "from the right", "from behind", "from the left"][k], (10, 25))
            tiles.append(img)
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    head = np.zeros((90, grid.shape[1], 3), np.uint8)
    b = state["blocks"][str(chosen // 2)]
    label(head, f"twin of the reconstruction ({len(state['blocks'])} blocks): green = chosen block {chosen // 2} (layer {b['layer']}, marker {chosen})", (10, 30), 0.65, (120, 255, 140))
    label(head, "red = outside the calibrated domain: " + ("; ".join(abnormal.values()) or "none"), (10, 55), 0.55, (120, 120, 255))
    label(head, f"orange = not pulled because they touch it: blocks {sorted(excluded) or '-'}", (10, 80), 0.55, (90, 170, 255))
    img = np.vstack([head, grid])
    if scan_dir and (Path(scan_dir) / "reconstruction/overlay_view_01.png").exists():
        real = [cv2.imread(str(Path(scan_dir) / f"reconstruction/overlay_view_{v}.png")) for v in ("01", "10", "19")]
        real = [cv2.resize(x, (img.shape[1] // 3, int(x.shape[0] * (img.shape[1] // 3) / x.shape[1]))) for x in real if x is not None]
        if real:
            strip = np.hstack(real)
            strip = cv2.resize(strip, (img.shape[1], int(strip.shape[0] * img.shape[1] / strip.shape[1])))
            label(strip, f"the real scan ({Path(scan_dir).name}) with the detected markers", (10, 25))
            img = np.vstack([img, strip])
    cv2.imwrite(str(out), img)
    return out


def frames_of(state, marker, particle, size=(480, 640), highlight=None, level=0):
    """Rendered frames of the imagined extraction: every 0.25 s of the slow part (4x when played at 15 fps... see main), every 1/45 s of the fast
    part, and 2 s of settling at the end."""
    sim, names, d = push_sim(state, marker, particle, level=level)
    abnormal = X.abnormal_blocks(state)
    colour(sim, names, state, marker // 2, abnormal)
    m, dt, sp = sim.model, sim.data, sim.spec
    step = m.opt.timestep
    mujoco.mj_resetData(m, dt)
    mujoco.mj_forward(m, dt)
    for _ in range(int(0.6 / step)):
        dt.qpos[sim.slide_qadr], dt.qvel[sim.slide_dof] = 0.0, 0.0
        mujoco.mj_step(m, dt)
    switch = X.STANDOFF + X.BLOCK_LENGTH / 2 - (sp.s[0] if len(sp.s) else 0.0)
    cam = camera_for(sim, d)
    out, next_t, forces = [], 0.0, []
    with mujoco.Renderer(m, *size) as r:
        T = sp.t[-1]
        for k in range(int(T / step) + int(2.0 / step)):
            tk = k * step
            if tk <= T:
                s = float(np.interp(tk, sp.t, sp.s))
                v = float((np.interp(tk + step, sp.t, sp.s) - s) / step)
            else:
                s, v = float(sp.s[-1]), 0.0
            dt.qpos[sim.slide_qadr], dt.qvel[sim.slide_dof] = s, v
            mujoco.mj_step(m, dt)
            if tk >= next_t:
                fast = v > 1.5 * X.V_SLOW
                forces.append(sim.pusher_force())
                r.update_scene(dt, camera=cam)
                img = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
                label(img, f"t {tk:5.1f} s  rod {1000 * v:5.1f} mm/s  force {forces[-1]:5.1f} N", (10, size[0] - 15), 0.55)
                out.append(img)
                next_t = tk + (1 / 45 if fast else (0.25 if tk <= T else 1 / 15))
    return out


def latest_forecast(session):
    """(state path, forecast table) of the latest round in <session>/log.jsonl."""
    last = None
    for line in (session / "log.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("event") == "forecast" and r.get("state"):
            last = r
    if last is None:
        raise SystemExit("no forecast in the session log yet")
    return ROOT / "results/calibration/states" / last["state"], last["table"]


def _clip(a):
    state, m, particle, level, head, rank = a
    f = frames_of(state, m, particle, level=level)
    colour_head = (120, 255, 140) if rank == 0 else (120, 200, 255)
    for img in f:
        label(img, head[0], (10, 25), 0.6, colour_head)
        label(img, head[1], (10, 50), 0.45)
        label(img, head[2], (10, 72), 0.45)
    return f


def top_videos(session, n=3):
    """The ``n`` lowest-risk candidates of the latest round, imagined with the most likely twin of the belief, side by side in one video."""
    state_path, table = latest_forecast(session)
    state = json.loads(state_path.read_text())
    belief = X.Belief.load(session / "belief.json")
    particle = belief.particles[int(np.argmax(belief.weights))]
    order = sorted((m for m, v in table.items() if v.get("valid")), key=lambda m: table[m]["risk"])[:n]
    jobs = []
    for rank, m in enumerate(order):
        v, b = table[m], state["blocks"][str(int(m) // 2)]
        lvl = int(v.get("level", 0))
        head = (f"#{rank + 1}: marker {m} (layer {b['layer']}, slot {b['slot']})" + (f", snap level {lvl}" if lvl else ""),
                f"risk {v['risk']:.0f}  P(collapse) {v['p_collapse']:.2f}  P(not out) {v['p_not_removed']:.2f}  peak {v['peak_force_N']:.1f} N",
                ("touches a misplaced block" if v.get("hazard") else "no misplaced block touched"))
        jobs.append((state, int(m), particle, lvl, head, rank))
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(len(jobs)) as pool:  # spawn: forked workers hang on the OpenGL context of the parent
        clips = pool.map(_clip, jobs)
    k = max(len(c) for c in clips)
    clips = [c + [c[-1]] * (k - len(c)) for c in clips]
    vis = session / "vis"
    vis.mkdir(exist_ok=True)
    path = vis / f"top{n}_{state_path.stem}_{time.strftime('%H%M%S')}.mp4"
    h, w = clips[0][0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (w * len(clips), h))
    for i in range(k):
        vw.write(np.hstack([c[i] for c in clips]))
    vw.release()
    path = to_h264(path)
    print(path, k, "frames", flush=True)
    return path


def to_h264(path):
    """Re-encode to H.264 (browsers do not play OpenCV's mp4v); returns the playable file, or the original if ffmpeg is missing."""
    import shutil
    import subprocess

    ff = shutil.which("ffmpeg")
    if not ff:
        return path
    out = path.with_name(path.stem + "_web.mp4")
    r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(out)], capture_output=True, text=True)
    if r.returncode != 0 or not out.exists():
        print("ffmpeg failed:", r.stderr[-300:], flush=True)
        return path
    path.unlink()  # the mp4v intermediate (this one file)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--state")
    ap.add_argument("--chosen", type=int)
    ap.add_argument("--top", type=int, help="render the best N candidates of the latest round side by side (no --state/--chosen needed)")
    ap.add_argument("--tower", action="store_true", help="with --top: also the tower picture of the latest round (the best candidate in green)")
    ap.add_argument("--compare", type=int, help="a marker the round did not choose, shown next to the chosen one")
    ap.add_argument("--scan-dir")
    args = ap.parse_args()
    session = ROOT / "results/extraction" / args.session
    if args.top or args.tower:
        state_path, table = latest_forecast(session)
        if args.tower:
            state = json.loads(state_path.read_text())
            belief = X.Belief.load(session / "belief.json")
            particle = belief.particles[int(np.argmax(belief.weights))]
            best = sorted((m for m, v in table.items() if v.get("valid")), key=lambda m: table[m]["risk"])[0]
            (session / "vis").mkdir(exist_ok=True)
            print(tower_image(state, particle, int(best), session / "vis" / f"tower_{state_path.stem}.png", args.scan_dir), flush=True)
        if args.top:
            top_videos(session, args.top)
        return
    vis = session / "vis"
    vis.mkdir(exist_ok=True)
    state_path = Path(args.state)
    state = json.loads(state_path.read_text())
    belief = X.Belief.load(session / "belief.json")
    particle = belief.particles[int(np.argmax(belief.weights))]
    table = {}
    for line in (session / "log.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("event") == "forecast" and r.get("state") == state_path.name:
            table = r["table"]
    print(tower_image(state, particle, args.chosen, vis / f"tower_{state_path.stem}.png", args.scan_dir))
    sides = [args.chosen] + ([args.compare] if args.compare else [])
    clips = []
    for m in sides:
        f = frames_of(state, m, particle)
        s = table.get(str(m), {})
        b = state["blocks"][str(m // 2)]
        head = (f"{'CHOSEN' if m == args.chosen else 'not chosen'}: block {m // 2} (layer {b['layer']}, marker {m})",
                f"forecast: risk {s.get('risk', float('nan')):.1f}, P(collapse) {s.get('p_collapse', float('nan')):.2f}, peak {s.get('peak_force_N', float('nan')):.1f} N, disturbance {s.get('disturbance_mm', float('nan')):.1f}"
                + (f"; touches {s['hazard'][0].split(' (')[0]}" if s.get("hazard") else ""))
        for img in f:
            label(img, head[0], (10, 25), 0.65, (120, 255, 140) if m == args.chosen else (120, 170, 255))
            label(img, head[1], (10, 50), 0.5)
        clips.append(f)
    n = max(len(c) for c in clips)
    clips = [c + [c[-1]] * (n - len(c)) for c in clips]
    path = vis / f"imagine_{state_path.stem}.mp4"
    h, w = clips[0][0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (w * len(clips), h))
    for i in range(n):
        vw.write(np.hstack([c[i] for c in clips]))
    vw.release()
    cv2.imwrite(str(vis / f"imagine_{state_path.stem}_last.png"), np.hstack([c[-1] for c in clips]))
    print(path, n, "frames")


if __name__ == "__main__":
    main()
