#!/usr/bin/env python
"""Clips for the "motion planning and control" part of the demo video.

    /Users/ibrahim/miniconda3/envs/fr-jenga/bin/python submission/video/render_planning_control.py            # all three clips
    python submission/video/render_planning_control.py --only tree path                                         # some of them
    python submission/video/render_planning_control.py --test /tmp/frames                                       # a few stills to check the view

    assets/sim/plan_tree.mp4            SIMULATION (planning world). RRT-Connect searching a free move: the two trees grow node by node
                                        in the order the planner created them, start tree blue, goal tree orange. Each edge is drawn
                                        between the hand positions (TCP) of its two joint configurations.
    assets/sim/plan_path.mp4            SIMULATION. The trees fade, the solution path is highlighted, the shortened path is drawn in green,
                                        then the arm moves along it with the timing of ``fr_jenga.dual.build_trajectory``
                                        (rest-to-rest quintic between waypoints, 15 % of the joint limits), uniformly compressed in time.
    assets/plots/control_real_push.mp4  REAL ROBOT, logged data: the 10 mm probe of marker 55 in session lf1213
                                        (results/calibration/runs/20261213-161241-m55/push.csv, about 12 Hz): measured joint motion,
                                        tracking error against the 0.08 rad abort limit, change of the external-force estimate against
                                        the 17 N stop limit of a push.

The planning world is the one the robot plans in: ``scripts/plan_tool_pick.build_world`` (a ``fr_jenga.survey.SurveyWorld`` with
configs/survey-real.json: FR3, Franka Hand, wrist camera, table, tool stand) holding the 54-block tower of the real scan
results/calibration/states/state_231.json, with the tower's padded keep-out (``fr_jenga.padding.padded_tower_boxes``, 5 cm) and
the wall behind the robot as obstacles. Start and goal are two viewpoints of a real scan tour (results/scan-data-923/dataset.json):
one on each side of the tower, so the straight joint-space segment runs through the keep-out and the planner has to go round.

The planner is the project's own RRT-Connect, ``fr_jenga.survey.plan_path``, copied here line for line with one addition: every
node is recorded with its parent, its tree and its order of creation (OMPL, which the robot uses for the same job, has no macOS
wheel). The path is shortened by the same ``fr_jenga.survey._shortcut``.

Drawn for the viewer and NOT part of the planner: the keep-out is shown as one translucent rotated box (the planner uses 16
axis-aligned slices of the same footprint); the wall behind the robot is not drawn; the goal configuration is shown as a faint
ghost; tree edges are straight lines between hand positions although the planner connects configurations in joint space; the
shortened path and the hand's trace are drawn through the hand positions of the interpolated configurations.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

W, H, FPS = 1920, 1080, 30
FFMPEG = "/opt/homebrew/bin/ffmpeg"
STATE = "results/calibration/states/state_231.json"
SCAN = "results/scan-data-923/dataset.json"
PUSH = "results/calibration/runs/20261213-161241-m55"
TOWER_PAD = 0.05
TCP = np.array([0.0, 0.0, 0.1034])  # fingertip centre in the hand frame


def rgb(h, a=1.0, scale=1.0):
    h = h.lstrip("#")
    return (scale * int(h[0:2], 16) / 255, scale * int(h[2:4], 16) / 255, scale * int(h[4:6], 16) / 255, a)


LINE_SCALE = 0.60  # emissive lines also catch the scene's light: without this their colours wash out towards white


BLUE, ORANGE, GREEN, WHITE, GOLD = "#4da3ff", "#ffa34d", "#3ddc84", "#f2f5f7", "#ffd166"
SKY = ((0.085, 0.092, 0.105), (0.15, 0.16, 0.18))
TABLE = (0.27, 0.29, 0.32, 1.0)


# ------------------------------------------------------------------------------------------------ planning world
def build_world():
    """(world, padded footprint half side, keep-out top) for the scanned tower of STATE."""
    from fr_jenga.padding import padded_tower_boxes
    from fr_jenga.survey import SurveyConfig

    state = json.loads((ROOT / STATE).read_text())
    config = SurveyConfig.from_dict(json.loads((ROOT / "configs" / "survey-real.json").read_text()))
    cx, cy = state["tower"]["center_base_xy_m"]
    yaw = math.radians(state["tower"]["yaw_deg"])
    sc = config.scene
    half = sc.block_dimensions[0] / 2
    top = float(state["tower"].get("riser_m", 0.0)) + 18 * state["tower"]["layer_height_m"] + 0.06 + TOWER_PAD / 2  # as franka/14_capture_scan.py
    boxes = padded_tower_boxes(cx, cy, yaw, half, TOWER_PAD, top)
    build = runpy.run_path(str(ROOT / "scripts" / "plan_tool_pick.py"), run_name="plan_tool_pick")["build_world"]
    world, _ = build(config, state, boxes, config.planning.clearance, hand=config.hand)
    return world, half + TOWER_PAD, top


def rrt_connect(world, start, goal, *, iterations=4000, step=0.2, seed=0):
    """``fr_jenga.survey.plan_path`` with a record of every node: (tree, index in its tree, parent index), in creation order."""
    from fr_jenga.survey import _shortcut

    rng = np.random.default_rng(seed)
    margin = world.config.planning.joint_margin
    lo, hi = world.lo + margin, world.hi - margin
    trees = [[start], [goal]]
    parents = [[-1], [-1]]
    order = []

    def extend(t, target):
        near = min(range(len(trees[t])), key=lambda i: float(np.linalg.norm(trees[t][i] - target)))
        delta = target - trees[t][near]
        new = trees[t][near] + delta * min(1.0, step / max(float(np.linalg.norm(delta)), 1e-9))
        if not world.segment_free(trees[t][near], new, step=0.05):
            return None
        trees[t].append(new)
        parents[t].append(near)
        order.append((t, len(trees[t]) - 1, near))
        return len(trees[t]) - 1

    for i in range(iterations):
        a, b = i % 2, 1 - i % 2
        node = extend(a, rng.uniform(lo, hi))
        if node is None:
            continue
        while True:  # greedily connect the other tree toward the new node
            other = extend(b, trees[a][node])
            if other is None:
                break
            if float(np.linalg.norm(trees[b][other] - trees[a][node])) < 1e-9:
                chain = []
                for tree, parent, index in ((a, parents[a], node), (b, parents[b], other)):
                    branch = []
                    while index != -1:
                        branch.append(trees[tree][index])
                        index = parent[index]
                    chain.append(branch)
                forward, backward = (chain[0], chain[1]) if a == 0 else (chain[1], chain[0])
                raw = forward[::-1] + backward
                return dict(trees=trees, parents=parents, order=order, raw=raw, short=_shortcut(world, list(raw), rng), iterations=i + 1)
    return None


def tcp(world, q):
    world.set_q(np.asarray(q, float))
    b = world.model.body("fh_hand").id
    return world.data.xpos[b] + world.data.xmat[b].reshape(3, 3) @ TCP


def polyline(world, waypoints, step=0.02):
    """Hand positions along straight joint-space segments between the waypoints."""
    pts = []
    for a, b in zip(waypoints, waypoints[1:]):
        n = max(2, int(math.ceil(np.max(np.abs(np.asarray(b) - np.asarray(a))) / step)) + 1)
        for s in np.linspace(0.0, 1.0, n)[(1 if pts else 0):]:
            pts.append(tcp(world, np.asarray(a) + (np.asarray(b) - np.asarray(a)) * s))
    return np.array(pts)


# ------------------------------------------------------------------------------------------------ drawing
class Scene:
    """A copy of the planning world's model for drawing: dark background, the robot posed by its seven joints."""

    def __init__(self, world, half, top):
        import mujoco

        self.world, self.half, self.top = world, half, top
        (r1, r2) = SKY
        sky = f'<texture type="skybox" builtin="gradient" rgb1="{r2[0]} {r2[1]} {r2[2]}" rgb2="{r1[0]} {r1[1]} {r1[2]}" width="256" height="1536"/>'
        m = mujoco.MjModel.from_xml_string(world.xml.replace("<asset>", "<asset>" + sky, 1))
        src = world.model
        assert m.ngeom == src.ngeom and m.nq == src.nq
        for name in ("geom_rgba", "geom_pos", "geom_quat", "geom_size", "body_pos", "body_quat"):  # what the world changed after compiling
            getattr(m, name)[:] = getattr(src, name)
        m.vis.global_.offwidth, m.vis.global_.offheight = 3840, 2400
        m.vis.quality.offsamples = 8
        m.vis.quality.shadowsize = 8192
        m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:], m.vis.headlight.specular[:] = 0.36, 0.55, 0.05
        m.vis.map.znear = 0.02
        m.geom_rgba[m.geom("floor").id, 3] = 0.0
        m.geom_rgba[m.geom("table").id] = TABLE
        rng = np.random.default_rng(3)
        for g in range(m.ngeom):
            nm = m.geom(g).name
            if nm.startswith("block_") and nm.endswith("_geom"):
                shade = 1.0 + 0.07 * rng.standard_normal()
                m.geom_rgba[g] = (min(1, 0.80 * shade), min(1, 0.61 * shade), min(1, 0.38 * shade), 1.0)
        self.model, self.data = m, mujoco.MjData(m)
        self.q0 = world.data.qpos.copy()
        base = m.body("fr3_link0").id
        robot = set()
        for body in range(m.nbody):
            p = body
            while p != 0:
                if p == base:
                    robot.add(body)
                p = int(m.body_parentid[p])
        self.robot_geoms = np.array([g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in robot])
        self.yaw = float(world.config.scene.tower_yaw)
        self.base_z = float(world.config.scene.table_top)
        self.renderer = mujoco.Renderer(m, H, W, max_geom=20000)

    def pose(self, q):
        import mujoco

        w = self.world
        self.data.qpos[:] = self.q0
        self.data.qpos[w.qadr] = q
        if w.finger_qadr:
            self.data.qpos[w.finger_qadr] = w.gripper_width / 2
        mujoco.mj_forward(self.model, self.data)

    def camera(self):
        import mujoco

        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat = np.array(CAMERA["lookat"], float)
        cam.azimuth, cam.elevation, cam.distance = CAMERA["azimuth"], CAMERA["elevation"], CAMERA["distance"]
        return cam

    # --- extra geoms (after update_scene) ---
    def line(self, a, b, colour, radius, alpha=1.0, emission=0.75):
        import mujoco

        scn = self.renderer.scene
        if scn.ngeom >= scn.maxgeom or float(np.linalg.norm(np.asarray(b) - np.asarray(a))) < 1e-6:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).reshape(9), np.asarray(rgb(colour, alpha, LINE_SCALE), np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, np.asarray(a, float), np.asarray(b, float))
        g.emission, g.specular, g.shininess = emission, 0.0, 0.0
        scn.ngeom += 1

    def dot(self, p, colour, radius, alpha=1.0):
        import mujoco

        scn = self.renderer.scene
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]), np.asarray(p, float), np.eye(3).reshape(9), np.asarray(rgb(colour, alpha, LINE_SCALE), np.float32))
        g.emission = 0.75
        scn.ngeom += 1

    def keep_out(self, alpha=1.0):
        """The padded tower keep-out as one translucent rotated box with its edges (display: the planner uses 16 slices of this footprint)."""
        import mujoco

        scn = self.renderer.scene
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        z0, z1 = self.base_z, self.base_z + self.top
        if scn.ngeom < scn.maxgeom:
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, np.array([self.half, self.half, (z1 - z0) / 2]), np.array([0.0, 0.0, (z0 + z1) / 2]), R.reshape(9),
                                np.asarray(rgb(GOLD, 0.085 * alpha), np.float32))
            g.emission = 0.5
            scn.ngeom += 1
        corners = [R @ np.array([sx * self.half, sy * self.half, 0.0]) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        for k in range(4):
            a, b = corners[k], corners[(k + 1) % 4]
            for z in (z0 + 0.002, z1):
                self.line(a + [0, 0, z], b + [0, 0, z], GOLD, 0.0016, 0.55 * alpha, emission=0.6)
            self.line(a + [0, 0, z0], a + [0, 0, z1], GOLD, 0.0016, 0.55 * alpha, emission=0.6)

    def render(self, q, extras=None):
        self.pose(q)
        self.renderer.update_scene(self.data, camera=self.camera())
        if extras is not None:
            extras(self)
        return self.renderer.render()

    def ghost(self, q):
        """(image, mask) of the robot at ``q``: blended faintly over the frames to show the goal configuration."""
        import mujoco

        img = self.render(q).copy()
        self.renderer.enable_segmentation_rendering()
        seg = self.render(q)
        self.renderer.disable_segmentation_rendering()
        mask = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[..., 0], self.robot_geoms)
        return img, mask

    def close(self):
        self.renderer.close()


def blend(img, ghost, alpha):
    if ghost is None or alpha <= 0:
        return img
    g, mask = ghost
    out = img.astype(np.float32)
    out[mask] = (1 - alpha) * out[mask] + alpha * g[mask].astype(np.float32)
    return out.astype(np.uint8)


class Video:
    def __init__(self, path, w=W, h=H):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.p = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                                   "-c:v", "libx264", "-preset", "slow", "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                                  stdin=subprocess.PIPE)
        self.n = 0

    def write(self, img):
        self.p.stdin.write(np.ascontiguousarray(img[..., :3], np.uint8).tobytes())
        self.n += 1

    def close(self):
        self.p.stdin.close()
        self.p.wait()
        print(f"{self.path.relative_to(ROOT)}: {self.n} frames, {self.n / FPS:.1f} s", flush=True)


def ease(f):
    f = min(1.0, max(0.0, f))
    return f * f * (3 - 2 * f)


# the view: the tower and its keep-out in front, the robot behind it, the start (left) and the goal (right) on either side; the whole tree
# and the whole motion stay between 150 px from the top and 170 px from the bottom of the picture (labels and subtitles go there)
CAMERA = dict(lookat=(-0.105, -0.09, 0.82), azimuth=165.0, elevation=-27.0, distance=1.78)
GHOST_ALPHA = 0.30


class Plan:
    """The search of one start-goal pair, with the hand position of every node."""

    def __init__(self, world, start, goal, seed):
        self.world, self.start, self.goal = world, np.asarray(start, float), np.asarray(goal, float)
        r = rrt_connect(world, self.start, self.goal, seed=seed)
        if r is None:
            raise SystemExit("no path for this seed")
        self.r = r
        self.pos = [[tcp(world, q) for q in tree] for tree in r["trees"]]
        self.raw_xyz = polyline(world, r["raw"])
        self.short_xyz = polyline(world, r["short"])

    def draw_tree(self, sc, upto, alpha=1.0, newest=4):
        """The first ``upto`` nodes of the search (creation order); the newest few edges brighter."""
        order = self.r["order"]
        for k, (t, i, parent) in enumerate(order[:upto]):
            fresh = upto - k <= newest
            sc.line(self.pos[t][parent], self.pos[t][i], BLUE if t == 0 else ORANGE, 0.0036 if fresh else 0.0027, alpha, emission=0.95 if fresh else 0.7)
            if fresh and alpha > 0.5:
                sc.dot(self.pos[t][i], WHITE, 0.0065)
        sc.dot(self.pos[0][0], BLUE, 0.016, alpha=max(alpha, 0.6))
        sc.dot(self.pos[1][0], ORANGE, 0.016, alpha=max(alpha, 0.6))


def draw_polyline(sc, pts, colour, radius, alpha=1.0, upto=1.0):
    n = max(2, int(round(upto * len(pts))))
    for a, b in zip(pts[:n - 1], pts[1:n]):
        sc.line(a, b, colour, radius, alpha, emission=0.9)


def clip_tree(sc: Scene, plan: Plan, path, seconds=11.0, intro=0.9, hold=1.4):
    v = Video(path)
    ghost = sc.ghost(plan.goal)
    total = len(plan.r["order"])
    n = int(round(seconds * FPS))
    n0, n1 = int(intro * FPS), n - int(hold * FPS)
    for k in range(n):
        if k < n0:
            f, upto = ease(k / max(1, n0 - 1)), 0
        else:
            f, upto = 1.0, min(total, int(math.ceil(total * (k - n0 + 1) / (n1 - n0))))

        def extras(s, f=f, upto=upto):
            s.keep_out(f)
            plan.draw_tree(s, upto)

        v.write(blend(sc.render(plan.start, extras), ghost, GHOST_ALPHA * f))
    v.close()


def clip_path(sc: Scene, plan: Plan, traj, path, seconds=8.5, t_raw=0.8, t_fade=0.8, t_short=0.9, tail=0.45):
    v = Video(path)
    ghost = sc.ghost(plan.goal)
    total = len(plan.r["order"])
    n = int(round(seconds * FPS))
    a, b, c = int(t_raw * FPS), int((t_raw + t_fade) * FPS), int((t_raw + t_fade + t_short) * FPS)
    move = n - c - int(tail * FPS)
    q_all = traj.q
    trace_all = np.array([tcp(sc.world, q) for q in q_all[::25]])  # the hand every 25 ms of the real trajectory
    for k in range(n):
        raw_alpha = ease(k / max(1, a - 1)) if k < a else (1.0 if k < b else max(0.0, 1.0 - ease((k - b) / max(1, c - b)) * 0.75))
        tree_alpha = 1.0 if k < a else max(0.16, 1.0 - 0.84 * ease((k - a) / max(1, b - a)))
        short_upto = 0.0 if k < b else ease((k - b) / max(1, c - b))
        if k < c:
            q, done = plan.start, 0.0
        else:
            done = min(1.0, (k - c) / max(1, move - 1))  # uniform compression of the quintic timing
            q = q_all[min(len(q_all) - 1, int(round(done * (len(q_all) - 1))))]
        if k >= c:
            tree_alpha = max(0.0, 0.16 * (1 - ease((k - c) / (0.6 * FPS))))
            raw_alpha = max(0.0, 0.25 * (1 - ease((k - c) / (0.6 * FPS))))

        def extras(s, raw_alpha=raw_alpha, tree_alpha=tree_alpha, short_upto=short_upto, done=done):
            s.keep_out(1.0)
            if tree_alpha > 0.01:
                plan.draw_tree(s, total, alpha=tree_alpha, newest=0)
            if raw_alpha > 0.01:
                draw_polyline(s, plan.raw_xyz, WHITE, 0.0042, raw_alpha)
            if short_upto > 0:
                draw_polyline(s, plan.short_xyz, GREEN, 0.0046, 0.55 if done > 0 else 1.0, upto=short_upto)
            if done > 0:
                m = max(2, int(round(done * len(trace_all))))
                for p0, p1 in zip(trace_all[:m - 1], trace_all[1:m]):
                    s.line(p0, p1, GREEN, 0.0075, 1.0, emission=1.0)
            s.dot(plan.pos[0][0], BLUE, 0.016, 0.8)
            s.dot(plan.pos[1][0], ORANGE, 0.016, 0.8)

        v.write(blend(sc.render(q, extras), ghost, GHOST_ALPHA * (1.0 - ease((done - 0.8) / 0.2))))
    v.close()


# ------------------------------------------------------------------------------------------------ control plot (real log)
def read_push():
    rows = list(csv.DictReader((ROOT / PUSH / "push.csv").open()))
    t = np.array([float(r["t"]) for r in rows])
    q = np.array([[float(r[f"q{j}"]) for j in range(1, 8)] for r in rows])
    err = np.array([float(r["tracking_err"]) for r in rows])
    F = np.array([[float(r[k]) for k in ("Fx", "Fy", "Fz")] for r in rows])
    meta = json.loads((ROOT / PUSH / "meta.json").read_text())
    return t - t[0], q - q[0], err, F, meta


def force_change(F):
    """Change of the force estimate since the start of the stroke: the size of the vector difference, the guard's own measure."""
    return np.linalg.norm(F - F[0], axis=1)


def clip_control(path, seconds=14.0, animate=11.0):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BG, TEXT, MUTED, REAL, GO, NOGO = "#0e141b", "#f2f5f7", "#9fb0c0", "#4da3ff", "#3ddc84", "#ff5c5c"
    t, dq, err, F, meta = read_push()
    dF = force_change(F)
    plt.rcParams.update({"font.family": ["Avenir Next", "Helvetica Neue", "DejaVu Sans"], "font.size": 17})
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    left, right, bottom, top, gap = 0.115, 0.955, 0.235, 0.858, 0.030
    h = (top - bottom - 2 * gap) / 3
    axes = [fig.add_axes([left, bottom + (2 - k) * (h + gap), right - left, h]) for k in range(3)]
    for ax in axes:
        ax.set_facecolor(BG)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=17, length=5)
        ax.set_xlim(0, t[-1] * 1.005)
        ax.grid(axis="y", color=MUTED, alpha=0.13, lw=1)
    for ax in axes[:2]:
        ax.tick_params(labelbottom=False)
    axes[2].set_xlabel("time in the stroke (s)", color=TEXT, fontsize=19, labelpad=6)
    palette = ["#4da3ff", "#ffa34d", "#3ddc84", "#ff5c5c", "#c792ea", "#ffd166", "#7fdbca"]
    lines_q = [axes[0].plot([], [], color=palette[j], lw=2.2, label=f"{j + 1}")[0] for j in range(7)]
    span = float(np.abs(dq).max())
    axes[0].set_ylim(-1.18 * span, 1.18 * span)
    axes[0].set_ylabel("joint motion (rad)", color=TEXT, fontsize=18)
    leg = axes[0].legend(title="joint", ncol=7, loc="lower left", frameon=False, fontsize=14, title_fontsize=14, handlelength=1.1, columnspacing=0.9,
                         borderaxespad=0.2, handletextpad=0.35)
    leg.get_title().set_color(MUTED)
    for tx in leg.get_texts():
        tx.set_color(MUTED)
    (line_e,) = axes[1].plot([], [], color=REAL, lw=3)
    axes[1].set_yscale("log")
    axes[1].set_ylim(1e-4, 3.0)  # room above the limit line for the panel's title
    axes[1].set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1e0])
    axes[1].axhline(0.08, color=NOGO, lw=2.2, ls=(0, (6, 4)))
    axes[1].text(t[-1] * 0.995, 0.10, "abort above 0.08 rad", color=NOGO, ha="right", va="bottom", fontsize=17)
    axes[1].set_ylabel("tracking error (rad)", color=TEXT, fontsize=18)
    (line_f,) = axes[2].plot([], [], color=GO, lw=3)
    axes[2].set_ylim(0, 26.0)
    axes[2].set_yticks([0, 5, 10, 15, 20])
    axes[2].axhline(17.0, color=NOGO, lw=2.2, ls=(0, (6, 4)))
    axes[2].text(t[-1] * 0.995, 17.5, "stop at 17 N", color=NOGO, ha="right", va="bottom", fontsize=17)
    axes[2].set_ylabel("force change (N)", color=TEXT, fontsize=18)
    for ax, title in zip(axes, ("measured joint motion", "tracking error  (command minus measurement)", "contact force  (joint-torque estimate)")):
        ax.text(0.012, 0.95, title, transform=ax.transAxes, color=TEXT, fontsize=20, fontweight="bold", va="top", ha="left")
    cursors = [ax.axvline(0, color=TEXT, lw=1.2, alpha=0.55) for ax in axes]
    (dot_e,) = axes[1].plot([], [], "o", color=REAL, ms=9)
    (dot_f,) = axes[2].plot([], [], "o", color=GO, ms=9)
    note_e = axes[1].text(0, 0, "", color=TEXT, fontsize=17, ha="left", va="bottom")
    note_f = axes[2].text(0, 0, "", color=TEXT, fontsize=17, ha="left", va="bottom")
    contact = float(meta.get("stroke_mm", 40.0) - meta.get("push_mm", 10.0)) / float(meta.get("speed_mm_s", 4.0))  # nominal time the rod meets the face
    v = Video(path)
    n, na = int(round(seconds * FPS)), int(round(animate * FPS))
    for k in range(n):
        now = t[-1] * min(1.0, k / (na - 1))
        m = max(1, int(np.searchsorted(t, now, side="right")))
        for j, ln in enumerate(lines_q):
            ln.set_data(t[:m], dq[:m, j])
        line_e.set_data(t[:m], err[:m])
        line_f.set_data(t[:m], dF[:m])
        for c in cursors:
            c.set_xdata([t[m - 1], t[m - 1]])
        dot_e.set_data([t[m - 1]], [err[m - 1]])
        dot_f.set_data([t[m - 1]], [dF[m - 1]])
        if k >= na - 1:
            a = min(1.0, (k - na + 1) / (0.5 * FPS))
            # the peaks the robot's own guard logged for this stroke at 1 kHz (meta.json); the curves are the 12 Hz log of the same stroke
            pe = float(meta.get("max_tracking_error_rad") or err.max())
            pf = float(meta.get("max_force_deviation_N") or dF.max())
            note_e.set_text(f"peak {pe:.4f} rad: {0.08 / pe:.0f} times below the limit")
            note_e.set_position((t[-1] * 0.30, pe * 1.9))
            note_e.set_alpha(a)
            note_f.set_text(f"peak {pf:.1f} N in this 10 mm probe: far below the limit")
            note_f.set_position((t[-1] * 0.30, pf + 2.0))
            note_f.set_alpha(a)
        fig.canvas.draw()
        v.write(np.asarray(fig.canvas.buffer_rgba()))
    v.close()
    plt.close(fig)
    return dict(rows=len(t), duration_s=float(t[-1]), peak_tracking_error_rad=float(err.max()), peak_force_change_N=float(dF.max()),
                peak_force_magnitude_change_N=float(np.abs(np.linalg.norm(F, axis=1) - np.linalg.norm(F[0])).max()),
                logged_max_force_deviation_N=meta.get("max_force_deviation_N"), logged_max_tracking_error_rad=meta.get("max_tracking_error_rad"),
                nominal_contact_time_s=contact)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=["tree", "path", "control"], choices=["tree", "path", "control"])
    ap.add_argument("--start-view", type=int, default=5, help="viewpoint of SCAN the move starts at (on the -y side of the tower)")
    ap.add_argument("--goal-view", type=int, default=8, help="viewpoint the move ends at (on the +y side)")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--out", default="submission/video/assets")
    ap.add_argument("--test", default="", help="write a few stills here instead of the clips")
    ap.add_argument("--camera", default="", help="azimuth,elevation,distance,lookat x,y,z (to try a view with --test)")
    args = ap.parse_args()
    out = ROOT / args.out
    info = {}
    if args.camera:
        c = [float(x) for x in args.camera.split(",")]
        CAMERA.update(azimuth=c[0], elevation=c[1], distance=c[2], lookat=tuple(c[3:6]))
    if args.test or {"tree", "path"} & set(args.only):
        from fr_jenga.dual import build_trajectory, validate_trajectory

        world, half, top = build_world()
        views = json.loads((ROOT / SCAN).read_text())["views"]
        start, goal = np.array(views[args.start_view]["q_cmd"]), np.array(views[args.goal_view]["q_cmd"])
        assert not world.collisions(start) and not world.collisions(goal), "start or goal collides in this world"
        direct = world.segment_free(start, goal)
        plan = Plan(world, start, goal, args.seed)
        r = plan.r
        traj = build_trajectory(r["short"])  # speed and acceleration 15 % of the FR3 limits, as on the robot
        problems = validate_trajectory(world, traj)
        info["planning"] = dict(start_view=args.start_view, goal_view=args.goal_view, seed=args.seed, straight_segment_free=bool(direct),
                                largest_joint_move_rad=float(np.max(np.abs(goal - start))), iterations=r["iterations"],
                                nodes_start_tree=len(r["trees"][0]), nodes_goal_tree=len(r["trees"][1]), waypoints_raw=len(r["raw"]),
                                waypoints_shortened=len(r["short"]), trajectory_s=float(traj.duration), trajectory_problems=problems,
                                start_hand_xyz=tcp(world, start).round(3).tolist(), goal_hand_xyz=tcp(world, goal).round(3).tolist())
        print(json.dumps(info["planning"], indent=1), flush=True)
        sc = Scene(world, half, top)
        if args.test:
            import cv2

            d = Path(args.test)
            d.mkdir(parents=True, exist_ok=True)
            ghost = sc.ghost(plan.goal)
            total = len(r["order"])

            def full(s):
                s.keep_out(1.0)
                plan.draw_tree(s, total)

            def short(s):
                s.keep_out(1.0)
                draw_polyline(s, plan.raw_xyz, WHITE, 0.0042, 0.4)
                draw_polyline(s, plan.short_xyz, GREEN, 0.0046, 1.0)

            shots = [("tree", plan.start, full, True), ("path", plan.start, short, True)]
            shots += [(f"move{k}", traj.q[int(f * (len(traj.q) - 1))], short, False) for k, f in enumerate((0.25, 0.5, 0.75, 1.0))]
            for name, q, ex, g in shots:
                img = blend(sc.render(q, ex), ghost if g else None, GHOST_ALPHA)
                cv2.imwrite(str(d / f"{name}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            print("stills in", d)
            sc.close()
            return
        if "tree" in args.only:
            clip_tree(sc, plan, out / "sim" / "plan_tree.mp4")
        if "path" in args.only:
            clip_path(sc, plan, traj, out / "sim" / "plan_path.mp4")
        sc.close()
    if "control" in args.only:
        info["control"] = clip_control(out / "plots" / "control_real_push.mp4")
        print(json.dumps(info["control"], indent=1), flush=True)
    (out / "plots").mkdir(parents=True, exist_ok=True)
    if info:
        f = out / "plots" / "planning_control_numbers.json"
        old = json.loads(f.read_text()) if f.exists() else {}
        f.write_text(json.dumps({**old, **info}, indent=1))


if __name__ == "__main__":
    main()
