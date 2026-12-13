#!/usr/bin/env python
"""Digital-twin clips and stills for the demo video and the report. SIMULATION ONLY (MuJoCo, no robot).

    /Users/ibrahim/miniconda3/envs/fr-jenga/bin/python submission/video/render_sim_clips.py            # everything
    python submission/video/render_sim_clips.py --only go nogo                                          # some of it

Everything is rendered from one real scan (results/calibration/states/state_231.json, the freshly built 54-block tower of
session lf1213) under the most likely particle of the base belief (results/calibration/base_model/belief.json, particle 0):

    assets/sim/twin_two_step_go.mp4     the imagined two-step extraction of marker 91 (layer 15, a loose side block): the rod pushes
                                        it 40 % out, the gripper pulls it, it is carried to the top and set down
    assets/sim/twin_two_step_nogo.mp4   the same for marker 93 (layer 15, the middle block that carries the load): the layers above
                                        are dragged along and the top of the tower falls (P(collapse) 1.00 in the real forecast)
    assets/sim/twin_orbit.mp4           the reconstructed tower, the camera orbiting 120 degrees
    assets/sim/twin_particles.mp4       the marker-93 push and pull under four particles of the belief (0, 3, 7, 12), 2 x 2
    ../report/figures/fig_twin_{tower,go,nogo}.png   stills on a light background

How the rollouts are recorded: ``fr_jenga.twostep.imagine_two_step`` runs unchanged (the very function the robot's loop calls);
``mujoco.mj_step`` is wrapped while it runs so the simulator state is saved every 10 ms of simulated time, and the saved states
are replayed through an offscreen renderer on a copy of the same model (with a background and nothing else added).

Drawn for the viewer and NOT part of the physics: (1) the gripper (the twin drives the grasped block kinematically; a hand is
drawn where that grasp is); (2) the carry to the top (in the twin the block is taken away while the tower settles and then
appears above its slot; the clip shows a path between the two); (3) the rod leaving the tower after the push (the twin parks it
20 mm back); (4) in the no-go pictures the block between the camera and the pushed middle block is see-through, and after the
fall the hand keeps the block where the pull ended (the twin goes on to a placement that no longer means anything).
Simulated time is compressed per phase
(the 11 s push plays in about 4 s); the go and the no-go clip use the same camera and the same timing.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

W, H, FPS = 1920, 1080, 30
REC_EVERY = 10  # simulator steps between saved states (1 ms steps: 100 Hz)
GREEN, ORANGE = (0.18, 0.74, 0.34, 1.0), (0.96, 0.36, 0.10, 1.0)
ROD = (0.20, 0.62, 0.90, 1.0)
DARK = dict(sky=((0.085, 0.092, 0.105), (0.15, 0.16, 0.18)), table=(0.27, 0.29, 0.32, 1.0))
LIGHT = dict(sky=((1.0, 1.0, 1.0), (1.0, 1.0, 1.0)), table=(0.84, 0.85, 0.87, 1.0))
# seconds of video per phase (the go clip lasts their sum); the no-go clip uses the same numbers
PHASES = (("settle", 0.5), ("push", 4.3), ("back", 0.8), ("pull", 2.2), ("carry", 1.4), ("place", 0.9), ("hold", 0.5))
FFMPEG = "/opt/homebrew/bin/ffmpeg"


# ------------------------------------------------------------------------------------------------ the twin
def load(state_path, belief_path, particle_index=0):
    from fr_jenga import extraction as X

    state = json.loads((ROOT / state_path).read_text())
    belief = X.Belief.load(ROOT / belief_path)
    return state, belief.particles[particle_index]


def build_sim(state, marker, particle):
    """The PushSim exactly as ``twostep.imagine_two_step`` builds it, so the recorded states fit this model."""
    import extract_loop as EL
    from fr_jenga import extraction as X
    from fr_jenga import twostep as T
    from fr_jenga.calibration import PushSim, PushSpec

    face, n, blk = X.face_geometry(state, marker)
    d = -n
    scene, names = X.build_scene(state, particle, EL.BASE)
    cx, cy = state["tower"]["center_base_xy_m"]
    shift = np.array([-cx, -cy, EL.BASE.robot_base_position[2]])
    s = X._ramp_profile(X.STANDOFF + T.PUSH_FRACTION * X.BLOCK_LENGTH, T.V_PUSH)
    spec = PushSpec(target=names[marker // 2], direction=d, tip_start=face + n * X.STANDOFF + shift, s=s, t=np.arange(len(s)) * 0.001)
    freeze, keep = max(0, blk["layer"] - 2), X.sticking_out_layers(state)
    sim = PushSim(scene, spec, freeze_below=freeze, keep_dynamic=keep)
    skip = max(0.0, sim.face_distance() - 0.006)
    return PushSim(scene, spec.trimmed(skip), freeze_below=freeze, keep_dynamic=keep)


class _Enough(Exception):
    pass


def record(a):
    """(state path, belief path, particle index, marker, stop after this many steps or 0) -> saved simulator states and timing."""
    state_path, belief_path, pidx, marker, stop_after = a
    import mujoco

    import extract_loop as EL
    import fr_jenga.calibration as C
    from fr_jenga import twostep as T

    state, particle = load(state_path, belief_path, pidx)
    sims, frames, count = [], {}, {}
    original, real_step = C.PushSim, mujoco.mj_step

    class Recorded(original):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            sims.append(self)  # kept alive: ids stay unique

    def step(m, d, *args, **kw):
        real_step(m, d, *args, **kw)
        c = count.get(id(m), 0)
        if c % REC_EVERY == 0:
            frames.setdefault(id(m), []).append(d.qpos.astype(np.float32))
        count[id(m)] = c + 1
        if stop_after and c + 1 >= stop_after:
            raise _Enough

    C.PushSim, mujoco.mj_step = Recorded, step
    result = {}
    try:
        r = T.imagine_two_step(state, marker, particle, EL.BASE)
        result = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in r.items()
                  if isinstance(v, (bool, np.bool_, int, float, np.floating))}
    except _Enough:
        pass
    finally:
        C.PushSim, mujoco.mj_step = original, real_step
    sim = sims[-1]
    return dict(marker=marker, particle=pidx, q=np.array(frames[id(sim.model)]), T=float(sim.spec.t[-1]), step=float(sim.model.opt.timestep),
                result=result)


def recorded(cache: Path, state_path, belief_path, jobs, procs):
    """{(marker, particle, stop): record} for the jobs, from the cache where it has them."""
    out, todo = {}, []
    for marker, pidx, stop in jobs:
        f = cache / f"{Path(state_path).stem}_m{marker}_p{pidx}_s{stop}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            out[(marker, pidx, stop)] = dict(marker=marker, particle=pidx, q=z["q"], T=float(z["T"]), step=float(z["step"]),
                                             result=json.loads(str(z["result"])))
        else:
            todo.append((marker, pidx, stop))
    if todo:
        print(f"simulating {len(todo)} rollout(s) in {min(procs, len(todo))} process(es) ...", flush=True)
        with get_context("spawn").Pool(min(procs, len(todo))) as pool:
            for r in pool.imap_unordered(record, [(state_path, belief_path, p, m, s) for m, p, s in todo]):
                key = next(k for k in todo if k[0] == r["marker"] and k[1] == r["particle"])
                np.savez_compressed(cache / f"{Path(state_path).stem}_m{key[0]}_p{key[1]}_s{key[2]}.npz", q=r["q"], T=r["T"], step=r["step"],
                                    result=json.dumps(r["result"]))
                out[key] = r
                print(f"  marker {r['marker']} particle {r['particle']}: {len(r['q'])} states; {r['result']}", flush=True)
    return out


# ------------------------------------------------------------------------------------------------ drawing
def render_model(ro, look, highlight=None, rod=True, see_through=()):
    """A copy of the simulator's model for drawing: a background, the table colour, the highlighted block."""
    import mujoco

    sim, xml = ro.sim, ro.xml
    (r1, r2) = look["sky"]
    sky = (f'<texture type="skybox" builtin="gradient" rgb1="{r2[0]} {r2[1]} {r2[2]}" rgb2="{r1[0]} {r1[1]} {r1[2]}" width="256" height="1536"/>')
    xml = xml.replace("<asset>", "<asset>" + sky, 1) if "<asset>" in xml else xml.replace("<worldbody>", f"<asset>{sky}</asset><worldbody>", 1)
    m = mujoco.MjModel.from_xml_string(xml)
    assert m.nq == sim.model.nq, "the drawing model does not match the simulated one"
    m.body_pos[:] = sim.model.body_pos  # the rod's start is set after compiling
    m.vis.global_.offwidth, m.vis.global_.offheight = 3840, 2400
    m.vis.quality.offsamples = 8
    m.vis.quality.shadowsize = 8192
    m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:], m.vis.headlight.specular[:] = 0.36, 0.55, 0.05
    m.vis.map.znear = 0.02
    m.geom_rgba[m.geom("floor").id, 3] = 0.0
    m.geom_rgba[m.geom("table").id] = look["table"]
    m.geom_rgba[m.geom("pusher_geom").id] = ROD if rod else (0, 0, 0, 0)
    rng = np.random.default_rng(3)
    for nm in sim.names:
        g = m.geom(f"{nm}_geom").id
        shade = 1.0 + 0.07 * rng.standard_normal()
        m.geom_rgba[g] = (min(1, 0.80 * shade), min(1, 0.61 * shade), min(1, 0.38 * shade), 1.0)
    if highlight is not None:
        m.geom_rgba[m.geom(f"{sim.spec.target}_geom").id] = highlight
    for nm in see_through:  # a block between the camera and the highlighted one
        m.geom_rgba[m.geom(f"{nm}_geom").id, 3] = 0.38
    return m


def camera(direction, base_z, distance=1.20, azimuth_off=118.0, elevation=-13.0, look_z=0.290):
    import mujoco

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat = np.array([0.0, 0.0, base_z + look_z])
    cam.azimuth = math.degrees(math.atan2(direction[1], direction[0])) + azimuth_off
    cam.elevation, cam.distance = elevation, distance
    return cam


def quat_mat(q):
    import mujoco

    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def slerp(q0, q1, f):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    dot = float(q0 @ q1)
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + f * (q1 - q0)
    else:
        th = math.acos(dot)
        q = (math.sin((1 - f) * th) * q0 + math.sin(f * th) * q1) / math.sin(th)
    return q / np.linalg.norm(q)


def ease(f):
    f = min(1.0, max(0.0, f))
    return f * f * (3 - 2 * f)


def add_box(scn, pos, R, half, rgba):
    import mujoco

    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.asarray(half, float), np.asarray(pos, float),
                        np.asarray(R, float).reshape(9), np.asarray(rgba, np.float32))
    scn.ngeom += 1


def add_gripper(scn, pos, quat, pull_dir, lift=0.0, length=0.152, width=0.050):
    """A parallel gripper drawn on the end of the block that sticks out (display only: the twin holds the block kinematically)."""
    R = quat_mat(quat)
    sg = 1.0 if float(R[:, 0] @ pull_dir) > 0 else -1.0
    up = np.array([0.0, 0.0, 1.0])
    grip = np.asarray(pos, float) + R[:, 0] * sg * (length / 2 - 0.016) + up * lift
    Rg = np.column_stack([R[:, 0], np.cross(up, R[:, 0]), up])  # the hand stays upright, its fingers across the block's width
    Rg[:, 1] /= np.linalg.norm(Rg[:, 1])
    for side in (-1.0, 1.0):  # fingers, palm, flange
        add_box(scn, grip + Rg[:, 1] * side * (width / 2 + 0.006) + up * 0.014, Rg, (0.010, 0.006, 0.034), (0.36, 0.38, 0.42, 1.0))
    add_box(scn, grip + up * 0.064, Rg, (0.020, 0.058, 0.016), (0.93, 0.93, 0.95, 1.0))
    add_box(scn, grip + up * 0.098, Rg, (0.030, 0.030, 0.018), (0.70, 0.71, 0.74, 1.0))


class Rollout:
    """One recorded two-step rollout with its phases (indices into the saved states)."""

    def __init__(self, state, particle, rec):
        import mujoco

        self.sim = build_sim(state, rec["marker"], particle)
        with tempfile.TemporaryDirectory() as tmp:  # the compiled model as XML, taken now: it is "the last XML" only until the next build
            mujoco.mj_saveLastXML(str(Path(tmp) / "m.xml"), self.sim.model)
            self.xml = (Path(tmp) / "m.xml").read_text()
        m = self.sim.model
        self.q = rec["q"].astype(float)
        assert self.q.shape[1] == m.nq
        tb = m.body(self.sim.spec.target).id
        self.jq = int(m.jnt_qposadr[m.body_jntadr[tb]])
        self.dirn = self.sim.direction.copy()
        self.result = rec["result"]
        step = rec["step"]
        n0, n1 = int(0.6 / step), int(rec["T"] / step)
        n2 = int(1.0 / step) + int(0.4 / step)
        b0, b1, b2 = n0 // REC_EVERY, (n0 + n1) // REC_EVERY, (n0 + n1 + n2) // REC_EVERY
        far = np.nonzero(self.q[:, self.jq] > 3.0)[0]  # the block is taken far away while the tower settles
        if len(far):
            b3 = int(far[0])
            back = np.nonzero(self.q[b3:, self.jq] < 3.0)[0]
            b4 = b3 + int(back[0]) if len(back) else len(self.q)
        else:
            b3 = b4 = len(self.q)
        self.bounds = dict(settle=(0, b0), push=(b0, b1), back=(b1, b2), pull=(b2, b3), carry=(b3, b4), place=(b4, len(self.q)))
        self.base_z = float(self.sim.scene.table_top)
        self.slide = int(self.sim.slide_qadr)

    def in_front(self, cam):
        """Blocks of the target's layer that stand between the camera and the target (drawn see-through in the no-go clip)."""
        m, d = self.sim.model, self.sim.data
        az = math.radians(cam.azimuth)
        to_cam = -np.array([math.cos(az), math.sin(az)])
        layer = self.sim.spec.target.split("_")[1]
        q0 = self.q[0]
        tp = q0[self.jq:self.jq + 2]
        out = []
        for nm, b, dyn in zip(self.sim.names, self.sim.block_ids, self.sim.dynamic):
            if nm == self.sim.spec.target or nm.split("_")[1] != layer or not dyn:
                continue
            a = int(m.jnt_qposadr[m.body_jntadr[b]])
            if float((q0[a:a + 2] - tp) @ to_cam) > 0.02:
                out.append(nm)
        return out

    def target(self, i):
        return self.q[i, self.jq:self.jq + 3].copy(), self.q[i, self.jq + 3:self.jq + 7].copy()

    def frame(self, phase, f, go=True):
        """(qpos to draw, gripper (pos, quat, lift) or None) at fraction ``f`` of ``phase``."""
        b = self.bounds
        lo, hi = b[phase if phase != "hold" else "place"]
        if phase == "hold":
            i = len(self.q) - 1
        else:
            i = min(hi - 1, lo + int(f * (hi - lo))) if hi > lo else max(0, lo - 1)
        q = self.q[i].copy()
        jq = self.jq
        grip = None
        if phase == "back":  # drawn only: the rod leaves the tower (the twin parks it 20 mm back, inside the empty slot)
            q[self.slide] -= 0.11 * ease((f - 0.25) / 0.75)
        elif phase in ("pull", "carry", "place", "hold"):
            q[self.slide] -= 0.11
        lifted = self.target(b["pull"][1] - 1) if b["pull"][1] > b["pull"][0] else None
        if phase == "back":
            p, qt = self.target(i)
            grip = (p, qt, 0.45 * (1 - ease(f / 0.92)))  # the hand comes down from above the picture
        elif phase == "pull":
            grip = (*self.target(i), 0.0)
        elif phase in ("carry", "place", "hold") and lifted is not None:
            if not go:  # the tower fell: the hand keeps the block where the pull ended
                q[jq:jq + 3], q[jq + 3:jq + 7] = lifted
                grip = (*lifted, 0.0)
            elif phase == "carry":
                (p0, q0), (p1, q1) = lifted, self.target(b["place"][0])
                top = max(p0[2], p1[2]) + 0.050
                if f < 0.30:
                    p, qt = p0 + np.array([0, 0, (top - p0[2]) * ease(f / 0.30)]), q0
                elif f < 0.78:
                    g = ease((f - 0.30) / 0.48)
                    p, qt = np.array([*(p0[:2] + g * (p1[:2] - p0[:2])), top]), slerp(q0, q1, g)
                else:
                    p, qt = np.array([p1[0], p1[1], top + (p1[2] - top) * ease((f - 0.78) / 0.22)]), q1
                q[jq:jq + 3], q[jq + 3:jq + 7] = p, qt
                grip = (p, qt, 0.0)
            else:  # set down, let go, the hand lifts off and stays above the picture
                p, qt = self.target(i)
                grip = (p, qt, 0.0 if (phase == "place" and f < 0.30) else (0.34 * ease((f - 0.30) / 0.7) if phase == "place" else 0.34))
        return q, grip


def draw(renderer, model, data, cam, q, grip=None, pull_dir=None):
    import mujoco

    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=cam)
    if grip is not None:
        add_gripper(renderer.scene, grip[0], grip[1], pull_dir, lift=grip[2])
    return renderer.render()


class Video:
    def __init__(self, path, w=W, h=H):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.p = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                                   "-c:v", "libx264", "-preset", "slow", "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                                  stdin=subprocess.PIPE)
        self.n = 0

    def write(self, img):
        self.p.stdin.write(np.ascontiguousarray(img, np.uint8).tobytes())
        self.n += 1

    def close(self):
        self.p.stdin.close()
        self.p.wait()
        print(f"{self.path.relative_to(ROOT)}: {self.n} frames, {self.n / FPS:.1f} s", flush=True)


def clip_two_step(ro: Rollout, path, cam, colour, go):
    import mujoco

    m = render_model(ro, DARK, highlight=colour, see_through=() if go else ro.in_front(cam))
    d = mujoco.MjData(m)
    v = Video(path)
    with mujoco.Renderer(m, H, W) as r:
        for phase, seconds in PHASES:
            n = int(round(seconds * FPS))
            for k in range(n):
                q, grip = ro.frame(phase, k / n, go=go)
                v.write(draw(r, m, d, cam, q, grip, ro.dirn))
    v.close()


def clip_orbit(ro: Rollout, path, cam0, seconds=6.0, sweep=120.0):
    import mujoco

    m = render_model(ro, DARK, highlight=None, rod=False)
    d = mujoco.MjData(m)
    q = ro.q[ro.bounds["settle"][1] - 1]
    v = Video(path)
    n = int(seconds * FPS)
    with mujoco.Renderer(m, H, W) as r:
        for k in range(n):
            cam = mujoco.MjvCamera()
            cam.type, cam.lookat, cam.elevation, cam.distance = cam0.type, cam0.lookat.copy(), cam0.elevation - 3, cam0.distance - 0.07
            cam.azimuth = cam0.azimuth - sweep / 2 + sweep * (k / (n - 1))
            v.write(draw(r, m, d, cam, q))
    v.close()


PARTICLE_PHASES = (("settle", 0.3), ("push", 3.0), ("back", 0.5), ("pull", 1.8), ("carry", 1.4))


def clip_particles(state, belief_path, recs, path, cam):
    """The no-go block under four particles of the belief (2 x 2): the same push and pull, the outcome of each particle."""
    import cv2
    import mujoco
    from fr_jenga import extraction as X

    belief = X.Belief.load(ROOT / belief_path)
    w2, h2 = W // 2, H // 2
    tiles = []
    for rec in recs:
        ro = Rollout(state, belief.particles[rec["particle"]], rec)
        m = render_model(ro, DARK, highlight=ORANGE, see_through=ro.in_front(cam))
        tiles.append((ro, m, mujoco.MjData(m), mujoco.Renderer(m, h2, w2)))
    v = Video(path)
    for phase, seconds in PARTICLE_PHASES:
        n = int(round(seconds * FPS))
        for k in range(n):
            row = []
            for ro, m, d, r in tiles:
                q, grip = ro.frame(phase, k / n, go=False)
                row.append(draw(r, m, d, cam, q, grip, ro.dirn))
            img = np.vstack([np.hstack(row[:2]), np.hstack(row[2:])])
            cv2.line(img, (w2, 0), (w2, H), (40, 42, 46), 2)
            cv2.line(img, (0, h2), (W, h2), (40, 42, 46), 2)
            v.write(img)
    for *_, r in tiles:
        r.close()
    v.close()


def still(ro: Rollout, path, cam, q, grip=None, highlight=None, rod=True, size=(1600, 1200), see_through=()):
    import cv2
    import mujoco

    m = render_model(ro, LIGHT, highlight=highlight, rod=rod, see_through=see_through)
    d = mujoco.MjData(m)
    with mujoco.Renderer(m, size[1], size[0]) as r:
        img = draw(r, m, d, cam, q, grip, ro.dirn)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(path.relative_to(ROOT), flush=True)


def worst_frame(ro: Rollout):
    """The saved state in which the falling blocks are in the air: half way between the first and the last large drop."""
    names = ro.sim.names
    m = ro.sim.model
    adr = [int(m.jnt_qposadr[m.body_jntadr[b]]) for b, dyn in zip(ro.sim.block_ids, ro.sim.dynamic) if dyn]
    adr = [a for a in adr if a != ro.jq]
    z = ro.q[:, [a + 2 for a in adr]]
    drop = z[0] - z  # (frames, blocks)
    falling = np.nonzero((drop.max(axis=1) > 0.05))[0]
    if not len(falling):
        return ro.bounds["push"][1] - 1
    done = np.nonzero(drop.max(axis=1) > 0.30)[0]
    return int(falling[0] + 0.45 * ((done[0] if len(done) else falling[-1]) - falling[0])) if len(names) else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", default="results/calibration/states/state_231.json")
    ap.add_argument("--belief", default="results/calibration/base_model/belief.json")
    ap.add_argument("--go", type=int, default=91, help="marker of the block that passes the go rule")
    ap.add_argument("--nogo", type=int, default=93, help="marker of the block the twin refuses")
    ap.add_argument("--out", default="submission/video/assets/sim")
    ap.add_argument("--figures", default="submission/report/figures")
    ap.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "fr_jenga_sim_clips"), help="recorded rollouts (re-rendering does not re-simulate)")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--only", nargs="*", default=["go", "nogo", "orbit", "stills", "particles"], choices=["go", "nogo", "orbit", "stills", "particles"])
    args = ap.parse_args()

    out, figs, cache = ROOT / args.out, ROOT / args.figures, Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    state, particle = load(args.state, args.belief, 0)
    recs = recorded(cache, args.state, args.belief, [(args.go, 0, 0), (args.nogo, 0, 0)], args.procs)
    go, nogo = Rollout(state, particle, recs[(args.go, 0, 0)]), Rollout(state, particle, recs[(args.nogo, 0, 0)])
    print("go  :", go.bounds, go.result.get("collapsed"), flush=True)
    print("nogo:", nogo.bounds, nogo.result.get("collapsed"), flush=True)
    cam = camera(go.dirn, go.base_z)
    if "go" in args.only:
        clip_two_step(go, out / "twin_two_step_go.mp4", cam, GREEN, go=True)
    if "nogo" in args.only:
        clip_two_step(nogo, out / "twin_two_step_nogo.mp4", cam, ORANGE, go=False)
    if "orbit" in args.only:
        clip_orbit(go, out / "twin_orbit.mp4", cam)
    if "stills" in args.only:
        cs = camera(go.dirn, go.base_z, distance=1.04, look_z=0.305)
        still(go, figs / "fig_twin_tower.png", cs, go.q[go.bounds["settle"][1] - 1], rod=False)
        q, grip = go.frame("pull", 0.35)
        still(go, figs / "fig_twin_go.png", cs, q, grip=grip, highlight=GREEN)
        i = worst_frame(nogo)
        b = nogo.bounds["pull"]
        q, grip = nogo.frame("pull", (i - b[0]) / max(1, b[1] - b[0])) if b[0] <= i < b[1] else (nogo.q[i], None)
        still(nogo, figs / "fig_twin_nogo.png", cs, q, grip=grip, highlight=ORANGE, see_through=nogo.in_front(cs))
    if "particles" in args.only:
        which = (0, 3, 7, 12)
        pr = recorded(cache, args.state, args.belief, [(args.nogo, p, 0) for p in which], args.procs)
        clip_particles(state, args.belief, [pr[(args.nogo, p, 0)] for p in which], out / "twin_particles.mp4", cam)


if __name__ == "__main__":
    main()
