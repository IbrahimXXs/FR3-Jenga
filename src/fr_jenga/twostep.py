"""Two-step extraction in the twin (operator's approach, 2026-11-12):

1. the rod pushes the block ``PUSH_FRACTION`` of its length out of the far side of the tower, then backs off;
2. the gripper takes the protruding part and pulls the block straight out along its axis (a rigid grasp: in the twin the block is driven
   kinematically along the pull line), then lifts it clear;
3. the block is set onto the top of the tower (the free slot of an incomplete top layer, else the middle of a new layer across the one
   below) and released; the tower settles.

``imagine_two_step`` returns the same outcome fields as ``extraction.imagine`` (collapsed, disturbance, peak force, ...) plus the pull force
(what the fingers must hold), whether the stacked block came to rest in its slot, and the placement pose. ``summarize_two_step`` turns the
runs over the belief's particles into a risk.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from fr_jenga import extraction as X

PUSH_FRACTION = 0.40
V_PUSH = 0.006  # m/s, rod speed of the 40 % push
V_PULL = 0.025  # m/s, the gripper's pull along the block axis
PULL_CLEAR = 0.015  # m the block's near end travels past the tower's far face before the lift
LIFT = 0.030  # m
PLACE_DROP = 0.002  # m above its resting height the block is let go
GRIP_HOLD_N = 25.0  # N the fingers hold along the block axis without slipping (Franka hand, 40 N grasp, pads on painted wood: conservative)
PLACE_TOL_MM, PLACE_TILT_DEG = 12.0, 5.0


STACKED_FROM = 18  # layers from here up were stacked by the robot (the operator's tower has 18 levels)


class LateralHold:
    """(2026-11-14) In the twin, resting blocks creep sideways (MuJoCo's soft contacts): untouched for 30 s, block 76/77 on stacked layer 20
    drifted ~40 mm under every particle, the real one 0 mm in every scan. The robot-stacked layers have no calibrated parameters of their own,
    and their creep made every forecast read ~20 mm of tower movement and a misplaced top slot ('no safe candidate', 12:23). They keep their
    sideways position and heading (as scanned and settled); they stay free vertically, so their weight still loads the tower below."""

    def __init__(self, sim, exclude=()):
        m = sim.model
        self.m, self.adr, self.pose = m, [], None
        for i, nm in enumerate(sim.names):
            if i in exclude or not sim.dynamic[i]:
                continue
            try:
                layer = int(nm.split("_")[1])
            except (IndexError, ValueError):
                continue
            if layer >= STACKED_FROM:
                b = sim.block_ids[i]
                self.adr.append((int(m.jnt_qposadr[m.body_jntadr[b]]), int(m.jnt_dofadr[m.body_jntadr[b]])))

    def capture(self, d):
        self.pose = [(d.qpos[jq:jq + 2].copy(), d.qpos[jq + 3:jq + 7].copy()) for jq, _ in self.adr]

    def step(self, d):
        if self.pose is not None:
            for (jq, jv), (xy, quat) in zip(self.adr, self.pose):
                d.qpos[jq:jq + 2], d.qpos[jq + 3:jq + 7] = xy, quat
                d.qvel[jv:jv + 2], d.qvel[jv + 3:jv + 6] = 0.0, 0.0
        mujoco.mj_step(self.m, d)


def top_slot(layers: dict[int, dict[int, np.ndarray]], exclude: str | None = None):
    """Where the next block goes on top: ``layers`` = {layer: {slot: position}} of the blocks standing in the tower. An incomplete top layer is
    filled (middle first, then the side next to the existing block); a complete one gets a new layer whose first block goes in the middle."""
    top = max(layers)
    have = set(layers[top])
    if len(have) < 3:
        return top, next(s for s in (1, 0, 2) if s not in have), False
    return top + 1, 1, True


def imagine_two_step(state: dict, marker: int, particle, base, *, push_fraction: float = PUSH_FRACTION, settle_after: float = 1.0) -> dict:
    """One imagined two-step extraction + stacking of the block with sticker ``marker`` under ``particle``."""
    from fr_jenga.calibration import PushSim, PushSpec

    face, n, blk = X.face_geometry(state, marker)
    d = -n
    scene, names = X.build_scene(state, particle, base)
    cx, cy = state["tower"]["center_base_xy_m"]
    shift = np.array([-cx, -cy, base.robot_base_position[2]])
    length = X.STANDOFF + push_fraction * X.BLOCK_LENGTH
    s = X._ramp_profile(length, V_PUSH)
    target = names[marker // 2]
    spec = PushSpec(target=target, direction=d, tip_start=face + n * X.STANDOFF + shift, s=s, t=np.arange(len(s)) * 0.001)
    layer = blk["layer"]
    freeze, keep = max(0, layer - 2), X.sticking_out_layers(state)
    sim = PushSim(scene, spec, freeze_below=freeze, keep_dynamic=keep)
    skip = max(0.0, sim.face_distance() - 0.006)
    sim = PushSim(scene, spec.trimmed(skip), freeze_below=freeze, keep_dynamic=keep)
    m, dt, sp = sim.model, sim.data, sim.spec
    step = m.opt.timestep
    idx = {nm: i for i, nm in enumerate(sim.names)}
    ti = idx[target]
    tb = sim.block_ids[ti]
    jq = m.jnt_qposadr[m.body_jntadr[tb]]
    jv = m.jnt_dofadr[m.body_jntadr[tb]]
    tgeom = m.geom(f"{target}_geom").id
    dirn = sim.direction
    hold = LateralHold(sim, exclude={ti})

    def hold_rod(sv, vv=0.0):
        dt.qpos[sim.slide_qadr], dt.qvel[sim.slide_dof] = sv, vv

    def contact_force_on_target():
        """Force of the other blocks on the target along the pull direction (N; positive = holds it back)."""
        total, f6 = 0.0, np.zeros(6)
        for i in range(dt.ncon):
            c = dt.contact[i]
            if tgeom in (c.geom1, c.geom2) and sim.pusher_geom not in (c.geom1, c.geom2):
                mujoco.mj_contactForce(m, dt, i, f6)
                fw = c.frame.reshape(3, 3).T @ f6[:3]  # geom1 on geom2
                total += float(fw @ dirn) * (1.0 if c.geom2 == tgeom else -1.0)
        return -total

    mujoco.mj_resetData(m, dt)
    mujoco.mj_forward(m, dt)
    for _ in range(int(0.6 / step)):  # settle with the rod parked
        hold_rod(0.0)
        mujoco.mj_step(m, dt)
    hold.capture(dt)
    rest = sim.poses()
    # 1. the push
    push_peak = 0.0
    T = sp.t[-1]
    for k in range(int(T / step)):
        tk = k * step
        sv = float(np.interp(tk, sp.t, sp.s))
        hold_rod(sv, float((np.interp(tk + step, sp.t, sp.s) - sv) / step))
        hold.step(dt)
        if k % 5 == 0:
            push_peak = max(push_peak, sim.pusher_force())
    # rod back 20 mm (the real tool withdraws along its line), the tower settles
    s_end = float(sp.s[-1])
    for k in range(int(1.0 / step)):
        hold_rod(s_end - 0.020 * min(1.0, k * step / 0.8))
        hold.step(dt)
    for _ in range(int(0.4 / step)):
        hold_rod(s_end - 0.020)
        hold.step(dt)
    pushed = dt.qpos[jq:jq + 3].copy()
    out_after_push = float((pushed - rest[ti, :3]) @ dirn)
    # 2. the grasp holds the block as it is now; pull it along its own axis until its near end is PULL_CLEAR past the tower's far face, then lift
    quat = dt.qpos[jq + 3:jq + 7].copy()
    pull = X.BLOCK_LENGTH - out_after_push + PULL_CLEAR
    t_pull = pull / V_PULL
    pull_peak = 0.0
    p0 = pushed.copy()
    hold_rod(s_end - 0.020)
    nsteps = int((t_pull + LIFT / V_PULL) / step)
    for k in range(nsteps):
        tk = k * step
        a = min(tk, t_pull) * V_PULL
        z = max(0.0, tk - t_pull) * V_PULL
        v = dirn * (V_PULL if tk < t_pull else 0.0) + np.array([0, 0, V_PULL if tk >= t_pull else 0.0])
        dt.qpos[jq:jq + 3] = p0 + dirn * a + np.array([0, 0, z])
        dt.qpos[jq + 3:jq + 7] = quat
        dt.qvel[jv:jv + 3] = v
        dt.qvel[jv + 3:jv + 6] = 0.0
        hold_rod(s_end - 0.020)
        hold.step(dt)
        if k % 5 == 0 and tk < t_pull:
            pull_peak = max(pull_peak, contact_force_on_target())
    # carried away: park it far from the tower while the tower settles
    park = np.array([5.0, 5.0, 1.0])
    for _ in range(int(settle_after / step)):
        dt.qpos[jq:jq + 3], dt.qvel[jv:jv + 6] = park, 0.0
        hold_rod(s_end - 0.020)
        hold.step(dt)
    after_pull = sim.poses()
    keep_i = [i for i in range(len(sim.names)) if i != ti and sim.dynamic[i]]
    moved1 = after_pull[:, :3] - rest[:, :3]
    shift1 = 1000 * np.linalg.norm(moved1[keep_i, :2], axis=1)
    drop1 = -1000 * moved1[keep_i, 2]
    tilt1 = [X._tilt_deg(dt.xmat[sim.block_ids[i]].reshape(3, 3)) for i in keep_i]
    # 3. stack it on top: the slot from the blocks standing now (the target excluded), the height from the top layer's blocks
    layers: dict[int, dict[int, np.ndarray]] = {}
    for nm, i in idx.items():
        if i == ti:
            continue
        L, sl = int(nm.split("_")[1]), int(nm.split("_")[2])
        layers.setdefault(L, {})[sl] = after_pull[i, :3]
    L_top = max(layers)
    L_new, slot, new_layer = top_slot(layers)
    h = scene.block_dimensions[2]
    z_top = float(np.mean([p[2] for p in layers[L_top].values()]))
    z_new = z_top + (h if new_layer else 0.0)
    yaw_l = scene.tower_yaw + (L_new % 2) * math.pi / 2
    if L_new % 2 == 1:  # odd layers run along the tower y: their slots step along the tower x
        across = np.array([math.cos(scene.tower_yaw), math.sin(scene.tower_yaw), 0.0])
    else:
        across = np.array([-math.sin(scene.tower_yaw), math.cos(scene.tower_yaw), 0.0])
    gap = scene.block_dimensions[1] + scene.spacing
    centre = np.array([0.0, 0.0, z_new]) + across * (slot - 1) * gap
    if not new_layer:  # follow the blocks already in that layer (the tower leans a little)
        mean_xy = np.mean([p[:2] - across[:2] * (sl - 1) * gap for sl, p in layers[L_top].items()], axis=0)
        centre[:2] = mean_xy + across[:2] * (slot - 1) * gap
    place = centre + np.array([0, 0, PLACE_DROP])
    qy = np.array([math.cos(yaw_l / 2), 0.0, 0.0, math.sin(yaw_l / 2)])
    dt.qpos[jq:jq + 3], dt.qpos[jq + 3:jq + 7], dt.qvel[jv:jv + 6] = place, qy, 0.0
    # (2026-11-14, marker 84: no go only for P(not placed) 0.52) let go 2 mm above the uneven stacked top, the block slid ~25 mm in some
    # particles; the real one is lowered until it touches, pushed in and aligned. It keeps its sideways place here; free to tilt and sink,
    # so a slot without support still fails (tilt, drop)
    for _ in range(int(1.5 / step)):
        hold_rod(s_end - 0.020)
        dt.qpos[jq:jq + 2], dt.qvel[jv:jv + 2] = place[:2], 0.0
        hold.step(dt)
    final = sim.poses()
    placed_err = 1000 * float(np.linalg.norm(final[ti, :3] - centre))
    placed_tilt = X._tilt_deg(dt.xmat[tb].reshape(3, 3))
    moved2 = final[:, :3] - rest[:, :3]
    shift2 = 1000 * np.linalg.norm(moved2[keep_i, :2], axis=1)
    drop2 = -1000 * moved2[keep_i, 2]
    tilt2 = [X._tilt_deg(dt.xmat[sim.block_ids[i]].reshape(3, 3)) for i in keep_i]
    speeds = [1000 * float(np.linalg.norm(dt.cvel[sim.block_ids[i]][3:])) for i in keep_i]
    max_shift = float(max(shift1.max(), shift2.max()))
    max_drop = float(max(drop1.max(), drop2.max()))
    max_tilt = float(max(max(tilt1), max(tilt2)))
    collapsed = bool(max_tilt > X.COLLAPSE_TILT_DEG or max_drop > X.COLLAPSE_DROP_MM or max_shift > X.COLLAPSE_SHIFT_MM or max(speeds) > X.COLLAPSE_SPEED_MM_S)
    # how much the rest of the tower moves (mm of shift + 2 x degrees of tilt + mm of drop, the worst block), during the push or after the
    # pull and stack, whichever is worse (operator, 2026-11-13: a block that moves the tower a lot is not safe, whatever else the forecast says)
    disturbance = float(max(np.max(shift1 + 2 * np.array(tilt1) + np.maximum(drop1, 0)), np.max(shift2 + 2 * np.array(tilt2) + np.maximum(drop2, 0))))
    place_base = centre - shift
    return dict(marker=marker, block=int(marker // 2), layer=layer, slot=blk["slot"], peak_force_N=push_peak, pull_force_N=pull_peak,
                out_after_push_mm=1000 * out_after_push, collapsed=collapsed, disturbance=disturbance, max_shift_mm=max_shift, max_drop_mm=max_drop,
                max_tilt_deg=max_tilt, placed=bool(placed_err < PLACE_TOL_MM and placed_tilt < PLACE_TILT_DEG), placed_error_mm=placed_err,
                placed_tilt_deg=placed_tilt, place_layer=L_new, place_slot=slot, place_base_m=place_base.tolist(), place_yaw_deg=math.degrees(yaw_l),
                removed=True)


def imagine_drag(state: dict, block: int | None, direction, particle, base, *, then_marker: int | None = None, v: float = V_PULL,
                 settle_after: float = 1.0, max_travel: float = 0.30) -> dict:
    """(operator, 2026-11-13) A block need not come out along its own axis: the gripper drags block ``block`` (state block number) along the
    horizontal ``direction`` (base frame) until it touches no other block (+10 mm), lifts it clear; then, with ``then_marker``, the block of
    that sticker is pulled out the same way along its own axis (the two-step pull of a block already pushed out). Kinematic grasp as in
    imagine_two_step. Returns how the rest of the tower moved (disturbance, collapsed) after the first and after the second removal, and
    the pull forces; the baseline is the tower settled as scanned (it may already lean). ``block`` None: no first drag, only the pull of
    ``then_marker``'s block with everything else left as scanned (the alternative to taking a dragged neighbour out first)."""
    from fr_jenga.calibration import PushSim, PushSpec

    scene, names = X.build_scene(state, particle, base)
    cx, cy = state["tower"]["center_base_xy_m"]
    shift = np.array([-cx, -cy, base.robot_base_position[2]])
    d0 = np.array([float(direction[0]), float(direction[1]), 0.0])
    d0 /= np.linalg.norm(d0)
    first = names[int(block)] if block is not None else None
    second = names[int(then_marker) // 2] if then_marker is not None else None
    layers = ([state["blocks"][str(int(block))]["layer"]] if block is not None else []) + \
        ([state["blocks"][str(int(then_marker) // 2)]["layer"]] if then_marker is not None else [])
    spec = PushSpec(target=first or second, direction=d0, tip_start=np.array([0.0, 0.0, 3.0]), s=np.array([0.0, 1e-4]), t=np.array([0.0, 0.001]))
    sim = PushSim(scene, spec, freeze_below=max(0, min(layers) - 2), keep_dynamic=X.sticking_out_layers(state))
    m, dt = sim.model, sim.data
    step = m.opt.timestep
    idx = {nm: i for i, nm in enumerate(sim.names)}
    block_geoms = {m.geom(f"{nm}_geom").id for nm in sim.names}
    lateral = LateralHold(sim, exclude={idx[x] for x in (first, second) if x is not None})

    def park_rod():
        dt.qpos[sim.slide_qadr], dt.qvel[sim.slide_dof] = 0.0, 0.0

    def run(seconds, hold=()):
        for _ in range(int(seconds / step)):
            for jq, jv, p in hold:
                dt.qpos[jq:jq + 3], dt.qvel[jv:jv + 6] = p, 0.0
            park_rod()
            lateral.step(dt)

    def drag(name, dirn, parked):
        """Drive block ``name`` along ``dirn`` until clear of every other block; returns (travel m, peak force N, clear)."""
        tb = sim.block_ids[idx[name]]
        jq, jv = m.jnt_qposadr[m.body_jntadr[tb]], m.jnt_dofadr[m.body_jntadr[tb]]
        tg = m.geom(f"{name}_geom").id
        p0, quat = dt.qpos[jq:jq + 3].copy(), dt.qpos[jq + 3:jq + 7].copy()
        peak, clear_at, f6, k = 0.0, None, np.zeros(6), 0
        for k in range(int(max_travel / (v * step))):
            a = k * step * v
            dt.qpos[jq:jq + 3], dt.qpos[jq + 3:jq + 7] = p0 + dirn * a, quat
            dt.qvel[jv:jv + 3], dt.qvel[jv + 3:jv + 6] = dirn * v, 0.0
            for pq, pv, pp in parked:
                dt.qpos[pq:pq + 3], dt.qvel[pv:pv + 6] = pp, 0.0
            park_rod()
            lateral.step(dt)
            if k % 5:
                continue
            touching, f = False, 0.0
            for i in range(dt.ncon):
                c = dt.contact[i]
                if tg in (c.geom1, c.geom2) and (c.geom2 if c.geom1 == tg else c.geom1) in block_geoms:
                    touching = True
                    mujoco.mj_contactForce(m, dt, i, f6)
                    f += float((c.frame.reshape(3, 3).T @ f6[:3]) @ dirn) * (1.0 if c.geom2 == tg else -1.0)
            peak = max(peak, -f)
            if not touching and clear_at is None:
                clear_at = a
            if clear_at is not None and a - clear_at > 0.010:
                break
        travel = k * step * v
        # lift clear, then park far away while the tower settles
        far = np.array([5.0 + len(parked), 5.0, 1.0])
        dt.qpos[jq:jq + 3] = p0 + dirn * travel + np.array([0, 0, LIFT])
        return travel, peak, clear_at is not None, (jq, jv, far)

    def measure(rest, removed):
        now = sim.poses()
        keep = [i for i in range(len(sim.names)) if sim.dynamic[i] and sim.names[i] not in removed]
        mv = now[:, :3] - rest[:, :3]
        sh = 1000 * np.linalg.norm(mv[keep, :2], axis=1)
        dr = -1000 * mv[keep, 2]
        tl = np.array([X._tilt_deg(dt.xmat[sim.block_ids[i]].reshape(3, 3)) for i in keep])
        sp = [1000 * float(np.linalg.norm(dt.cvel[sim.block_ids[i]][3:])) for i in keep]
        collapsed = bool(tl.max() > X.COLLAPSE_TILT_DEG or dr.max() > X.COLLAPSE_DROP_MM or sh.max() > X.COLLAPSE_SHIFT_MM or max(sp) > X.COLLAPSE_SPEED_MM_S)
        return dict(disturbance=float(np.max(sh + 2 * tl + np.maximum(dr, 0))), collapsed=collapsed, max_shift_mm=float(sh.max()),
                    max_tilt_deg=float(tl.max()), worst=sim.names[keep[int(np.argmax(sh + 2 * tl + np.maximum(dr, 0)))]])

    mujoco.mj_resetData(m, dt)
    mujoco.mj_forward(m, dt)
    run(0.6)
    lateral.capture(dt)
    rest = sim.poses()
    run(settle_after)
    baseline = measure(rest, ())
    if first is not None:
        travel1, f1, clear1, park1 = drag(first, d0, [])
        run(settle_after, hold=[park1])
        after1 = measure(rest, (first,))
        out = dict(block=int(block), direction=d0[:2].tolist(), baseline=baseline, travel1_mm=1000 * travel1, pull1_N=f1, clear1=clear1, after1=after1)
        parked = [park1]
    else:
        out = dict(block=None, direction=d0[:2].tolist(), baseline=baseline, travel1_mm=0.0, pull1_N=0.0, clear1=True, after1=baseline)
        parked = []
    if second is not None:
        face, n, _ = X.face_geometry(state, int(then_marker))
        travel2, f2, clear2, park2 = drag(second, -n / np.linalg.norm(n), parked)
        run(settle_after, hold=[*parked, park2])
        out.update(travel2_mm=1000 * travel2, pull2_N=f2, clear2=clear2, after2=measure(rest, tuple(x for x in (first, second) if x)))
    return out


def summarize_two_step(results: list[dict], weights) -> dict:
    """Weighted outcome over the particles. Risk: a collapse 100, a stacked block that does not rest in its slot 40, a pull the fingers may not
    hold 30, a push over the force warning 30, then the disturbance (mm-like)."""
    w = np.asarray(weights, float)
    ok = [(wi, r) for wi, r in zip(w, results) if r is not None]
    if not ok:
        return dict(valid=False)
    ws = np.array([wi for wi, _ in ok])
    ws = ws / ws.sum()
    rs = [r for _, r in ok]
    p_collapse = float(sum(wi * r["collapsed"] for wi, r in zip(ws, rs)))
    p_place = float(sum(wi * (not r["placed"]) for wi, r in zip(ws, rs)))
    p_slip = float(sum(wi * (r["pull_force_N"] > GRIP_HOLD_N) for wi, r in zip(ws, rs)))
    p_force = float(sum(wi * (r["peak_force_N"] > X.FORCE_WARN) for wi, r in zip(ws, rs)))
    dist = float(sum(wi * r["disturbance"] for wi, r in zip(ws, rs)))
    risk = 100 * p_collapse + 40 * p_place + 30 * p_slip + 30 * p_force + dist
    return dict(valid=True, p_collapse=p_collapse, p_place_fail=p_place, p_slip=p_slip, p_force_over=p_force, p_not_removed=0.0,
                disturbance_mm=dist, peak_force_N=float(sum(wi * r["peak_force_N"] for wi, r in zip(ws, rs))),
                pull_force_N=float(sum(wi * r["pull_force_N"] for wi, r in zip(ws, rs))),
                out_after_push_mm=float(sum(wi * r["out_after_push_mm"] for wi, r in zip(ws, rs))),
                place_layer=rs[0]["place_layer"], place_slot=rs[0]["place_slot"], place_base_m=rs[0]["place_base_m"], place_yaw_deg=rs[0]["place_yaw_deg"],
                risk=risk, n=len(rs))
