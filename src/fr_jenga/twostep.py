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
PUSHED_TILT_DEG, PUSHED_DROP_MM = 4.0, 5.0  # the pushed block counts as tipped beyond these (the grasp tolerates ~8-10 mm at its end)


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


PLACE_GAPS = (0.0, 0.008, 0.011, 0.015)  # m: set-down distances from a single neighbour tried with place_options (0: straight on the slot)
SLIDE_V, SLIDE_STOP_N = 0.006, 5.0  # the held slide onto the neighbour (franka/23_two_step.py held_slide)


def imagine_two_step(state: dict, marker: int, particle, base, *, push_fraction: float = PUSH_FRACTION, settle_after: float = 1.0,
                     place_options: bool = False) -> dict:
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
    # (2026-11-17, marker 45 on layer 7 over an empty slot of layer 6: pushed 64 mm towards the empty side, its centre of mass passed the edge
    # of the block below and it tipped 21 deg; the gripper cannot take a block like that, and the twin's kinematic grasp took it anyway)
    pushed_tilt = X._tilt_deg(dt.xmat[tb].reshape(3, 3))
    pushed_drop = -1000 * float(pushed[2] - rest[ti, 2])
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
    mean_xy = None
    if not new_layer:  # follow the blocks already in that layer (the tower leans a little)
        mean_xy = np.mean([p[:2] - across[:2] * (sl - 1) * gap for sl, p in layers[L_top].items()], axis=0)
        centre[:2] = mean_xy + across[:2] * (slot - 1) * gap
    qy = np.array([math.cos(yaw_l / 2), 0.0, 0.0, math.sin(yaw_l / 2)])
    # (2026-11-14, marker 84: no go only for P(not placed) 0.52) let go 2 mm above the uneven stacked top, the block slid ~25 mm in some
    # particles; the real one is lowered until it touches, pushed in and aligned. It keeps its sideways place here; free to tilt and sink,
    # so a slot without support still fails (tilt, drop)

    def slot_centre(sl):
        c = np.array([0.0, 0.0, z_new]) + across * (sl - 1) * gap
        if mean_xy is not None:
            c[:2] = mean_xy + across[:2] * (sl - 1) * gap
        return c

    def force_from(other_geom, direction):
        """Force of ``other_geom`` on the target along ``direction`` (N, positive = pushes it that way)."""
        total, f6 = 0.0, np.zeros(6)
        for i in range(dt.ncon):
            c = dt.contact[i]
            if {c.geom1, c.geom2} == {tgeom, other_geom}:
                mujoco.mj_contactForce(m, dt, i, f6)
                fw = c.frame.reshape(3, 3).T @ f6[:3]  # geom1 on geom2
                total += float((fw if c.geom2 == tgeom else -fw) @ direction)
        return total

    def set_down(c_sl, g, to_nb, nb_name):
        """(2026-11-17, operator) The block as the robot sets it down: ``g`` from its single neighbour (``to_nb`` points at it), lowered onto
        the layer, slid onto the neighbour while still held (stopping at SLIDE_STOP_N), let go; it keeps its sideways place while it settles
        (the real one is pushed in and aligned after). Returns (sideways gap left to the neighbour mm or None, neighbour moved mm)."""
        place = c_sl - (to_nb * g if to_nb is not None else 0.0) + np.array([0, 0, PLACE_DROP])
        dt.qpos[jq:jq + 3], dt.qpos[jq + 3:jq + 7], dt.qvel[jv:jv + 6] = place, qy, 0.0
        xy = place[:2].copy()
        for _ in range(int(0.3 / step)):  # lowered until it sits
            hold_rod(s_end - 0.020)
            dt.qpos[jq:jq + 2], dt.qvel[jv:jv + 2] = xy, 0.0
            hold.step(dt)
        nb_i = idx.get(nb_name) if nb_name else None
        nb0 = dt.xpos[sim.block_ids[nb_i]].copy() if nb_i is not None else None
        if nb_i is not None and g > 0:
            ng = m.geom(f"{nb_name}_geom").id
            travel, dmax = 0.0, g + 0.002
            while travel < dmax:
                travel += SLIDE_V * step
                xy = place[:2] + to_nb[:2] * travel
                dt.qpos[jq:jq + 2], dt.qvel[jv:jv + 2] = xy, to_nb[:2] * SLIDE_V
                hold_rod(s_end - 0.020)
                hold.step(dt)
                if -force_from(ng, to_nb) > SLIDE_STOP_N:
                    break
        for _ in range(int(1.0 / step)):  # let go; it keeps its sideways place (pushed in and aligned in reality)
            hold_rod(s_end - 0.020)
            dt.qpos[jq:jq + 2], dt.qvel[jv:jv + 2] = xy, 0.0
            hold.step(dt)
        if nb_i is None:
            return None, 0.0
        side = float((dt.xpos[sim.block_ids[nb_i]] - dt.qpos[jq:jq + 3]) @ to_nb)
        return 1000 * (abs(side) - scene.block_dimensions[1]), 1000 * float(np.linalg.norm((dt.xpos[sim.block_ids[nb_i]] - nb0)[:2]))

    def neighbour_of(sl):
        if new_layer:
            return None, None
        nbs = [t for t in layers[L_top] if abs(t - sl) == 1]
        if len(nbs) != 1:
            return None, None
        return across * (1.0 if nbs[0] > sl else -1.0), f"block_{L_new:02d}_{nbs[0]}"

    options = []
    if place_options:
        free = [1] if new_layer else [sl for sl in (1, 0, 2) if sl not in layers[L_top]]
        for sl in free:
            to_nb, nbn = neighbour_of(sl)
            for g in (PLACE_GAPS if to_nb is not None else (0.0,)):
                options.append((sl, g, to_nb, nbn))
    else:
        to_nb, nbn = neighbour_of(slot)
        options.append((slot, 0.0, to_nb, nbn))  # as before: straight onto the slot
    snap = (dt.qpos.copy(), dt.qvel.copy(), dt.act.copy(), float(dt.time))
    tried, best = [], None
    for sl, g, to_nb, nbn in options:
        dt.qpos[:], dt.qvel[:], dt.act[:] = snap[0], snap[1], snap[2]
        dt.time = snap[3]
        mujoco.mj_forward(m, dt)
        c_sl = slot_centre(sl)
        gap_left, nb_moved = set_down(c_sl, g, to_nb, nbn)
        err_xy = 1000 * float(np.linalg.norm(dt.qpos[jq:jq + 2] - c_sl[:2]))
        err_z = 1000 * float(dt.qpos[jq + 2] - c_sl[2])
        tilt = X._tilt_deg(dt.xmat[tb].reshape(3, 3))
        ok = bool(abs(err_z) < PLACE_TOL_MM and err_xy < 2 * PLACE_TOL_MM and tilt < PLACE_TILT_DEG)
        # resting level in its slot first, then against its neighbour (gap left), then the neighbour left where it was
        score = (0.0 if ok else 100.0) + 2.0 * tilt + abs(err_z) + (max(0.0, gap_left) if gap_left is not None else 0.0) + 2.0 * nb_moved
        rec = dict(slot=int(sl), gap_mm=1000 * g, placed=ok, tilt_deg=tilt, drop_mm=-err_z, gap_left_mm=gap_left, neighbour_moved_mm=nb_moved,
                   score=score)
        tried.append(rec)
        if best is None or score < best[0]["score"]:
            best = (rec, (dt.qpos.copy(), dt.qvel.copy(), dt.act.copy(), float(dt.time)), c_sl)
    rec, fin, centre = best
    dt.qpos[:], dt.qvel[:], dt.act[:] = fin[0], fin[1], fin[2]
    dt.time = fin[3]
    mujoco.mj_forward(m, dt)
    slot = rec["slot"]
    final = sim.poses()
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
                out_after_push_mm=1000 * out_after_push, pushed_tilt_deg=pushed_tilt, pushed_drop_mm=pushed_drop,
                tipped=bool(pushed_tilt > PUSHED_TILT_DEG or pushed_drop > PUSHED_DROP_MM), collapsed=collapsed, disturbance=disturbance, max_shift_mm=max_shift, max_drop_mm=max_drop,
                max_tilt_deg=max_tilt, placed=rec["placed"], placed_error_mm=abs(rec["drop_mm"]), place_gap_mm=rec["gap_mm"], place_tried=tried,
                placed_tilt_deg=placed_tilt, place_layer=L_new, place_slot=slot, place_base_m=place_base.tolist(), place_yaw_deg=math.degrees(yaw_l),
                removed=True)


PLACE_AIM_ERR = 0.004  # m: each set-down is also tried this much nearer to and further from the neighbour (the robot's aim)
ROW_PUSHES = (0.0, 0.004, 0.008, 0.012)  # m: the held slide goes on this far past the touch, shifting the row (operator, 2026-11-17)
ROW_PUSH_STOP_N = 10.0  # N: the row push stops on this (the robot's guard)


def imagine_place(state: dict, block: int, particle, base, *, gaps=PLACE_GAPS, aim=PLACE_AIM_ERR, pushes=ROW_PUSHES, only_slots=None) -> dict:
    """(operator, 2026-11-17: "it should get the best motion and placement from the simulation") Where and how to set the next block down
    on top, once per round: block ``block`` (out of the tower by then) is set down on each free slot of the top layer (a full layer: the
    middle of a new one), next to a single neighbour ``gaps`` from it then slid onto it while still held (SLIDE_STOP_N), let go. Each
    set-down is also tried ``aim`` nearer to and further from the neighbour; its score is the worst of the three. Only the top three
    layers move (placing does not reach lower): ~10 s instead of a full extraction run. Returns {(slot, gap mm): worst-case record} and the
    layer it goes on."""
    from fr_jenga.calibration import PushSim, PushSpec

    scene, names = X.build_scene(state, particle, base)
    target = names[int(block)]
    L_blk = state["blocks"][str(int(block))]["layer"]
    tops = max(b["layer"] for k, b in state["blocks"].items() if int(k) != int(block))
    spec = PushSpec(target=target, direction=np.array([1.0, 0, 0]), tip_start=np.array([0.0, 0.0, 3.0]), s=np.array([0.0, 1e-4]), t=np.array([0.0, 0.001]))
    # (2026-11-18: "contact 0 is between two static bodies") frozen blocks that overlap in the scan (one sticking out) stay movable, as in
    # imagine_two_step; if MuJoCo still refuses, everything below the top moves (slower, same result)
    try:
        sim = PushSim(scene, spec, freeze_below=max(0, tops - 2), keep_dynamic=frozenset({L_blk}) | frozenset(X.sticking_out_layers(state)))
        mujoco.mj_forward(sim.model, sim.data)
        mujoco.mj_step(sim.model, sim.data)
    except Exception:  # noqa: BLE001
        sim = PushSim(scene, spec, freeze_below=0, keep_dynamic=frozenset({L_blk}))
    m, dt = sim.model, sim.data
    step = m.opt.timestep
    idx = {nm: i for i, nm in enumerate(sim.names)}
    ti = idx[target]
    tb = sim.block_ids[ti]
    jq, jv = m.jnt_qposadr[m.body_jntadr[tb]], m.jnt_dofadr[m.body_jntadr[tb]]
    tgeom = m.geom(f"{target}_geom").id
    # the top layer's blocks may slide (the row push moves them; 2 s is too short for the creep LateralHold is there for)
    hold = LateralHold(sim, exclude={ti} | {i for nm, i in idx.items() if int(nm.split("_")[1]) == tops})

    def park_rod():
        dt.qpos[sim.slide_qadr], dt.qvel[sim.slide_dof] = 0.0, 0.0

    mujoco.mj_resetData(m, dt)
    mujoco.mj_forward(m, dt)
    dt.qpos[jq:jq + 3], dt.qvel[jv:jv + 6] = np.array([5.0, 5.0, 1.0]), 0.0  # the block is out of the tower
    for _ in range(int(0.6 / step)):
        park_rod()
        dt.qpos[jq:jq + 3], dt.qvel[jv:jv + 6] = np.array([5.0, 5.0, 1.0]), 0.0
        mujoco.mj_step(m, dt)
    hold.capture(dt)
    poses = sim.poses()
    layers: dict[int, dict[int, np.ndarray]] = {}
    for nm, i in idx.items():
        if i != ti:
            layers.setdefault(int(nm.split("_")[1]), {})[int(nm.split("_")[2])] = poses[i, :3]
    L_top = max(layers)
    new_layer = len(layers[L_top]) == 3
    L_new = L_top + 1 if new_layer else L_top
    h = scene.block_dimensions[2]
    z_new = float(np.mean([p[2] for p in layers[L_top].values()])) + (h if new_layer else 0.0)
    yaw_l = scene.tower_yaw + (L_new % 2) * math.pi / 2
    if L_new % 2 == 1:
        across = np.array([math.cos(scene.tower_yaw), math.sin(scene.tower_yaw), 0.0])
    else:
        across = np.array([-math.sin(scene.tower_yaw), math.cos(scene.tower_yaw), 0.0])
    gap = scene.block_dimensions[1] + scene.spacing
    mean_xy = None if new_layer else np.mean([p[:2] - across[:2] * (sl - 1) * gap for sl, p in layers[L_top].items()], axis=0)
    qy = np.array([math.cos(yaw_l / 2), 0.0, 0.0, math.sin(yaw_l / 2)])
    snap = (dt.qpos.copy(), dt.qvel.copy(), dt.act.copy(), float(dt.time))

    def run(c_sl, offset, to_nb, nb_name, slide_to, extra=0.0):
        dt.qpos[:], dt.qvel[:], dt.act[:] = snap[0], snap[1], snap[2]
        dt.time = snap[3]
        place = c_sl + offset + np.array([0, 0, PLACE_DROP])
        dt.qpos[jq:jq + 3], dt.qpos[jq + 3:jq + 7], dt.qvel[jv:jv + 6] = place, qy, 0.0
        mujoco.mj_forward(m, dt)
        xy = place[:2].copy()
        for _ in range(int(0.3 / step)):
            park_rod()
            dt.qpos[jq:jq + 2], dt.qvel[jv:jv + 2] = xy, 0.0
            hold.step(dt)
        nb_i = idx.get(nb_name) if nb_name else None
        nb0 = dt.xpos[sim.block_ids[nb_i]].copy() if nb_i is not None else None
        if nb_i is not None and slide_to > 0:
            ng = m.geom(f"{nb_name}_geom").id
            travel, touched = 0.0, None
            while travel < slide_to + extra:
                travel += SLIDE_V * step
                xy = place[:2] + to_nb[:2] * travel
                dt.qpos[jq:jq + 2], dt.qvel[jv:jv + 2] = xy, to_nb[:2] * SLIDE_V
                park_rod()
                hold.step(dt)
                f, f6, pen = 0.0, np.zeros(6), 0.0
                for i in range(dt.ncon):
                    c = dt.contact[i]
                    if {c.geom1, c.geom2} == {tgeom, ng}:
                        mujoco.mj_contactForce(m, dt, i, f6)
                        fw = c.frame.reshape(3, 3).T @ f6[:3]
                        f += float((fw if c.geom2 == tgeom else -fw) @ to_nb)
                        pen = max(pen, -float(c.dist))
                if extra > 0:  # (operator: "push the blocks a bit while placing") on past the touch by ``extra``, the row moving with it
                    if touched is None and -f > 0.5:
                        touched = travel
                    if touched is not None and travel >= touched + extra or -f > ROW_PUSH_STOP_N:
                        xy = xy - to_nb[:2] * pen
                        break
                elif -f > SLIDE_STOP_N:
                    # MuJoCo's soft contact let it sink into the neighbour to reach the force; the real block stops where it touches
                    xy = xy - to_nb[:2] * pen
                    break
        for _ in range(int(1.0 / step)):
            park_rod()
            dt.qpos[jq:jq + 2], dt.qvel[jv:jv + 2] = xy, 0.0
            hold.step(dt)
        err_z = 1000 * float(dt.qpos[jq + 2] - c_sl[2])
        tilt = X._tilt_deg(dt.xmat[tb].reshape(3, 3))
        # every block of that layer (the pushed row too) still level at its height
        row = [i for nm, i in idx.items() if i != ti and int(nm.split("_")[1]) == L_new]
        row_bad = any(X._tilt_deg(dt.xmat[sim.block_ids[i]].reshape(3, 3)) > PLACE_TILT_DEG or
                      abs(dt.xpos[sim.block_ids[i]][2] - c_sl[2]) > PLACE_TOL_MM / 1000 for i in row)
        ok = bool(abs(err_z) < PLACE_TOL_MM and tilt < PLACE_TILT_DEG and not row_bad)
        gap_left = nb_moved = 0.0
        if nb_i is not None:
            side = float((dt.xpos[sim.block_ids[nb_i]] - dt.qpos[jq:jq + 3]) @ to_nb)
            gap_left = 1000 * (abs(side) - scene.block_dimensions[1])
            nb_moved = 1000 * float(np.linalg.norm((dt.xpos[sim.block_ids[nb_i]] - nb0)[:2]))
        score = (0.0 if ok else 100.0) + 2.0 * tilt + abs(err_z) + max(0.0, gap_left) + (0.2 if extra > 0 else 2.0) * nb_moved
        return dict(placed=ok, tilt_deg=tilt, drop_mm=-err_z, gap_left_mm=gap_left, neighbour_moved_mm=nb_moved, score=score)

    out = {}
    free = [1] if new_layer else [sl for sl in (1, 0, 2) if sl not in layers[L_top]]
    if only_slots is not None:  # (2026-12-13) one process per (particle, slot): the same options, in parallel
        free = [sl for sl in free if sl in only_slots]
    for sl in free:
        c_sl = np.array([0.0, 0.0, z_new]) + across * (sl - 1) * gap
        if mean_xy is not None:
            c_sl[:2] = mean_xy + across[:2] * (sl - 1) * gap
        nbs = [] if new_layer else [t for t in layers[L_top] if abs(t - sl) == 1]
        to_nb = across * (1.0 if nbs[0] > sl else -1.0) if len(nbs) == 1 else None
        nbn = f"block_{L_new:02d}_{nbs[0]}" if len(nbs) == 1 else None
        for g in (gaps if to_nb is not None else (0.0,)):
            for x in (pushes if to_nb is not None and g > 0 else (0.0,)):
                recs = []
                for e in ((0.0, -aim, aim) if to_nb is not None else (0.0,)):  # e > 0: the robot set it down nearer to the neighbour
                    off = (-to_nb * (g - e)) if to_nb is not None else np.zeros(3)
                    recs.append(run(c_sl, off, to_nb, nbn, (g - e) + 0.002 if g > 0 else 0.0, extra=x))
                worst = max(recs, key=lambda r: r["score"])
                out[(int(sl), round(1000 * g, 1), round(1000 * x, 1))] = dict(worst, score=worst["score"], placed_all=all(r["placed"] for r in recs))
    return dict(layer=L_new, options=out)


def summarize_place(results: list[dict], weights) -> dict | None:
    """The set-down with the best weighted (worst-case) score over the particles: {layer, slot, gap_mm, p_placed, score, options}."""
    agg: dict = {}
    w = np.asarray(weights, float)
    ok = [(wi, r) for wi, r in zip(w, results) if r]
    if not ok:
        return None
    for wi, r in ok:
        for k, t in r["options"].items():
            a = agg.setdefault(k, dict(w=0.0, score=0.0, placed=0.0, gap_left=0.0, nb=0.0))
            a["w"] += wi
            a["score"] += wi * t["score"]
            a["placed"] += wi * t["placed_all"]
            a["gap_left"] += wi * t["gap_left_mm"]
            a["nb"] += wi * t["neighbour_moved_mm"]
    rows = [dict(slot=k[0], gap_mm=k[1], push_mm=k[2] if len(k) > 2 else 0.0, score=a["score"] / a["w"], p_placed=a["placed"] / a["w"],
                 gap_left_mm=a["gap_left"] / a["w"], neighbour_moved_mm=a["nb"] / a["w"]) for k, a in agg.items() if a["w"] > 0]
    rows.sort(key=lambda r: r["score"])
    return dict(rows[0], layer=ok[0][1]["layer"], options=rows)


def imagine_tipped_pull(state: dict, block: int, pos, rot, pull_dir, pull_len: float, particle, base, *, settle: float = 1.0,
                        settle_after: float = 1.0, up_deg: float | None = 2.0) -> dict:
    """(2026-11-17, marker 45) The tower as scanned before the push (``state``) with block ``block`` put where it ended up, tipped over the
    edge below it: centre ``pos`` and rotation ``rot`` (base frame, the scan after the push). It settles (does it stay on the edge?), then
    the gripper pulls it rigidly along ``pull_dir`` for ``pull_len`` (franka/23_two_step.py pull_tipped: along the block, 2 deg up) and
    carries it away; the rest of the tower settles. Returns how far the tipped block moved while it settled, the pull force and how the
    rest of the tower moved (against the tower settled as scanned before the push)."""
    from scipy.spatial.transform import Rotation

    from fr_jenga.calibration import PushSim, PushSpec

    scene, names = X.build_scene(state, particle, base)
    cx, cy = state["tower"]["center_base_xy_m"]
    shift = np.array([-cx, -cy, base.robot_base_position[2]])
    target = names[int(block)]
    layer = state["blocks"][str(int(block))]["layer"]
    d0 = np.asarray(pull_dir, float) / np.linalg.norm(pull_dir)
    spec = PushSpec(target=target, direction=d0, tip_start=np.array([0.0, 0.0, 3.0]), s=np.array([0.0, 1e-4]), t=np.array([0.0, 0.001]))
    sim = PushSim(scene, spec, freeze_below=max(0, layer - 2), keep_dynamic=X.sticking_out_layers(state))
    m, dt = sim.model, sim.data
    step = m.opt.timestep
    idx = {nm: i for i, nm in enumerate(sim.names)}
    ti = idx[target]
    tb = sim.block_ids[ti]
    jq, jv = m.jnt_qposadr[m.body_jntadr[tb]], m.jnt_dofadr[m.body_jntadr[tb]]
    tgeom = m.geom(f"{target}_geom").id
    hold = LateralHold(sim, exclude={ti})

    def park_rod():
        dt.qpos[sim.slide_qadr], dt.qvel[sim.slide_dof] = 0.0, 0.0

    mujoco.mj_resetData(m, dt)
    mujoco.mj_forward(m, dt)
    for _ in range(int(0.6 / step)):
        park_rod()
        mujoco.mj_step(m, dt)
    hold.capture(dt)
    rest = sim.poses()
    # the block as it lies now
    x, y, z, w = Rotation.from_matrix(np.asarray(rot, float)).as_quat()
    p_tip = np.asarray(pos, float) + shift
    dt.qpos[jq:jq + 3], dt.qpos[jq + 3:jq + 7], dt.qvel[jv:jv + 6] = p_tip, (w, x, y, z), 0.0
    mujoco.mj_forward(m, dt)
    for _ in range(int(settle / step)):
        park_rod()
        hold.step(dt)
    p_set = dt.qpos[jq:jq + 3].copy()
    q_set = dt.qpos[jq + 3:jq + 7].copy()
    settled_move = 1000 * float(np.linalg.norm(p_set - p_tip))
    settled_tilt = X._tilt_deg(dt.xmat[tb].reshape(3, 3))
    tipped_rest = sim.poses()
    if up_deg is not None:  # as the robot does after its live look: along the block as it lies now, ``up_deg`` higher
        ax = dt.xmat[tb].reshape(3, 3)[:, 0]
        ax = ax if ax @ d0 > 0 else -ax
        nh = np.array([ax[0], ax[1], 0.0]) / np.linalg.norm(ax[:2])
        psi = math.asin(float(np.clip(-ax[2], -1, 1))) - math.radians(up_deg)
        d0 = nh * math.cos(psi) - np.array([0, 0, 1.0]) * math.sin(psi)

    def contact_force_on_target():
        """(holding back along the pull, N; the largest single contact force, N)"""
        back, big, f6 = 0.0, 0.0, np.zeros(6)
        for i in range(dt.ncon):
            c = dt.contact[i]
            if tgeom in (c.geom1, c.geom2) and sim.pusher_geom not in (c.geom1, c.geom2):
                mujoco.mj_contactForce(m, dt, i, f6)
                fw = c.frame.reshape(3, 3).T @ f6[:3]  # geom1 on geom2
                f_on_t = fw if c.geom2 == tgeom else -fw
                back -= float(f_on_t @ d0)
                big = max(big, float(np.linalg.norm(fw)))
        return back, big

    pull_peak = contact_peak = 0.0
    nsteps = int(pull_len / V_PULL / step)
    for k in range(nsteps):
        a = min(k * step * V_PULL, pull_len)
        dt.qpos[jq:jq + 3], dt.qpos[jq + 3:jq + 7] = p_set + d0 * a, q_set
        dt.qvel[jv:jv + 3], dt.qvel[jv + 3:jv + 6] = d0 * V_PULL, 0.0
        park_rod()
        hold.step(dt)
        if k % 5 == 0:
            fb, fbig = contact_force_on_target()
            pull_peak, contact_peak = max(pull_peak, fb), max(contact_peak, fbig)
    for _ in range(int(settle_after / step)):
        dt.qpos[jq:jq + 3], dt.qvel[jv:jv + 6] = np.array([5.0, 5.0, 1.0]), 0.0
        park_rod()
        hold.step(dt)
    final = sim.poses()
    keep_i = [i for i in range(len(sim.names)) if i != ti and sim.dynamic[i]]

    def moved(a, b):
        mv = b[:, :3] - a[:, :3]
        return 1000 * np.linalg.norm(mv[keep_i, :2], axis=1), -1000 * mv[keep_i, 2]

    sh0, dr0 = moved(rest, tipped_rest)
    sh1, dr1 = moved(rest, final)
    tilt1 = [X._tilt_deg(dt.xmat[sim.block_ids[i]].reshape(3, 3)) for i in keep_i]
    speeds = [1000 * float(np.linalg.norm(dt.cvel[sim.block_ids[i]][3:])) for i in keep_i]
    collapsed = bool(max(tilt1) > X.COLLAPSE_TILT_DEG or max(dr1) > X.COLLAPSE_DROP_MM or max(sh1) > X.COLLAPSE_SHIFT_MM or max(speeds) > X.COLLAPSE_SPEED_MM_S)
    worst = int(np.argmax(sh1 + 2 * np.array(tilt1) + np.maximum(dr1, 0)))
    return dict(block=int(block), settled_move_mm=settled_move, settled_tilt_deg=settled_tilt, pull_force_N=pull_peak, contact_peak_N=contact_peak,
                pull_dir=d0.tolist(),
                tower_moves_while_tipped_mm=float(np.max(sh0 + np.maximum(dr0, 0))), disturbance=float(np.max(sh1 + 2 * np.array(tilt1) + np.maximum(dr1, 0))),
                worst_block=sim.names[keep_i[worst]], collapsed=collapsed)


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
    try:  # (2026-12-13, block 29 lying on the robot's stack: "contact 0 is between two static bodies") overlapping frozen blocks: all free
        mujoco.mj_resetData(sim.model, sim.data)
        mujoco.mj_forward(sim.model, sim.data)
        mujoco.mj_step(sim.model, sim.data)
    except Exception:  # noqa: BLE001
        sim = PushSim(scene, spec, freeze_below=0, keep_dynamic=X.sticking_out_layers(state))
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
    """Weighted outcome over the particles. Risk: a collapse 100, a pushed block that tips 60, a stacked block that does not rest in its slot
    40, a pull the fingers may not hold 30, a push over the force warning 30, then the disturbance (mm-like)."""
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
    p_tip = float(sum(wi * bool(r.get("tipped")) for wi, r in zip(ws, rs)))  # the pushed block tips over the edge below it (2026-11-17)
    dist = float(sum(wi * r["disturbance"] for wi, r in zip(ws, rs)))
    risk = 100 * p_collapse + 40 * p_place + 30 * p_slip + 30 * p_force + 60 * p_tip + dist
    return dict(valid=True, p_collapse=p_collapse, p_place_fail=p_place, p_slip=p_slip, p_force_over=p_force, p_tip=p_tip, p_not_removed=0.0,
                disturbance_mm=dist, peak_force_N=float(sum(wi * r["peak_force_N"] for wi, r in zip(ws, rs))),
                pull_force_N=float(sum(wi * r["pull_force_N"] for wi, r in zip(ws, rs))),
                out_after_push_mm=float(sum(wi * r["out_after_push_mm"] for wi, r in zip(ws, rs))),
                place_layer=rs[0]["place_layer"], place_slot=rs[0]["place_slot"], place_base_m=rs[0]["place_base_m"], place_yaw_deg=rs[0]["place_yaw_deg"],
                place_choice=place_choice(rs, ws), risk=risk, n=len(rs))


def place_choice(rs, ws):
    """(2026-11-17) The set-down every particle tried (slot, gap from the neighbour), scored over the particles (weighted mean score: resting
    level in its slot, against its neighbour, the neighbour undisturbed); None when the runs tried only the one set-down."""
    agg: dict = {}
    for wi, r in zip(ws, rs):
        for t in r.get("place_tried") or []:
            k = (t["slot"], round(t["gap_mm"], 1))
            a = agg.setdefault(k, dict(w=0.0, score=0.0, placed=0.0, gap_left=0.0, nb=0.0))
            a["w"] += wi
            a["score"] += wi * t["score"]
            a["placed"] += wi * t["placed"]
            a["gap_left"] += wi * (t["gap_left_mm"] or 0.0)
            a["nb"] += wi * t["neighbour_moved_mm"]
    if len(agg) < 2:
        return None
    rows = [dict(slot=k[0], gap_mm=k[1], score=a["score"] / a["w"], p_placed=a["placed"] / a["w"], gap_left_mm=a["gap_left"] / a["w"],
                 neighbour_moved_mm=a["nb"] / a["w"]) for k, a in agg.items() if a["w"] > 0]
    rows.sort(key=lambda r: r["score"])
    return dict(rows[0], options=rows)
