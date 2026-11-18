"""Imagined block extractions in the calibrated twin, and the particle belief over the twin's parameters.

The twin of a reconstructed tower is built with one parameter set (a *particle*: the four global contact parameters and the thickness
deficits of the three blocks of every layer, see ``scripts/calibration_fit_cma.py``). An extraction is imagined as the real one is executed:
the rod starts ``STANDOFF`` in front of the block's end face, moves slowly (``V_SLOW``) until the block is half way out, then ``V_FAST`` until it
is clear of the tower; the tower then settles for ``SETTLE_AFTER`` seconds. The outcome is read from the final poses.

The belief is a weighted set of particles drawn around the fitted model. A probe push on the real tower re-weights them by how well each
reproduces the observed force and block motions (importance weights, with jittered resampling when the effective sample size is small), so the
forecast of the extraction that follows uses the updated belief.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

STANDOFF = 0.030  # m, rod tip in front of the end face at the start of a stroke (as in franka/21_calibrate.py)
BLOCK_LENGTH = 0.152  # m
OVERSHOOT = 0.040  # m, rod travel beyond the tower's far face (6 mm left a loose block tipping on the edge in the twin; 40 mm clears it: 2026-11-10)
V_SLOW, V_FAST = 0.004, 0.400  # m/s: the first half of the block's travel at V_SLOW, then a hard acceleration up to V_FAST
ACCEL_SLOW, ACCEL_FAST, ACCEL_BRAKE = 0.010, 3.00, 4.00  # m/s^2: ramp to V_SLOW; the snap after half way; the stop at the end
# Harder extractions for a block that would stay in the tower (operator, 2026-11-12: "if there is a chance of getting stuck, always increase the
# acceleration and velocity"): level 0 is the standard stroke; each level adds overshoot, top speed and acceleration, and the robot's joint
# caps for the snap (fraction of the joint speed limit, rad/s^2; FR3 hardware: 10 rad/s^2) rise with it.
SNAP_LEVELS = (
    dict(overshoot=0.040, v_fast=0.400, a_fast=3.00, a_brake=4.00, qd_ratio=0.40, qdd=6.0),
    dict(overshoot=0.060, v_fast=0.550, a_fast=4.50, a_brake=6.00, qd_ratio=0.50, qdd=7.5),
    dict(overshoot=0.080, v_fast=0.700, a_fast=6.00, a_brake=8.00, qd_ratio=0.60, qdd=9.0),
)
SETTLE_AFTER = 2.0  # s the tower is simulated after the extraction
FORCE_WARN = 14.0  # N, peak predicted force above which an extraction is refused (the real stop is 17 N)
# collapse = in the imagined end state any block other than the target ...
COLLAPSE_TILT_DEG, COLLAPSE_DROP_MM, COLLAPSE_SHIFT_MM, COLLAPSE_SPEED_MM_S = 15.0, 10.0, 60.0, 20.0

GLOBALS = ("mu_block", "mu_tool", "solref_t", "impratio")
U_MAX = 1.5  # mm


def two_speed_profile(length: float, switch: float, v1: float = V_SLOW, v2: float = V_FAST, a1: float = ACCEL_SLOW, a2: float = ACCEL_FAST,
                      a_brake: float = ACCEL_BRAKE, dt: float = 0.001) -> np.ndarray:
    """Rod travel s(t) at 1 kHz over ``length`` metres: up to ``switch`` (the block half way out) at the slow speed ``v1``, then a hard
    acceleration ``a2`` up to ``v2`` so that the block leaves the tower fast and the block above is dragged as briefly as possible; the rod
    brakes at ``a_brake`` to stop at ``length``."""
    s, v = 0.0, 0.0
    out = [0.0]
    for _ in range(int(600 / dt)):
        v_stop = math.sqrt(2 * a_brake * max(length - s, 0.0))
        if s < switch:
            v = min(v + a1 * dt, v1, v_stop)
        else:
            v = min(v + a2 * dt, v2, v_stop)
        s += v * dt
        if s >= length - 1e-9 or v <= 1e-7:
            break
        out.append(s)
    out.append(length)
    # the speed averaged over 30 ms: the acceleration ramps up instead of stepping (a step is a jerk spike, which libfranka rejects as an
    # acceleration discontinuity); rescaled to end exactly at ``length``
    v = np.diff(np.array(out)) / dt
    k = int(round(0.030 / dt))
    v = np.convolve(v, np.ones(k) / k, mode="full")
    s_t = np.concatenate([[0.0], np.cumsum(v) * dt])
    return s_t * (length / s_t[-1])


def face_geometry(state: dict, marker: int):
    """(face centre, outward normal, block record) of the end face with sticker ``marker`` (base frame)."""
    b = state["blocks"][str(marker // 2)]
    yaw = math.radians(b["yaw_deg"])
    n = (1.0 if marker % 2 else -1.0) * np.array([math.cos(yaw), math.sin(yaw), 0.0])
    return np.array(b["position_base_m"]) + n * BLOCK_LENGTH / 2, n, b


def front_marker(block: dict):
    """The sticker whose end face looks towards the robot (the face the rod can reach)."""
    yaw = math.radians(block["yaw_deg"])
    for m in block["sticker_ids"]:
        if (1 if m % 2 else -1) * math.cos(yaw) < -0.5:
            return m
    return None


def push_support(state: dict, marker: int, push: float = 0.40 * BLOCK_LENGTH + 0.005, margin: float = 0.010, width: float = 0.050):
    """Does the block of ``marker`` stay level when the rod pushes that end face ``push`` further in? (2026-11-17, marker 45 on layer 7: slot
    0 of layer 6 below was empty; pushed 64 mm towards it, the block's centre passed the edge of the middle block below and it tipped 21 deg.)

    The blocks of the layer below cross it; each holds it up over its own width. After the push the block's centre (its weight; the blocks on
    top are left out, which is the cautious side) must lie inside the span of those supports under it, ``margin`` from either edge.
    Returns (ok, centre offset after the push m, (support from, support to) m along the block's axis from its present centre)."""
    b = state["blocks"][str(int(marker) // 2)]
    yaw = math.radians(b["yaw_deg"])
    axis = np.array([math.cos(yaw), math.sin(yaw)])
    face_out = 1.0 if int(marker) % 2 else -1.0  # odd stickers sit on the +axis end face
    delta = -face_out * push  # the push moves the block away from the pushed face
    c = np.array(b["position_base_m"][:2])
    lo_b, hi_b = delta - BLOCK_LENGTH / 2, delta + BLOCK_LENGTH / 2
    spans = []
    for o in state["blocks"].values():
        if o["layer"] != b["layer"] - 1:
            continue
        s0 = float((np.array(o["position_base_m"][:2]) - c) @ axis)
        a0, a1 = max(s0 - width / 2, lo_b), min(s0 + width / 2, hi_b)
        if a1 > a0:
            spans.append((a0, a1))
    if not spans:
        return False, delta, None
    lo, hi = min(x[0] for x in spans), max(x[1] for x in spans)
    return bool(lo + margin <= delta <= hi - margin), delta, (lo, hi)


# ------------------------------------------------------------------ belief
@dataclass
class Particle:
    globals: dict
    deficits: dict  # layer (str) -> [u0, u1, u2] mm


@dataclass
class Belief:
    particles: list[Particle]
    weights: np.ndarray
    history: list[dict] = field(default_factory=list)

    @classmethod
    def from_fit(cls, best_json: str | Path, n: int = 16, seed: int = 1, deficit_sigma: float = 0.3, layers=range(18)) -> "Belief":
        """The fitted model (particle 0, exactly) and ``n - 1`` perturbations of it: the global parameters log-normal (sigma 0.15, 0.3, 0.2, 0.3), the
        deficits of every layer normal with ``deficit_sigma`` mm; layers the fit never saw get half-normal deficits (sigma 0.5 mm)."""
        fit = json.loads(Path(best_json).read_text())
        rng = np.random.default_rng(seed)
        sig = dict(mu_block=0.15, mu_tool=0.3, solref_t=0.2, impratio=0.3)
        bounds = dict(mu_block=(0.05, 0.6), mu_tool=(0.02, 0.8), solref_t=(0.002, 0.02), impratio=(1.0, 30.0))
        fitted = {str(k): v for k, v in fit["deficits_mm"].items()}
        out = []
        for i in range(n):
            g = {k: float(fit["parameters"][k]) for k in GLOBALS}
            d = {str(l): [float(x) for x in fitted[str(l)]] if str(l) in fitted else [0.0, 0.0, 0.0] for l in layers}
            if i:
                for k in GLOBALS:
                    g[k] = float(np.clip(g[k] * math.exp(sig[k] * rng.normal()), *bounds[k]))
                for l, u in d.items():
                    if l in fitted:
                        d[l] = [float(np.clip(x + deficit_sigma * rng.normal(), 0, U_MAX)) for x in u]
                    else:
                        d[l] = [float(np.clip(abs(0.5 * rng.normal()), 0, U_MAX)) for _ in u]
            out.append(Particle(g, d))
        return cls(out, np.full(n, 1.0 / n))

    def ess(self) -> float:
        return float(1.0 / np.sum(self.weights ** 2))

    def reweight(self, loglik, label: str = "") -> None:
        ll = np.asarray(loglik, float)
        w = self.weights * np.exp(ll - ll.max())
        self.weights = w / w.sum()
        self.history.append(dict(label=label, loglik=ll.tolist(), weights=self.weights.tolist(), ess=self.ess()))

    def resample(self, rng: np.random.Generator, jitter: float = 0.1) -> None:
        """Systematic resampling when the effective sample size drops below half the particles; the copies are perturbed (``jitter`` of the
        prior spread) so the set does not collapse onto a few identical particles."""
        n = len(self.particles)
        if self.ess() >= n / 2:
            return
        idx = np.searchsorted(np.cumsum(self.weights), (rng.random() + np.arange(n)) / n)
        idx = np.minimum(idx, n - 1)
        new = []
        for i in idx:
            p = self.particles[i]
            g = {k: float(v * math.exp(jitter * 0.3 * rng.normal())) for k, v in p.globals.items()}
            d = {l: [float(np.clip(x + jitter * 0.3 * rng.normal(), 0, U_MAX)) for x in u] for l, u in p.deficits.items()}
            new.append(Particle(g, d))
        self.particles, self.weights = new, np.full(n, 1.0 / n)
        self.history.append(dict(label="resampled", ess=self.ess()))

    def pick(self, k: int, rng: np.random.Generator) -> list[int]:
        """Indices of ``k`` particles for a forecast: the highest weight first, then draws by weight (no repeats)."""
        k = min(k, len(self.particles))
        order = [int(np.argmax(self.weights))]
        w = self.weights.copy()
        w[order[0]] = 0
        while len(order) < k and w.sum() > 0:
            j = int(rng.choice(len(w), p=w / w.sum()))
            order.append(j)
            w[j] = 0
        return order

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(dict(particles=[dict(globals=p.globals, deficits=p.deficits) for p in self.particles],
                                              weights=self.weights.tolist(), history=self.history), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "Belief":
        d = json.loads(Path(path).read_text())
        return cls([Particle(p["globals"], p["deficits"]) for p in d["particles"]], np.array(d["weights"]), d.get("history", []))

    def mean_deficits(self) -> dict:
        return {l: [float(sum(w * p.deficits[l][i] for w, p in zip(self.weights, self.particles))) for i in range(3)] for l in self.particles[0].deficits}


# ------------------------------------------------------------------ twin
CALIB_TOWER_YAW_DEG = 130.0  # the tower frame of every calibration build (states 001-172 reconstructed at 127-132 deg)


CALIB_REFERENCE_STATE = "results/calibration/states/state_170.json"  # a full calibration-order build (blocks in their calibrated places)
_CALIB_REF: dict | None = None


def calib_slot(state: dict, slot: int, block: int | None = None) -> int:
    """The calibration's slot index for a block in ``slot`` of this reconstruction. The deficits belong to the PHYSICAL blocks: the operator
    rebuilds the tower in the same block order every time (operator, 2026-11-13), so a block's calibrated slot is the one it had in the
    calibration build, looked up by its block number; the reconstruction's slot numbering may differ (2026-11-13: the tower frame came out
    turned 180 deg, -43 deg, which numbered the outer slots the other way round: block 48 was slot 2, became slot 0). Without the block
    number, or for a block not in its calibration layer (stacked on top), the tower frame's turn decides."""
    global _CALIB_REF
    if block is not None:
        if _CALIB_REF is None:
            from pathlib import Path
            import json as _json
            p = Path(__file__).resolve().parents[2] / CALIB_REFERENCE_STATE
            _CALIB_REF = _json.loads(p.read_text())["blocks"] if p.exists() else {}
        ref, cur = _CALIB_REF.get(str(block)), state["blocks"].get(str(block))
        if ref is not None and cur is not None and ref["layer"] == cur["layer"]:
            return int(ref["slot"])
    d = (state["tower"]["yaw_deg"] - CALIB_TOWER_YAW_DEG + 180.0) % 360.0 - 180.0
    return 2 - slot if abs(d) > 90.0 else slot


def block_deficits(state: dict, deficits: dict, key=lambda layer: str(layer)) -> dict:
    """Each physical block's thickness deficit (mm) from its HOME place in the calibration order (state_170), wherever it is now: a block
    stacked on top keeps its own value (operator, 2026-11-13: the model belongs to the blocks, regardless of what is stacked where). Blocks
    without a calibrated home get none. ``key`` maps a home layer to the deficits' key (the fit's build keys)."""
    calib_slot(state, 0, -1)  # loads the reference
    out = {}
    for n in state["blocks"]:
        home = (_CALIB_REF or {}).get(str(n))
        if home is not None:
            u = deficits.get(key(home["layer"]))
            if u is not None:
                out[int(n)] = float(u[int(home["slot"])])
    return out


def thickness_from_deficits(state: dict, d: dict) -> dict:
    """Thickness change (m) of every block with a deficit, relative to the thickest block in its CURRENT layer."""
    by_layer: dict[int, list[float]] = {}
    for n, b in state["blocks"].items():
        if int(n) in d:
            by_layer.setdefault(b["layer"], []).append(d[int(n)])
    return {int(n): -(d[int(n)] - min(by_layer[b["layer"]])) / 1000.0 for n, b in state["blocks"].items() if int(n) in d}


def build_scene(state: dict, particle: Particle, base):
    """Twin scene of the reconstructed tower under one particle. Blocks absent from the state leave their slot empty; the deficits are relative to
    the thickest block that is present in the layer."""
    from fr_jenga.calibration import scene_from_state

    thickness = thickness_from_deficits(state, block_deficits(state, particle.deficits))  # by block identity (calibration order)
    scene, names, _ = scene_from_state(state, base, default_mass=0.155, thickness=thickness)
    g = particle.globals
    scene = replace(scene, block_block_friction=(g["mu_block"], 0.005, 0.0001), pusher_friction=(g["mu_tool"], 0.001, 0.0001),
                    contact_solref=(g["solref_t"], 1.0), contact_impratio=g["impratio"])
    return scene, names


def sticking_out_layers(state: dict) -> frozenset:
    """Layers with a block turned more than 5 deg or shifted more than 15 mm out of its slot (a falling block can hit it)."""
    return frozenset(state["blocks"][str(n)]["layer"] for n in abnormal_blocks(state, yaw_deg=5.0, axial_mm=15.0))


def _tilt_deg(R: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip(R[2, 2], -1, 1))))


def imagine(state: dict, marker: int, particle: Particle, base, *, mode: str = "extract", probe_mm: float = 10.0, v_slow: float = V_SLOW,
            v_fast: float = V_FAST, settle_after: float = SETTLE_AFTER, want_poses: bool = False, level: int = 0) -> dict:
    """One imagined push of the block owning sticker ``marker``: ``mode='extract'`` (the whole way out, slow then fast) or ``'probe'``
    (``probe_mm`` past the face at ``v_slow``). Returns the outcome metrics."""
    from fr_jenga.calibration import PushSim, PushSpec

    face, n, blk = face_geometry(state, marker)
    d = -n
    scene, names = build_scene(state, particle, base)
    cx, cy = state["tower"]["center_base_xy_m"]
    shift = np.array([-cx, -cy, base.robot_base_position[2]])
    tip0 = face + n * STANDOFF + shift
    if mode == "probe":
        length = STANDOFF + probe_mm / 1000
        s = _ramp_profile(length, v_slow)
    else:
        lv = SNAP_LEVELS[level]
        length = STANDOFF + BLOCK_LENGTH + lv["overshoot"]
        s = two_speed_profile(length, switch=STANDOFF + BLOCK_LENGTH / 2, v1=v_slow, v2=v_fast if level == 0 else lv["v_fast"],
                              a2=lv["a_fast"], a_brake=lv["a_brake"])
    t = np.arange(len(s)) * 0.001
    target = names[marker // 2]
    spec = PushSpec(target=target, direction=d, tip_start=tip0, s=s, t=t)
    layer = blk["layer"]
    # layers far below are welded (they only carry the load), except those with a block sticking out of the tower: the pulled block falls past
    # them and can hit it (2026-11-10: block 47 falling onto block 38, which was turned 41 deg and frozen in the twin)
    freeze, keep = max(0, layer - 2), sticking_out_layers(state)
    sim = PushSim(scene, spec, freeze_below=freeze, keep_dynamic=keep)
    skip = max(0.0, sim.face_distance() - 0.006)
    sim = PushSim(scene, spec.trimmed(skip), freeze_below=freeze, keep_dynamic=keep)
    out = sim.run(after=settle_after if mode == "extract" else 0.6)
    ss = out["s"] + skip
    force = out["force"]
    late = ss > STANDOFF + 0.6 * (probe_mm / 1000 if mode == "probe" else 0.0)
    force_late = float(force[late].mean()) if mode == "probe" and late.any() else float(force.max())
    moved = out["final"][:, :3] - out["rest"][:, :3]
    along = moved[:, :2] @ d[:2]
    idx = {nm: i for i, nm in enumerate(sim.names)}
    ti = idx[target]
    res = dict(marker=marker, block=int(marker // 2), layer=layer, slot=blk["slot"], peak_force_N=float(force.max()), force_N=force_late,
               target_along_mm=1000 * float(along[ti]))
    if mode == "probe":
        res["displacements_mm"] = {nm: 1000 * float(along[i]) for nm, i in idx.items() if i != ti}
        return res
    m = sim.model
    tilts, speeds = [], []
    for nm, i in idx.items():
        if i == ti or not sim.dynamic[i]:
            continue
        b = sim.block_ids[i]
        tilts.append(_tilt_deg(sim.data.xmat[b].reshape(3, 3)))
        speeds.append(1000 * float(np.linalg.norm(sim.data.cvel[b][3:])))
    keep = [i for nm, i in idx.items() if i != ti and sim.dynamic[i]]
    shift_h = 1000 * np.linalg.norm(moved[keep, :2], axis=1)
    drop = -1000 * moved[keep, 2]
    if want_poses:  # the end state in the base frame, block number -> [x, y, z, yaw deg, tilt deg] (blocks welded below the push stay where they are)
        inv = {nm: num for num, nm in names.items()}
        poses = {}
        for nm, i in idx.items():
            if i != ti and sim.dynamic[i] and nm in inv:
                p = out["final"][i]
                poses[inv[nm]] = [float(p[0] - shift[0]), float(p[1] - shift[1]), float(p[2] - shift[2]), math.degrees(float(p[3])),
                                  _tilt_deg(sim.data.xmat[sim.block_ids[i]].reshape(3, 3))]
        res["poses"] = poses
    res.update(removed=bool(abs(along[ti]) >= BLOCK_LENGTH - 0.012 or moved[ti, 2] < -0.02), max_shift_mm=float(shift_h.max()), max_drop_mm=float(drop.max()),
               max_tilt_deg=float(max(tilts)), max_speed_mm_s=float(max(speeds)))
    res["collapsed"] = bool(res["max_tilt_deg"] > COLLAPSE_TILT_DEG or res["max_drop_mm"] > COLLAPSE_DROP_MM or res["max_shift_mm"] > COLLAPSE_SHIFT_MM
                            or res["max_speed_mm_s"] > COLLAPSE_SPEED_MM_S)
    res["disturbance"] = float(np.max(shift_h + 2 * np.array(tilts)[:len(shift_h)] + np.maximum(drop, 0))) if len(shift_h) == len(tilts) else float(shift_h.max())
    return res


def _ramp_profile(length: float, v: float, accel: float = 0.01, dt: float = 0.001) -> np.ndarray:
    """Rod travel with ramps to the speed ``v`` and back to rest (the probe stroke of franka/21_calibrate.py)."""
    t_ramp = v / accel
    if length < v * t_ramp:
        t_ramp = math.sqrt(length / accel)
        v = accel * t_ramp
    total = (length - v * t_ramp) / v + 2 * t_ramp
    t = np.arange(0, total + dt, dt)
    s = np.where(t < t_ramp, 0.5 * accel * t ** 2, np.where(t < total - t_ramp, 0.5 * accel * t_ramp ** 2 + v * (t - t_ramp), length - 0.5 * accel * np.maximum(total - t, 0) ** 2))
    s[-1] = length
    return np.clip(s, 0, length)


# ------------------------------------------------------------------ scoring
def summarize(results: list[dict], weights: np.ndarray) -> dict:
    """Weighted outcome statistics of one candidate over the particles that were simulated."""
    w = np.asarray(weights, float) / np.sum(weights)
    ok = [r for r in results if r is not None]
    if not ok:
        return dict(valid=False)
    w = np.array([wi for wi, r in zip(w, results) if r is not None])
    w = w / w.sum()
    p_collapse = float(sum(wi * r["collapsed"] for wi, r in zip(w, ok)))
    p_force = float(sum(wi * (r["peak_force_N"] > FORCE_WARN) for wi, r in zip(w, ok)))
    p_fail = float(sum(wi * (not r["removed"]) for wi, r in zip(w, ok)))
    dist = float(sum(wi * r["disturbance"] for wi, r in zip(w, ok)))
    force = float(sum(wi * r["peak_force_N"] for wi, r in zip(w, ok)))
    # lower is better: a collapse costs 100, a refused force 30, an extraction that does not clear the tower 40, the rest is the size of the disturbance (mm-like)
    risk = 100 * p_collapse + 30 * p_force + 40 * p_fail + dist
    return dict(valid=True, p_collapse=p_collapse, p_force_over=p_force, p_not_removed=p_fail, disturbance_mm=dist, peak_force_N=force, risk=risk, n=len(ok))


# ------------------------------------------------------------------ outside the calibrated domain
ABNORMAL_YAW_DEG, ABNORMAL_AXIAL_MM = 10.0, 40.0


def abnormal_blocks(state: dict, yaw_deg: float = ABNORMAL_YAW_DEG, axial_mm: float = ABNORMAL_AXIAL_MM) -> dict[int, str]:
    """Blocks whose pose the twin was never calibrated for: turned more than ABNORMAL_YAW_DEG from their layer, or shifted more than
    ABNORMAL_AXIAL_MM along their own axis from the tower centre (a block dragged half out). Every calibration push had the blocks in their
    slots, so the twin's prediction of how such a block rests is not validated (2026-11-10: block 38 turned 42 deg and hanging out over the edge
    was predicted to stay put when the block on top of it, 41, would be pulled)."""
    import statistics

    c = np.array(state["tower"]["center_base_xy_m"])
    out = {}
    for layer in {b["layer"] for b in state["blocks"].values()}:
        blocks = {int(n): b for n, b in state["blocks"].items() if b["layer"] == layer}
        med = statistics.median(b["yaw_deg"] % 180 for b in blocks.values())
        for n, b in blocks.items():
            dyaw = abs((b["yaw_deg"] % 180 - med + 90) % 180 - 90)
            yaw = math.radians(b["yaw_deg"])
            axial = abs(float((np.array(b["position_base_m"][:2]) - c) @ np.array([math.cos(yaw), math.sin(yaw)]))) * 1000
            if dyaw > yaw_deg or axial > axial_mm:
                out[n] = f"block {n} (layer {layer}) turned {dyaw:.0f} deg / {axial:.0f} mm along its axis"
    return out


def _footprint_points(b: dict, step: float = 0.01) -> np.ndarray:
    yaw = math.radians(b["yaw_deg"])
    u, v = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    s, t = np.meshgrid(np.arange(-0.076, 0.0761, step), np.arange(-0.025, 0.0251, step))
    return np.array(b["position_base_m"][:2]) + s.reshape(-1, 1) * u + t.reshape(-1, 1) * v


def _inside(points: np.ndarray, b: dict) -> np.ndarray:
    yaw = math.radians(b["yaw_deg"])
    rel = points - np.array(b["position_base_m"][:2])
    return (np.abs(rel @ np.array([math.cos(yaw), math.sin(yaw)])) <= 0.076) & (np.abs(rel @ np.array([-math.sin(yaw), math.cos(yaw)])) <= 0.025)


def hazards(state: dict, marker: int, abnormal: dict[int, str] | None = None) -> list[str]:
    """Abnormal blocks (``abnormal_blocks``) in the layer directly above or below the candidate whose footprint overlaps the candidate's, or the
    candidate itself: pulling it changes how they are held, which the twin cannot be trusted to predict."""
    abnormal = abnormal_blocks(state) if abnormal is None else abnormal
    n0 = marker // 2
    b0 = state["blocks"][str(n0)]
    pts = _footprint_points(b0)
    out = []
    for n, why in abnormal.items():
        b = state["blocks"][str(n)]
        if n == n0 or (abs(b["layer"] - b0["layer"]) == 1 and _inside(pts, b).any()):
            out.append(why)
    return out
