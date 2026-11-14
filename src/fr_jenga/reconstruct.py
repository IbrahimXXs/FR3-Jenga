"""Tower reconstruction from wrist-camera views of the end-face ArUco stickers.

Nothing here assumes which block stands where. A sticker ID only says which block and which end of it a marker is
(``id // 2`` and ``id % 2``, the sticker-sheet convention); the block's place in the tower is estimated from where its
markers are seen. Only physical structure is used as a constraint:

* a block is a 152 x 50 x 30 mm box with one sticker, centred, on each end face; the block frame has x from the end-A
  marker to the end-B marker, z up (gravity: blocks lie flat, roll/pitch get a tight prior around 0);
* the tower has layers of 3 blocks, alternating in direction by 90 degrees, every layer one block-height up.

Pipeline (all positions in the robot base frame, z up, z = 0 at the table):

1. ``fit_marker``: each marker's 6D pose from the image corners of every view that saw it (robust nonlinear least
   squares; the IPPE two-fold pose ambiguity is resolved by the other views).
2. ``block_from_marker``: block pose from a marker pose (centre = marker centre - half a block along the face normal).
3. ``fit_block``: joint reprojection fit of a block's pose over both of its markers (roll/pitch prior).
4. ``infer_structure``: tower yaw (mod 90 deg), height lattice -> layers, layer parity -> which layers run along x,
   transverse order -> slots.
5. ``fit_block`` again with structure priors (height on the lattice, yaw of its layer, flat).
6. Quality metrics that need no ground truth (marker-pair distance, reprojection error, lattice residuals, overlaps).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares

BLOCK = (0.152, 0.050, 0.030)  # length, width, height [m]


# -------------------------------------------------------------------------------------------------- geometry
def rot_x(a): c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def rot_y(a): c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rot_z(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def inv_T(T):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = T[:3, :3].T, -T[:3, :3].T @ T[:3, 3]
    return out


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def marker_corners_local(size: float) -> np.ndarray:
    """Marker corners in the marker frame: TL, TR, BR, BL (x right, y up, z out of the face)."""
    h = size / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])


def end_of(marker_id: int) -> str:
    return "A" if marker_id % 2 == 0 else "B"


def block_of(marker_id: int) -> int:
    """0-based block number of a sticker (the sheet numbers a block's two stickers 2n and 2n+1)."""
    return marker_id // 2


def R_K_M(end: str, phi: float = 0.0) -> np.ndarray:
    """Marker frame in the block frame for an upright sticker, turned ``phi`` about its normal.

    End A sits on the block's -x face (outward normal -x), end B on +x; the sticker's up is the block's up (z).
    """
    if end == "A":
        base = np.column_stack([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])  # x_M = -y_K, y_M = z_K, z_M = -x_K
    else:
        base = np.column_stack([[0, 1, 0], [0, 0, 1], [1, 0, 0]])  # x_M = y_K, y_M = z_K, z_M = x_K
    return base @ rot_z(phi)


def project(points_base, T_CB, K, dist):
    Xc = points_base @ T_CB[:3, :3].T + T_CB[:3, 3]
    return cv2.projectPoints(Xc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)[0].reshape(-1, 2)


# -------------------------------------------------------------------------------------------------- data
@dataclass
class Calibration:
    K: np.ndarray
    dist: np.ndarray
    T_flange_cam: np.ndarray
    marker_size: float = 0.020
    block: tuple[float, float, float] = BLOCK
    table_z: float = 0.0  # table height in the base frame


@dataclass
class View:
    index: int
    T_base_cam: np.ndarray
    corners: dict[int, np.ndarray]  # marker id -> (4, 2) image corners (median over the frames of the view)


@dataclass
class MarkerEstimate:
    id: int
    T_base_marker: np.ndarray
    views: list[int]
    rms_px: float
    sigma_pos_mm: float
    ambiguous: bool


@dataclass
class BlockEstimate:
    number: int  # 0-based block number from the sticker IDs
    markers: dict[int, float]  # marker id -> sticker in-plane turn (rad, multiples of 90 deg)
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    layer: int = -1
    slot: int = -1
    rms_px: float = 0.0
    n_obs: int = 0
    sigma_xy_mm: float = 0.0
    sigma_yaw_deg: float = 0.0

    @property
    def confidence(self) -> str:
        """high: both stickers and >= 4 observations; low: a single observation (pose ambiguity possible)."""
        if len(self.markers) >= 2 and self.n_obs >= 4:
            return "high"
        return "low" if self.n_obs <= 1 else "medium"

    def R(self):
        return rot_z(self.yaw) @ rot_y(self.pitch) @ rot_x(self.roll)

    def T(self):
        return make_T(self.R(), [self.x, self.y, self.z])


@dataclass
class Reconstruction:
    blocks: dict[int, BlockEstimate]
    markers: dict[int, MarkerEstimate]
    tower_yaw: float
    tower_center: tuple[float, float]
    z0: float
    layer_height: float
    z0_table: float = 0.0
    metrics: dict[str, Any] = field(default_factory=dict)
    missing: list[int] = field(default_factory=list)
    moved: dict[int, dict] = field(default_factory=dict)  # blocks that changed place during the scan
    cal: Any = None  # the calibration finally used (sticker size and block length after the global fit)


# -------------------------------------------------------------------------------------------------- stage 1
def _pose_residual(x, observations, obj, K, dist, sigma):
    T = make_T(cv2.Rodrigues(x[:3])[0], x[3:])
    X = obj @ T[:3, :3].T + T[:3, 3]
    res = []
    for T_CB, corners in observations:
        res.append((project(X, T_CB, K, dist) - corners).ravel() / sigma)
    return np.concatenate(res)


def fit_marker(observations, K, dist, size, sigma=0.5) -> MarkerEstimate | None:
    """Marker pose (base frame) from [(T_cam_base, corners 4x2)]. Tries every IPPE solution of the best views."""
    obj = marker_corners_local(size)
    inits = []
    for T_CB, corners in observations:
        n, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj.astype(np.float32), corners.astype(np.float32), K, dist,
                                                 flags=cv2.SOLVEPNP_IPPE_SQUARE)
        for rvec, tvec in zip(rvecs, tvecs):
            T_CM = make_T(cv2.Rodrigues(rvec)[0], tvec.ravel())
            if T_CM[2, 3] > 0:
                T_BM = inv_T(T_CB) @ T_CM
                inits.append(np.concatenate([cv2.Rodrigues(T_BM[:3, :3])[0].ravel(), T_BM[:3, 3]]))
    if not inits:
        return None
    best, costs = None, []
    for x0 in inits[:8]:
        try:
            sol = least_squares(_pose_residual, x0, args=(observations, obj, K, dist, sigma), loss="soft_l1", f_scale=2.0)
        except ValueError:
            continue
        costs.append(sol.cost)
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        return None
    res = _pose_residual(best.x, observations, obj, K, dist, sigma) * sigma
    rms = float(np.sqrt(np.mean(res ** 2)))
    J = best.jac
    try:
        cov = np.linalg.inv(J.T @ J)
        sigma_pos = 1000 * float(np.sqrt(np.trace(cov[3:, 3:]) / 3))
    except np.linalg.LinAlgError:
        sigma_pos = float("inf")
    costs = sorted(costs)
    ambiguous = len(costs) > 1 and costs[1] < 1.3 * costs[0] + 1e-9 and len(observations) < 2
    T = make_T(cv2.Rodrigues(best.x[:3])[0], best.x[3:])
    return MarkerEstimate(-1, T, [], rms, sigma_pos, ambiguous)


# -------------------------------------------------------------------------------------------------- stage 2/3
def block_from_marker(T_BM: np.ndarray, end: str, length: float) -> tuple[BlockEstimate | None, float]:
    """Block pose from one marker pose; also returns the sticker in-plane turn phi (multiple of 90 deg).

    The turn is the one that makes the block's z axis (the sticker's up) closest to world up.
    """
    best = None
    for k in range(4):
        phi = k * math.pi / 2
        R_BK = T_BM[:3, :3] @ R_K_M(end, phi).T
        tilt = R_BK[2, 2]
        if best is None or tilt > best[0]:
            best = (tilt, phi, R_BK)
    _, phi, R_BK = best
    s = -1.0 if end == "A" else 1.0
    center = T_BM[:3, 3] - R_BK @ np.array([s * length / 2, 0, 0])
    yaw = math.atan2(R_BK[1, 0], R_BK[0, 0])
    pitch = -math.asin(np.clip(R_BK[2, 0], -1, 1))
    roll = math.atan2(R_BK[2, 1], R_BK[2, 2])
    est = BlockEstimate(0, {}, center[0], center[1], center[2], yaw, roll, pitch)
    return est, phi


def _block_residual(p, obs_by_marker, obj, K, dist, length, sigma, priors):
    x, y, z, yaw, roll, pitch = p
    R = rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)
    c = np.array([x, y, z])
    res = []
    for (end, phi), observations in obs_by_marker:
        s = -1.0 if end == "A" else 1.0
        R_BM = R @ R_K_M(end, phi)
        X = (obj @ R_BM.T) + R @ np.array([s * length / 2, 0, 0]) + c
        for T_CB, corners in observations:
            res.append((project(X, T_CB, K, dist) - corners).ravel() / sigma)
    res = [np.concatenate(res)]
    if priors:
        if "tilt" in priors:
            res.append(np.array([roll, pitch]) / priors["tilt"])
        if "z" in priors:
            res.append(np.array([(z - priors["z"][0]) / priors["z"][1]]))
        if "yaw" in priors:  # axis direction only: the block's x may point either way along its layer
            res.append(np.array([math.sin(2 * (yaw - priors["yaw"][0])) / 2 / priors["yaw"][1]]))
    return np.concatenate(res)


def fit_block(block: BlockEstimate, markers_obs, cal: Calibration, sigma=0.5, priors=None) -> BlockEstimate:
    """Refine a block pose by corner reprojection over all its markers; fills rms_px, n_obs and sigmas."""
    obj = marker_corners_local(cal.marker_size)
    obs_by_marker = [((end_of(mid), phi), obs) for mid, (phi, obs) in markers_obs.items()]
    p0 = np.array([block.x, block.y, block.z, block.yaw, block.roll, block.pitch])
    sol = least_squares(_block_residual, p0, args=(obs_by_marker, obj, cal.K, cal.dist, cal.block[0], sigma, priors),
                        loss="soft_l1", f_scale=2.0)
    n_res = sum(len(o) * 8 for _, o in obs_by_marker)
    data_res = sol.fun[:n_res] * sigma
    out = BlockEstimate(block.number, {mid: phi for mid, (phi, _) in markers_obs.items()}, *sol.x, layer=block.layer, slot=block.slot)
    out.rms_px = float(np.sqrt(np.mean(data_res ** 2)))
    out.n_obs = sum(len(o) for _, o in obs_by_marker)
    try:
        cov = np.linalg.inv(sol.jac.T @ sol.jac)
        out.sigma_xy_mm = 1000 * float(np.sqrt((cov[0, 0] + cov[1, 1]) / 2))
        out.sigma_yaw_deg = math.degrees(float(np.sqrt(cov[3, 3])))
    except np.linalg.LinAlgError:
        out.sigma_xy_mm = out.sigma_yaw_deg = float("inf")
    return out


# -------------------------------------------------------------------------------------------------- stage 4
def infer_structure(blocks: dict[int, BlockEstimate], cal: Calibration, fixed_h: float | None = None) -> dict[str, Any]:
    """Tower yaw (mod 90), layer lattice, layer parity and slots from rough block poses. Mutates layer/slot.

    The bottom layer stands on the table (z0 = table height, known), so layer l has its centre at
    z0 + (l + 1/2) h; the layer height h is estimated (real blocks are a few tenths of a mm thicker than nominal).
    """
    H0 = cal.block[2]
    yaws = np.array([b.yaw for b in blocks.values()])
    # axis angles repeat every 90 degrees across layers: circular mean of 4*yaw
    tower_yaw = 0.25 * math.atan2(np.mean(np.sin(4 * yaws)), np.mean(np.cos(4 * yaws)))
    z = np.array([b.z for b in blocks.values()])
    # layer offset a and height h by regression z = a + (layer + 1/2) h; start from the circular mean of the phase
    phase = (z - cal.table_z) / H0 - 0.5
    a = cal.table_z + 0.5 / math.pi * math.atan2(np.mean(np.sin(2 * math.pi * phase)), np.mean(np.cos(2 * math.pi * phase))) * H0
    h = H0 if fixed_h is None else fixed_h
    for _ in range(8):
        layers = np.round((z - a) / h - 0.5).astype(int)
        if fixed_h is None:
            design = np.column_stack([np.ones(len(z)), layers + 0.5])
            a_new, h_new = np.linalg.lstsq(design, z, rcond=None)[0]
            h_new = float(np.clip(h_new, 0.97 * H0, 1.05 * H0))
        else:  # measured layer height: only the offset is estimated
            a_new, h_new = float(np.mean(z - (layers + 0.5) * fixed_h)), fixed_h
        if abs(h_new - h) < 1e-8 and abs(a_new - a) < 1e-8:
            break
        a, h = float(a_new), h_new
    shift = int(round((a - cal.table_z) / h))  # the lowest layer stands on the table: bring the offset to table height
    a -= shift * h
    layers = layers + shift
    z0 = a
    for b, layer in zip(blocks.values(), layers):
        b.layer = int(layer)
    # parity: layers along the tower x have axis angle ~ tower_yaw (mod 180); decide which parity that is
    along_x = np.array([abs(wrap_pi(2 * (b.yaw - tower_yaw))) < math.pi / 2 for b in blocks.values()])
    even = layers % 2 == 0
    agree = float(np.mean(along_x == even))
    if agree < 0.5:  # layer 0 runs along the tower y: turn the tower frame by 90 degrees
        tower_yaw += math.pi / 2
        along_x = ~along_x
        agree = 1 - agree
    tower_yaw = wrap_pi(tower_yaw)
    # tower centre: mean of block centres (a tower is symmetric; refined by the caller if blocks are missing)
    cx = float(np.mean([b.x for b in blocks.values()]))
    cy = float(np.mean([b.y for b in blocks.values()]))
    R = rot_z(tower_yaw)
    for layer in sorted(set(layers.tolist())):
        members = [b for b in blocks.values() if b.layer == layer]
        local = [R.T @ np.array([b.x - cx, b.y - cy, 0]) for b in members]
        transverse = [p[1] if layer % 2 == 0 else p[0] for p in local]
        if len(members) == 3:
            for slot, k in enumerate(np.argsort(transverse)):
                members[k].slot = slot
        else:  # a layer with blocks missing (one pulled out, or a stacked layer filling up): the nearest slot, not the sort order
            W = (cal.block[1] if getattr(cal, "block", None) is not None else 0.050) + 0.001
            free = [0, 1, 2]
            for k in np.argsort([min(abs(t - (s - 1) * W) for s in free) for t in transverse]):
                # more than 3 blocks in a layer (a thin reconstruction, e.g. one half of a short scan, 2026-11-13): the nearest slot, shared
                slot = min(free or [0, 1, 2], key=lambda s_: abs(transverse[k] - (s_ - 1) * W))
                members[k].slot = slot
                if slot in free:
                    free.remove(slot)
    return dict(tower_yaw=tower_yaw, center=(cx, cy), z0=z0, z0_table=cal.table_z, h=h, parity_agreement=agree, layers=sorted(set(layers.tolist())))


def _build_block(number: int, mids: list[int], obs: dict[int, list], cal: Calibration, sigma: float):
    """Markers -> rough block pose -> joint fit. ``obs[mid]`` = [(view index, T_cam_base, corners)].

    Returns (block, bundle, marker estimates) or None when no marker pose could be fitted.
    """
    fits = {}
    for m in mids:
        est = fit_marker([(T, c) for _, T, c in obs[m]], cal.K, cal.dist, cal.marker_size, sigma)
        if est is not None:
            est.id, est.views = m, [i for i, _, _ in obs[m]]
            fits[m] = est
    if not fits:
        return None
    best = min(fits, key=lambda m: fits[m].sigma_pos_mm)
    rough, _ = block_from_marker(fits[best].T_base_marker, end_of(best), cal.block[0])
    rough.number = number
    bundle = {}
    for m in fits:
        _, phi = block_from_marker(fits[m].T_base_marker, end_of(m), cal.block[0])
        bundle[m] = (phi, [(T, c) for _, T, c in obs[m]])
    return fit_block(rough, bundle, cal, sigma, priors=dict(tilt=math.radians(2.0))), bundle, fits


def _latest_consistent(number: int, mids: list[int], obs: dict[int, list], cal: Calibration, sigma: float, limit: float):
    """A block whose observations disagree has moved during the scan (or has false detections). Keep the latest
    time-consistent set of views: the earliest cut such that the views from it on fit one rigid block (>= 2 views),
    falling back to the single latest view. Returns (block, bundle, markers, first kept view)."""
    views = sorted({i for m in mids for i, _, _ in obs[m]})
    last = None
    for cut in views:
        kept = {m: [o for o in obs[m] if o[0] >= cut] for m in mids}
        kept = {m: o for m, o in kept.items() if o}
        if not kept or len({i for o in kept.values() for i, _, _ in o}) < (2 if cut != views[-1] else 1):
            continue
        built = _build_block(number, list(kept), kept, cal, sigma)
        if built is None:
            continue
        last = (*built, cut)
        if built[0].rms_px <= limit:
            return last
    return last


def _estimate(views: list[View], cal: Calibration, sigma: float, min_views: int = 1, log=lambda *_: None, fixed_h: float | None = None):
    """Stages 1-4 for given camera poses. Returns the reconstruction, the per-block observation bundles and the
    structure info. Blocks whose views disagree are re-fitted on their latest consistent views (``rec.moved``)."""
    per_marker_obs: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {}
    for v in views:
        T_CB = inv_T(v.T_base_cam)
        for mid, corners in v.corners.items():
            per_marker_obs.setdefault(mid, []).append((v.index, T_CB, corners))
    by_block: dict[int, list[int]] = {}
    for mid, o in per_marker_obs.items():
        if len(o) >= min_views:
            by_block.setdefault(block_of(mid), []).append(mid)
    built = {n: _build_block(n, mids, per_marker_obs, cal, sigma) for n, mids in by_block.items()}
    built = {n: b for n, b in built.items() if b is not None}
    limit = max(4.0, 2.5 * float(np.median([b[0].rms_px for b in built.values()])))
    moved = {}
    for n, (blk, bundle, fits) in list(built.items()):
        if blk.rms_px > limit:
            again = _latest_consistent(n, by_block[n], per_marker_obs, cal, sigma, limit)
            if again is not None:
                first = again[3]
                moved[n] = dict(first_consistent_view=first, rms_before_px=blk.rms_px, rms_after_px=again[0].rms_px,
                                dropped_views=sorted({i for m in by_block[n] for i, _, _ in per_marker_obs[m] if i < first}))
                built[n] = again[:3]
    markers = {m: est for _, _, fits in built.values() for m, est in fits.items()}
    blocks = {n: b[0] for n, b in built.items()}
    bundles = {n: b[1] for n, b in built.items()}
    log(f"{len(markers)} markers fitted, {len(blocks)} blocks, {len(moved)} moved during the scan")
    info = infer_structure(blocks, cal, fixed_h)
    for n, b in blocks.items():
        refined = fit_block(b, bundles[n], cal, sigma, priors=_structure_priors(b, info, cal))
        refined.layer, refined.slot = b.layer, b.slot
        blocks[n] = refined
    info = infer_structure(blocks, cal, fixed_h)
    rec = Reconstruction(blocks, markers, info["tower_yaw"], info["center"], info["z0"], info["h"], info["z0_table"])
    rec.missing = sorted(set(range(54)) - set(blocks))
    rec.moved = moved
    rec.metrics = quality_metrics(rec, cal)
    rec.metrics["parity_agreement"] = info["parity_agreement"]
    rec.metrics["lattice_offset_from_table_mm"] = 1000 * (info["z0"] - info["z0_table"])
    rec.metrics["moved_during_scan"] = {str(n): m for n, m in sorted(moved.items())}
    return rec, bundles, info


def _structure_priors(b: BlockEstimate, info: dict, cal: Calibration, anchored: bool = False) -> dict:
    """Priors of a block from the tower structure; ``anchored`` puts the lattice on the table (bottom layer stands on it)."""
    layer_yaw = info["tower_yaw"] + (0.0 if b.layer % 2 == 0 else math.pi / 2)
    z_lattice = (info["z0_table"] if anchored else info["z0"]) + (b.layer + 0.5) * info["h"]
    return dict(tilt=math.radians(1.0), z=(z_lattice, 0.0015), yaw=(layer_yaw, math.radians(2.0)))


def refine_global(rec: Reconstruction, bundles: dict, info: dict, cal: Calibration, sigma: float = 0.5,
                  prior_mm: float = 5.0, prior_deg: float = 1.0, fit_scale: bool = True):
    """Joint bundle adjustment of every block pose and four global nuisance parameters.

    * a camera-frame correction (hand-eye error): the tower is rigid and seen from many directions, so such an error
      shows up as reprojection residuals that no single block pose can absorb;
    * the printed sticker size (kappa, relative) and the block length: camera positions come from the robot's
      kinematics, so the baseline between views fixes metric scale independently of the assumed sticker size. (The
      printed stickers are easily a percent or two off, which would stretch the whole reconstruction.)

    Returns ``(D, kappa, length, blocks)`` with T_base_cam_corrected = T_base_cam @ D.
    """
    from scipy.sparse import lil_matrix

    base_obj = marker_corners_local(cal.marker_size)
    order = sorted(rec.blocks)
    items = []  # (block position in `order`, end, phi, T_CB, corners)
    for i, n in enumerate(order):
        for mid, (phi, obs) in bundles[n].items():
            for T_CB, corners in obs:
                items.append((i, end_of(mid), phi, T_CB, corners))
    pri = [_structure_priors(rec.blocks[n], info, cal, anchored=True) for n in order]
    L0 = cal.block[0]
    n_blocks = len(order)
    G = 8  # global parameters: 6 correction, kappa, length
    n_par = G + 6 * n_blocks
    n_data = 8 * len(items)
    n_prior = 6 + 2 + 4 * n_blocks

    def fun(x):
        D = make_T(cv2.Rodrigues(x[:3])[0], x[3:6])
        Dinv = inv_T(D)
        kappa, L = (x[6], x[7]) if fit_scale else (1.0, L0)
        obj = base_obj * kappa
        res = np.empty(n_data + n_prior)
        P = x[G:].reshape(n_blocks, 6)
        k = 0
        for i, end, phi, T_CB, corners in items:
            px, py, pz, yaw, roll, pitch = P[i]
            R = rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)
            s = -1.0 if end == "A" else 1.0
            X = obj @ (R @ R_K_M(end, phi)).T + R @ np.array([s * L / 2, 0, 0]) + np.array([px, py, pz])
            Xc = X @ T_CB[:3, :3].T + T_CB[:3, 3]
            Xc = Xc @ Dinv[:3, :3].T + Dinv[:3, 3]
            uv = cv2.projectPoints(Xc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cal.K, cal.dist)[0].reshape(-1, 2)
            res[k:k + 8] = ((uv - corners).ravel()) / sigma
            k += 8
        res[k:k + 3] = x[3:6] / (prior_mm / 1000)
        res[k + 3:k + 6] = x[:3] / math.radians(prior_deg)
        res[k + 6] = (x[6] - 1.0) / 0.05
        res[k + 7] = (x[7] - L0) / 0.008
        k += 8
        for i in range(n_blocks):
            px, py, pz, yaw, roll, pitch = P[i]
            pr = pri[i]
            res[k] = roll / pr["tilt"]
            res[k + 1] = pitch / pr["tilt"]
            res[k + 2] = (pz - pr["z"][0]) / pr["z"][1]
            res[k + 3] = math.sin(2 * (yaw - pr["yaw"][0])) / 2 / pr["yaw"][1]
            k += 4
        return res

    S = lil_matrix((n_data + n_prior, n_par), dtype=int)
    for r, (i, *_) in enumerate(items):
        S[8 * r:8 * r + 8, 0:G] = 1
        S[8 * r:8 * r + 8, G + 6 * i:G + 6 + 6 * i] = 1
    S[n_data:n_data + 8, 0:G] = 1
    for i in range(n_blocks):
        S[n_data + 8 + 4 * i:n_data + 12 + 4 * i, G + 6 * i:G + 6 + 6 * i] = 1
    x0 = np.zeros(n_par)
    x0[6], x0[7] = 1.0, L0
    for i, n in enumerate(order):
        b = rec.blocks[n]
        x0[G + 6 * i:G + 6 + 6 * i] = [b.x, b.y, b.z, b.yaw, b.roll, b.pitch]
    x_scale = np.concatenate([[0.005] * 3, [0.02] * 3, [0.02, 0.005], np.tile([0.005, 0.005, 0.005, 0.02, 0.02, 0.02], n_blocks)])
    lo, hi = np.full(n_par, -np.inf), np.full(n_par, np.inf)
    if not fit_scale:
        lo[6], hi[6], lo[7], hi[7] = 1.0 - 1e-9, 1.0 + 1e-9, L0 - 1e-9, L0 + 1e-9
    sol = least_squares(fun, x0, jac_sparsity=S, loss="soft_l1", f_scale=2.0, x_scale=x_scale, max_nfev=80, bounds=(lo, hi))
    D = make_T(cv2.Rodrigues(sol.x[:3])[0], sol.x[3:6])
    kappa, length = float(sol.x[6]), float(sol.x[7])
    out = {}
    P = sol.x[G:].reshape(n_blocks, 6)
    data = sol.fun[:n_data] * sigma
    per_block = {n: [] for n in order}
    for i, (bi, *_rest) in enumerate(items):
        per_block[order[bi]].append(data[8 * i:8 * i + 8])
    for i, n in enumerate(order):
        b = rec.blocks[n]
        nb = BlockEstimate(n, b.markers, *P[i], layer=b.layer, slot=b.slot)
        r = np.concatenate(per_block[n])
        nb.rms_px, nb.n_obs, nb.sigma_xy_mm, nb.sigma_yaw_deg = float(np.sqrt(np.mean(r ** 2))), len(per_block[n]), b.sigma_xy_mm, b.sigma_yaw_deg
        out[n] = nb
    return D, kappa, length, out


def reconstruct(views: list[View], cal: Calibration, sigma: float = 0.5, min_views: int = 1, self_calibrate: bool = True,
                progress=None, layer_height: float | None = None, fit_scale: bool = True,
                fixed_globals: dict | None = None) -> Reconstruction:
    """Blocks, tower structure and (optionally) the global corrections from the marker corners of all views.

    ``layer_height``: the measured block thickness (m). With it the table-anchored height lattice is metric, which
    also fixes the sticker-size scale; without it the layer height is estimated from the data.
    """
    log = progress or (lambda *_: None)
    if fixed_globals is not None:
        # global constants (hand-eye correction, sticker size, block length, layer pitch) from an earlier, longer fit:
        # apply them and estimate only the blocks, so scans of the same setup are mutually consistent
        D = np.array(fixed_globals["hand_eye_matrix"])
        cal = replace(cal, marker_size=fixed_globals["sticker_size_m"], block=(fixed_globals["block_length_m"], cal.block[1], cal.block[2]))
        corrected = [View(v.index, v.T_base_cam @ D, v.corners) for v in views]
        rec, bundles, info = _estimate(corrected, cal, sigma, min_views, log, fixed_globals.get("layer_height_m", layer_height))
        rec.metrics.update(hand_eye_correction=dict(translation_mm=(1000 * D[:3, 3]).tolist(),
                                                    rotation_deg=math.degrees(np.linalg.norm(cv2.Rodrigues(D[:3, :3])[0])), matrix=D.tolist()),
                           sticker_size_mm=1000 * cal.marker_size, sticker_size_scale=cal.marker_size / 0.020,
                           block_length_mm=1000 * cal.block[0], globals_fixed=True)
        rec.views_corrected, rec.cal = corrected, cal
        return rec
    rec, bundles, info = _estimate(views, cal, sigma, min_views, log, layer_height)
    rec.metrics["hand_eye_correction"] = None
    rec.cal = cal
    if self_calibrate:
        total, kappa_total, cur_views, cur_cal = np.eye(4), 1.0, views, cal
        for _ in range(2):  # a second pass picks up what the first one left
            D, kappa, length, _ = refine_global(rec, bundles, info, cur_cal, sigma, fit_scale=fit_scale)
            total = total @ D
            kappa_total *= kappa
            cur_cal = replace(cur_cal, marker_size=cur_cal.marker_size * kappa, block=(length, cur_cal.block[1], cur_cal.block[2]))
            cur_views = [View(v.index, v.T_base_cam @ total, v.corners) for v in views]
            rec, bundles, info = _estimate(cur_views, cur_cal, sigma, min_views, log, layer_height)
        rec.metrics["hand_eye_correction"] = dict(
            translation_mm=(1000 * total[:3, 3]).tolist(), rotation_deg=math.degrees(np.linalg.norm(cv2.Rodrigues(total[:3, :3])[0])),
            matrix=total.tolist())
        rec.metrics["sticker_size_mm"] = 1000 * cur_cal.marker_size
        rec.metrics["sticker_size_scale"] = kappa_total
        rec.metrics["block_length_mm"] = 1000 * cur_cal.block[0]
        rec.views_corrected = cur_views  # type: ignore[attr-defined]
        rec.cal = cur_cal
    return rec


# -------------------------------------------------------------------------------------------------- metrics
def quality_metrics(rec: Reconstruction, cal: Calibration) -> dict[str, Any]:
    """Self-consistency checks that need no ground truth."""
    L, W, H = cal.block
    out: dict[str, Any] = {}
    pair = []
    for n in rec.blocks:
        a, b = 2 * n, 2 * n + 1
        if a in rec.markers and b in rec.markers:
            pair.append(1000 * (np.linalg.norm(rec.markers[a].T_base_marker[:3, 3] - rec.markers[b].T_base_marker[:3, 3]) - L))
    if pair:
        out["marker_pair_distance_error_mm"] = dict(n=len(pair), mean=float(np.mean(pair)), std=float(np.std(pair)),
                                                      max_abs=float(np.max(np.abs(pair))))
    rms = [b.rms_px for b in rec.blocks.values()]
    out["reprojection_rms_px"] = dict(median=float(np.median(rms)), max=float(np.max(rms)))
    out["height_residual_mm"] = float(1000 * np.sqrt(np.mean([(b.z - (rec.z0 + (b.layer + 0.5) * rec.layer_height)) ** 2 for b in rec.blocks.values()])))
    out["tilt_deg"] = dict(max=float(np.degrees(max(max(abs(b.roll), abs(b.pitch)) for b in rec.blocks.values()))))
    out["block_confidence"] = {k: sum(1 for b in rec.blocks.values() if b.confidence == k) for k in ("high", "medium", "low")}
    out["layer_height_mm"] = 1000 * rec.layer_height
    out["markers_per_block"] = {k: sum(1 for b in rec.blocks.values() if len(b.markers) == k) for k in (1, 2)}
    out["views_per_marker_median"] = float(np.median([len(m.views) for m in rec.markers.values()]))
    out["sigma_xy_mm_median"] = float(np.median([b.sigma_xy_mm for b in rec.blocks.values()]))
    # layer occupancy and neighbour spacing inside a layer (should be ~ W)
    gaps = []
    R = rot_z(rec.tower_yaw)
    for layer in sorted({b.layer for b in rec.blocks.values()}):
        mem = sorted((b for b in rec.blocks.values() if b.layer == layer), key=lambda b: b.slot)
        out.setdefault("layer_counts", {})[layer] = len(mem)
        for a, b in zip(mem, mem[1:]):
            d = R.T @ np.array([b.x - a.x, b.y - a.y, 0])
            gaps.append(1000 * ((d[1] if layer % 2 == 0 else d[0]) - W))
    if gaps:
        out["neighbour_gap_mm"] = dict(mean=float(np.mean(gaps)), std=float(np.std(gaps)), min=float(np.min(gaps)))
    return out
