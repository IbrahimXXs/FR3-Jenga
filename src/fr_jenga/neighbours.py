"""Dragged neighbours (operator, 2026-11-13): a push can drag a block of the layer above out with the target (marker 71's 40 % push took
block 38 = markers 76/77, layer 12 slot 2, 31 mm out over the far face and turned it 30 deg). When the target is then pulled, such a block
loses its last support and drops. After every push the robot looks at the face the target sticks out of; depth points that no scanned block
explains (and not the pushed target) mean a neighbour came out. Only then the tower is rescanned, and a neighbour that moved a lot and is
not supported without the target is taken out first (franka/23_two_step.py --drag), in whatever direction the twin finds safest.

Pure geometry (numpy, scipy, cv2): testable offline on saved depth images.
"""
from __future__ import annotations

import math

import numpy as np

BLOCK_LENGTH = 0.152  # m (fr_jenga.extraction.BLOCK_LENGTH)
BLOCK_W = 0.050
TOL = 0.012  # m: a depth point this close to a scanned block (or the pushed target) is explained by it (hand-eye, scan and depth error)
EDGE = 0.008  # m: depth range in a 5x5 window above which a pixel is a depth edge / flying pixel and is dropped
MIN_AREA = 2.0e-4  # m^2 (2 cm^2) of unexplained surface on one block's side of the face before it counts as out of place
FAR = 0.080  # m: unexplained points farther than this from every block are not counted
MIN_OUT = 0.015  # m: ... with its 90th percentile at least this far from every scanned block
MOVED_MM, MOVED_DEG = 15.0, 10.0  # a neighbour "came out a lot" in the rescan (operator: "only if it's out a lot")
SUPPORT_MARGIN = 0.010  # m: its centre must lie this far inside what supports it without the target, else it drops when the target goes


def depth_to_points(depth_m: np.ndarray, K: np.ndarray, T_bc: np.ndarray, zmin=0.1, zmax=1.0, edge=EDGE, step=2) -> np.ndarray:
    """Depth image (m, median of a few frames) -> base-frame points, depth edges and flying pixels dropped, every ``step``-th pixel."""
    import cv2

    z = np.nan_to_num(depth_m.astype(np.float32))
    valid = (z > zmin) & (z < zmax)
    k = np.ones((5, 5), np.uint8)
    hi = cv2.dilate(np.where(valid, z, 0).astype(np.float32), k)
    lo = cv2.erode(np.where(valid, z, 10.0).astype(np.float32), k)
    ok = valid & ((hi - lo) < edge)
    sub = np.zeros_like(ok)
    sub[::step, ::step] = True
    v, u = np.nonzero(ok & sub)
    zz = z[v, u]
    P = np.column_stack([(u - K[0, 2]) / K[0, 0] * zz, (v - K[1, 2]) / K[1, 1] * zz, zz])
    return P @ T_bc[:3, :3].T + T_bc[:3, 3]


def block_box(state: dict, bid: int | str, shift=None):
    """(centre, R (columns: along, across, up), half extents) of a scanned block; ``shift`` (xyz m) moves it (the pushed target)."""
    b = state["blocks"][str(bid)]
    h = state["tower"]["layer_height_m"]
    c = np.array(b["position_base_m"], float) + (np.zeros(3) if shift is None else np.asarray(shift, float))
    y = math.radians(b["yaw_deg"])
    R = np.array([[math.cos(y), -math.sin(y), 0.0], [math.sin(y), math.cos(y), 0.0], [0.0, 0.0, 1.0]])
    return c, R, np.array([BLOCK_LENGTH / 2, BLOCK_W / 2, h / 2])


def box_distance(P: np.ndarray, box) -> np.ndarray:
    c, R, half = box
    loc = np.abs((P - c) @ R)
    return np.linalg.norm(np.maximum(loc - half, 0.0), axis=1)


def check(P: np.ndarray, state: dict, target: int, n_out, out_m: float, cam=None, layers_around=(-1, 0, 1, 2), tol=TOL, out_slack=0.015,
          f_px=641.0, step=2) -> dict:
    """Depth points ``P`` (base frame) of a look at the face block ``target`` (state block number) sticks out of, along ``n_out`` (unit,
    horizontal, out of that face) by ``out_m`` beyond its scanned place. Points in the band of layers target+``layers_around`` and near the
    tower that no scanned block explains (the target counted anywhere along its push line within ``out_slack`` of ``out_m``) are given to the
    nearest neighbour; a neighbour with over MIN_AREA of them, MIN_OUT out, has come out. ``cam``: camera position (base frame) for the
    surface each point stands for; ``step``: the pixel step of depth_to_points. Returns dict(flagged=[{block, markers, layer,
    area_cm2, out_mm}], points=used, unexplained=count)."""
    t = state["tower"]
    h, z0 = t["layer_height_m"], t["table_z_m"]
    L = state["blocks"][str(target)]["layer"]
    n = np.array([n_out[0], n_out[1], 0.0], float)
    n /= np.linalg.norm(n)
    lo_l, hi_l = L + min(layers_around), L + max(layers_around)
    zlo, zhi = z0 + lo_l * h - 0.004, z0 + (hi_l + 1) * h + 0.004
    c = np.array([*t["center_base_xy_m"], 0.0])
    rel = P - c
    # the tower's own square (its yaw) grown by 12 cm: blocks dragged further out would still show their inner part
    yaw = math.radians(t["yaw_deg"])
    ax = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    ay = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    half = BLOCK_LENGTH / 2 + 0.12
    roi = (P[:, 2] > zlo) & (P[:, 2] < zhi) & (np.abs(rel @ ax) < half) & (np.abs(rel @ ay) < half)
    Q = P[roi]
    near = [k for k, b in state["blocks"].items() if lo_l - 1 <= b["layer"] <= hi_l + 1]
    d_min = np.full(len(Q), np.inf)
    for k in near:
        if int(k) == int(target):
            continue
        d_min = np.minimum(d_min, box_distance(Q, block_box(state, k)))
    # the pushed target: explained anywhere from (out - slack) to (out + slack) along its push line
    for s in np.arange(max(0.0, out_m - out_slack), out_m + out_slack + 1e-9, 0.005):
        d_min = np.minimum(d_min, box_distance(Q, block_box(state, target, shift=n * s)))
    # (2026-11-14) points over FAR from every block are background, cable or robot, not a dragged block (a block that far off the tower
    # would have fallen): both false alarms of the day were such points (marker 51: 70-114 mm, marker 33: 128 mm)
    bad = (d_min > tol) & (d_min < FAR)
    U, du = Q[bad], d_min[bad]
    flagged = []
    if len(U):
        cand = [k for k in near if int(k) != int(target) and lo_l <= state["blocks"][k]["layer"] <= hi_l]
        if cand:
            D = np.column_stack([box_distance(U, block_box(state, k)) for k in cand])
            own = np.argmin(D, axis=1)
            # surface each point stands for: step^2 pixels of (distance / f)^2 each (0.3 m when the camera position is not given)
            dist = np.linalg.norm(U - np.asarray(cam, float), axis=1) if cam is not None else np.full(len(U), 0.30)
            px_area = step ** 2 * (dist / f_px) ** 2
            for j, k in enumerate(cand):
                m = own == j
                if not m.any():
                    continue
                area = float(px_area[m].sum())
                out = float(np.percentile(du[m], 90))
                if area >= MIN_AREA and out >= MIN_OUT:
                    b = state["blocks"][k]
                    flagged.append(dict(block=int(k), markers=[int(x) for x in b.get("sticker_ids", [])], layer=int(b["layer"]), slot=int(b["slot"]),
                                        area_cm2=round(1e4 * area, 1), out_mm=round(1000 * out, 1)))
    return dict(flagged=flagged, points=int(len(Q)), unexplained=int(bad.sum()))


CLOSER = 0.015  # m: between the two looks a pixel's surface must come this much nearer the camera to count


def check_diff(dep_before: np.ndarray, dep_after: np.ndarray, K: np.ndarray, T_bc: np.ndarray, state: dict, target: int, n_out, out_m: float,
               cam=None, layers_around=(-1, 0, 1, 2), step=2) -> dict:
    """(2026-11-16: 3 of 4 state-based checks were false alarms, each a 5-minute rescan) Two looks from the SAME joints, before the probe and
    after the push: only surface that newly came at least CLOSER nearer the camera counts (the tower's own unevenness, the model error and
    the background cancel); those points then go through check(), so the pushed target explains its own part. Same result format."""
    import cv2

    zb = np.nan_to_num(dep_before.astype(np.float32))
    za = np.nan_to_num(dep_after.astype(np.float32))
    valid = (za > 0.1) & (za < 1.0) & (zb > 0.1) & (zb < 1.0)
    k = np.ones((5, 5), np.uint8)
    for z in (za, zb):  # depth edges and flying pixels of either look out
        hi = cv2.dilate(np.where(valid, z, 0).astype(np.float32), k)
        lo = cv2.erode(np.where(valid, z, 10.0).astype(np.float32), k)
        valid &= (hi - lo) < EDGE
    closer = valid & ((zb - za) > CLOSER)
    sub = np.zeros_like(closer)
    sub[::step, ::step] = True
    v, u = np.nonzero(closer & sub)
    zz = za[v, u]
    P = np.column_stack([(u - K[0, 2]) / K[0, 0] * zz, (v - K[1, 2]) / K[1, 1] * zz, zz]) @ T_bc[:3, :3].T + T_bc[:3, 3]
    r = check(P, state, target, n_out, out_m, cam=cam, layers_around=layers_around, step=step)
    r["closer_px"] = int(closer.sum())
    return r


def moved(before: dict, after: dict, layers, mm=MOVED_MM, deg=MOVED_DEG) -> list[dict]:
    """Blocks in ``layers`` that moved more than ``mm`` (xy) or turned more than ``deg`` between two scans."""
    out = []
    for k, a in before["blocks"].items():
        if a["layer"] not in layers or k not in after["blocks"]:
            continue
        b = after["blocks"][k]
        d = 1000 * float(np.linalg.norm(np.array(b["position_base_m"][:2]) - np.array(a["position_base_m"][:2])))
        y = abs((b["yaw_deg"] - a["yaw_deg"] + 90.0) % 180.0 - 90.0)  # a block is symmetric under 180 deg
        if d > mm or y > deg:
            out.append(dict(block=int(k), layer=int(a["layer"]), moved_mm=round(d, 1), turned_deg=round(y, 1)))
    return out


def support_margin(state: dict, bid: int | str, without=()) -> float:
    """How far (m) block ``bid``'s centre lies inside the region the layer below supports it on, ``without`` those blocks (the target that is
    about to be pulled). Negative: its centre is outside, it tips off once they are gone. Footprints are sampled on a 5 mm grid."""
    from scipy.spatial import ConvexHull, QhullError

    b = state["blocks"][str(bid)]
    c, R, half = block_box(state, bid)
    below = [k for k, x in state["blocks"].items() if x["layer"] == b["layer"] - 1 and int(k) not in {int(w) for w in without}]
    if not below:
        return -1.0
    gx, gy = np.meshgrid(np.arange(-half[0], half[0] + 1e-9, 0.005), np.arange(-half[1], half[1] + 1e-9, 0.005))
    pts = c + np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)]) @ R.T
    pts[:, 2] -= half[2] + 0.5 * state["tower"]["layer_height_m"]  # down to the middle of the layer below
    on = np.zeros(len(pts), bool)
    for k in below:
        cb, Rb, hb = block_box(state, k)
        loc = np.abs((pts - cb) @ Rb)
        on |= (loc[:, 0] <= hb[0]) & (loc[:, 1] <= hb[1])
    S = pts[on, :2]
    if len(S) < 3:
        return -1.0
    try:
        hull = ConvexHull(S)
    except QhullError:
        return -1.0
    A, off = hull.equations[:, :2], hull.equations[:, 2]
    return float(np.min(-(A @ c[:2] + off)))
