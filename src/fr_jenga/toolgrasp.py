"""Scene understanding and grasp geometry for picking up the upright pushing tool with the Franka Hand.

The tool: a 40 mm cube handle with the ArUco marker on its top face (marker normal up) and a cylindrical rod below it.
A top-down depth view gives the marker plane (cube top), the table height and the obstacles around the cube. The grasp
is a vertical hand (fingers down), TCP at the cube centre (20 mm below the marker plane), fingers closing across two
opposite side faces of the cube.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

CUBE = 0.040  # m, handle cube edge
CUBE_HALF = CUBE / 2
TOOL_LENGTH = 0.240  # m, cube + rod
HAND_TCP = 0.1034  # m, flange to fingertip centre


@dataclass
class ToolScene:
    top_center: np.ndarray  # marker plane centre in the base frame (stereo plane fit), m
    axes: np.ndarray  # 2x2: marker x and y axes in the base xy plane
    table_z: float
    points: np.ndarray  # (N, 3) base-frame points, m
    marker_mm: float

    @property
    def cube_center(self) -> np.ndarray:
        return self.top_center - np.array([0.0, 0.0, CUBE_HALF])


def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def load_scene(npz_path, correction: np.ndarray, marker_mm: float, K=None) -> ToolScene:
    """Scene from a saved top-down capture. ``correction`` is the hand-eye correction D the file's points were made
    with (T_base_cam = T_base_flange @ T_flange_cam @ D); it is undone so the raw hand-eye is used."""
    z = np.load(npz_path)
    T_bc = z["T_bc"] @ np.linalg.inv(correction)
    P = (z["points"].astype(float) - z["T_bc"][:3, 3]) @ z["T_bc"][:3, :3]  # camera frame
    P = P @ T_bc[:3, :3].T + T_bc[:3, 3]
    K = z["K"] if K is None else K
    corners = z["corners"].astype(np.float32)
    h = marker_mm / 2000
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)
    n, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, corners, K, np.zeros(5), flags=cv2.SOLVEPNP_IPPE_SQUARE)
    best = None
    for r, t in zip(rvecs, tvecs):
        R_cm = cv2.Rodrigues(r)[0]
        R_bm = T_bc[:3, :3] @ R_cm
        if best is None or R_bm[2, 2] > best[0]:
            best = (R_bm[2, 2], R_bm, T_bc[:3, :3] @ t.ravel() + T_bc[:3, 3])
    _, R_bm, t_pnp = best
    axes = np.array([R_bm[:2, 0] / np.linalg.norm(R_bm[:2, 0]), R_bm[:2, 1] / np.linalg.norm(R_bm[:2, 1])])
    # marker plane centre: depth points inside the marker quad (stereo), more direct than the size-dependent PnP depth
    uv = corners
    return ToolScene(top_center=t_pnp, axes=axes, table_z=0.0, points=P, marker_mm=marker_mm)


def refine_top_center(scene: ToolScene, stereo_center: np.ndarray) -> ToolScene:
    scene.top_center = np.asarray(stereo_center, float)
    return scene


def obstacle_boxes(scene: ToolScene, half: float = 0.30, cell: float = 0.010, floor: float = 0.030,
                   min_points: int = 4, exclude_tool: float = 0.030, tower_xy=None, tower_radius: float = 0.14):
    """Axis-aligned keep-out boxes (x, y, z, hx, hy, hz; base frame, z from the table) from the top-down height map.

    Cells higher than ``floor`` become columns from the table up (conservative: the camera cannot see below an
    overhang). Cells within ``exclude_tool`` of the cube centre are the tool itself and are left out; cells near the
    tower are left to the tower model. Runs of neighbouring cells along y are merged into one box.
    """
    c = scene.cube_center
    P = scene.points
    near = (np.abs(P[:, 0] - c[0]) < half) & (np.abs(P[:, 1] - c[1]) < half)
    Q = P[near]
    nx = int(2 * half / cell)
    ix = np.floor((Q[:, 0] - (c[0] - half)) / cell).astype(int)
    iy = np.floor((Q[:, 1] - (c[1] - half)) / cell).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < nx)
    H = np.full((nx, nx), np.nan)
    flat = {}
    for a, b, z in zip(ix[ok], iy[ok], Q[ok, 2]):
        flat.setdefault((a, b), []).append(z)
    for (a, b), zs in flat.items():
        if len(zs) >= min_points:
            H[a, b] = np.percentile(zs, 85)
    boxes = []
    for a in range(nx):
        run = None
        for b in range(nx + 1):
            h = H[a, b] if b < nx else np.nan
            xc = c[0] - half + (a + 0.5) * cell
            yc = c[1] - half + (b + 0.5) * cell
            tool = abs(xc - c[0]) < exclude_tool and abs(yc - c[1]) < exclude_tool
            tower = tower_xy is not None and math.hypot(xc - tower_xy[0], yc - tower_xy[1]) < tower_radius
            solid = (not np.isnan(h)) and h > floor and not tool and not tower
            if solid:
                if run is None:
                    run = [b, b, h]
                elif abs(h - run[2]) < 0.02 and b == run[1] + 1:
                    run[1] = b
                    run[2] = max(run[2], h)
                else:
                    boxes.append(_box(c, half, cell, a, run))
                    run = [b, b, h]
            elif run is not None:
                boxes.append(_box(c, half, cell, a, run))
                run = None
    return boxes, H


def _box(c, half, cell, a, run):
    b0, b1, h = run
    return (c[0] - half + (a + 0.5) * cell, c[1] - half + ((b0 + b1 + 1) / 2) * cell, h / 2, cell / 2, (b1 - b0 + 1) * cell / 2, h / 2)


def hand_rotation(closing_axis_xy: np.ndarray, camera_side: int) -> np.ndarray:
    """Hand frame in the base frame for a vertical grasp: z_H down, y_H the closing axis, x_H = y_H x z_H.

    ``camera_side`` +1/-1 flips the closing axis, i.e. which side of the hand the camera is on.
    """
    a = camera_side * np.asarray(closing_axis_xy, float)
    a = a / np.linalg.norm(a)
    z = np.array([0.0, 0.0, -1.0])
    y = np.array([a[0], a[1], 0.0])
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def camera_target_for_tcp(tcp_position: np.ndarray, R_WH: np.ndarray, mount_position, mount_rotation):
    """Camera (OpenCV) pose that corresponds to a hand pose with its TCP at ``tcp_position``.

    The hand frame is the flange turned -45 degrees about z (default F_T_EE), the flange is HAND_TCP behind the TCP along
    the hand's z axis; the camera is mounted at ``mount_position`` / ``mount_rotation`` in the flange frame.
    """
    R_FH = _rot_z(math.radians(-45.0))
    R_WF = R_WH @ R_FH.T
    p_F = tcp_position - HAND_TCP * R_WH[:, 2]
    return p_F + R_WF @ np.asarray(mount_position), R_WF @ np.asarray(mount_rotation)


def tool_area_boxes(root, correction: np.ndarray, margin: float = 0.05, top_above: float = 0.03, with_scene: bool = True):
    """Keep-out boxes (base frame, x y z hx hy hz) for every planner: the whole tool + socket as one box with ``margin`` on each side, up to
    ``top_above`` over the handle (2026-11-12: a scan tour touched the tool; its model is nominal and the camera cable swings), plus the
    obstacle height map around it (results/tool-view/scene_top.npz). A pick-up still works: the hand comes in above the box and only the
    final straight descent (checked separately) enters it."""
    import json
    from pathlib import Path

    tv = Path(root) / "results" / "tool-view"
    meta = json.loads((tv / "tool_scene.json").read_text())
    top = np.array(meta["top_center_base_m"])
    half = 0.020 + margin
    z_top = top[2] + top_above
    boxes = [(float(top[0]), float(top[1]), z_top / 2, half, half, z_top / 2)]
    if with_scene:
        scene = load_scene(tv / "scene_top.npz", correction, float(meta["marker_mm"]))
        scene.top_center = top
        extra, _ = obstacle_boxes(scene)
        boxes += [tuple(map(float, b)) for b in extra]
    return boxes
