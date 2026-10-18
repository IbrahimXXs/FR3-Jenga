"""Simulated scans for validating the reconstruction against ground truth.

A "true" tower is built with shuffled sticker IDs (random block order, random A/B end), random block placement
error and a tower pose that differs from the nominal one. The wrist camera is rendered at survey viewpoints, markers
are detected with OpenCV, and the reconstruction sees only images, measured joints and an imperfect hand-eye result.
"""

from __future__ import annotations

import math
import tempfile
from dataclasses import replace
from pathlib import Path

import cv2
import mujoco
import numpy as np

from .reconstruct import Calibration, View, block_of, inv_T, make_T, rot_x, rot_z
from .survey import SurveyConfig, SurveyWorld, evaluate_candidates, select_viewpoints


def random_marker_ids(world: SurveyWorld, seed: int) -> dict[tuple[str, str], int]:
    """Shuffle which block (and which end) carries which sticker numbers."""
    rng = np.random.default_rng(seed)
    names = sorted({m.block for m in world.markers})
    numbers = rng.permutation(len(names))
    flips = rng.integers(0, 2, len(names))
    mapping = {}
    for name, number, flip in zip(names, numbers, flips):
        mapping[(name, "A")] = int(2 * number + flip)
        mapping[(name, "B")] = int(2 * number + 1 - flip)
    return mapping


def truth_config(base: SurveyConfig, seed: int, tower_shift=(0.012, -0.008), yaw_error_deg=2.5, block_xy_std=0.0012,
                 block_yaw_std_deg=1.2) -> SurveyConfig:
    scene = replace(base.scene, tower_xy=(base.scene.tower_xy[0] + tower_shift[0], base.scene.tower_xy[1] + tower_shift[1]),
                    tower_yaw=base.scene.tower_yaw + math.radians(yaw_error_deg), seed=seed,
                    position_std=(block_xy_std, block_xy_std, 0.0), yaw_std=math.radians(block_yaw_std_deg))
    return replace(base, scene=scene)


def hand_eye_truth(world: SurveyWorld) -> np.ndarray:
    q = world.lo * 0.5 + world.hi * 0.5
    pos_f, rot_f = world.flange_pose(q)
    pos_c, rot_c = world.camera_pose(q)
    return inv_T(make_T(rot_f, pos_f)) @ make_T(rot_c, pos_c)


def flange_T_base(world: SurveyWorld, q: np.ndarray) -> np.ndarray:
    pos, rot = world.flange_pose(q)
    return make_T(rot, pos - world.base_position)  # robot base frame: z = 0 at the table, identity orientation


def perturb(T: np.ndarray, rng, mm: float, deg: float) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    R = cv2.Rodrigues(axis * math.radians(deg))[0]
    return make_T(T[:3, :3] @ R, T[:3, 3] + rng.normal(size=3) * mm / 1000 / math.sqrt(3))


def survey_joint_configs(world: SurveyWorld, views_per_marker: int = 3) -> list[np.ndarray]:
    plan = replace(world.config.planning, views_per_marker=views_per_marker)
    world.config = replace(world.config, planning=plan)
    views = [v for v in evaluate_candidates(world, world.candidates(), 0) if v]
    return [views[i].q for i in select_viewpoints(world, views)]


def simulate_scan(world: SurveyWorld, qs: list[np.ndarray], cal: Calibration, *, q_noise: float = 0.0005, frames: int = 1,
                  seed: int = 0, width: int = 1280, height: int = 720, detect=None) -> list[View]:
    """Render each viewpoint, detect the markers, and package what a real scan would provide."""
    rng = np.random.default_rng(seed)
    world.model.vis.global_.offwidth, world.model.vis.global_.offheight = max(width, 1280), max(height, 720)
    renderer = mujoco.Renderer(world.model, height, width)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(world.config.marker.aruco_dictionary(), params)
    views = []
    for i, q in enumerate(qs):
        world.set_q(q)
        mujoco.mj_forward(world.model, world.data)
        renderer.update_scene(world.data, camera="wrist_cam")
        image = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2GRAY)
        corners, ids, _ = detector.detectMarkers(image)
        q_meas = q + rng.normal(0, q_noise, 7)
        T_base_cam = flange_T_base(world, q_meas) @ cal.T_flange_cam
        found = {} if ids is None else {int(k): c.reshape(4, 2) for k, c in zip(ids.ravel(), corners) if int(k) < 108}
        views.append(View(i, T_base_cam, found))
    renderer.close()
    return views


def truth_blocks(world: SurveyWorld) -> dict[int, dict]:
    """Ground truth by sticker block number: pose in the base frame and the (layer, slot) of the block."""
    out = {}
    for m in world.markers:
        n = block_of(m.id)
        b = world.blocks[m.block]
        pos = np.asarray(b["position"]) - world.base_position
        out[n] = dict(name=m.block, x=pos[0], y=pos[1], z=pos[2], yaw=b["yaw"], layer=b["layer"], slot=b["slot"])
    return out


def compare(rec, truth: dict[int, dict]) -> dict:
    """Errors of a reconstruction against the truth (yaw compared modulo 180 degrees: the block is symmetric)."""
    err_xy, err_z, err_yaw, layer_ok, slot_ok = [], [], [], [], []
    for n, b in rec.blocks.items():
        t = truth[n]
        err_xy.append(1000 * math.hypot(b.x - t["x"], b.y - t["y"]))
        err_z.append(1000 * abs(b.z - t["z"]))
        d = (b.yaw - t["yaw"]) % math.pi
        err_yaw.append(math.degrees(min(d, math.pi - d)))
        layer_ok.append(b.layer == t["layer"])
    return dict(blocks=len(rec.blocks), xy_rms_mm=float(np.sqrt(np.mean(np.square(err_xy)))), xy_max_mm=float(np.max(err_xy)),
                z_rms_mm=float(np.sqrt(np.mean(np.square(err_z)))), yaw_rms_deg=float(np.sqrt(np.mean(np.square(err_yaw)))),
                yaw_max_deg=float(np.max(err_yaw)), layer_accuracy=float(np.mean(layer_ok)))
