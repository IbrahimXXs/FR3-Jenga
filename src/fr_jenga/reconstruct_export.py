"""Turn a ``Reconstruction`` into a MuJoCo tower (survey world with stickers) and check it physically."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import mujoco
import numpy as np

from .config import SceneConfig
from .reconstruct import Reconstruction, rot_z, wrap_pi
from .scene import _blocks, build_scene
from .config import ActionConfig
from .survey import SurveyConfig


def _rect_axes(yaw: float):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s], [-s, c]])  # rows: long axis, short axis


def _push_apart(a: np.ndarray, b: np.ndarray, size: tuple[float, float], gap: float):
    """Minimum translation (2-vector, applied half to each) that separates two rectangles ``(x, y, yaw)``, or None."""
    best = None
    axes = np.vstack([_rect_axes(a[2]), _rect_axes(b[2])])
    d = b[:2] - a[:2]
    for axis in axes:
        ra = size[0] / 2 * abs(axis @ _rect_axes(a[2])[0]) + size[1] / 2 * abs(axis @ _rect_axes(a[2])[1])
        rb = size[0] / 2 * abs(axis @ _rect_axes(b[2])[0]) + size[1] / 2 * abs(axis @ _rect_axes(b[2])[1])
        overlap = ra + rb + gap - abs(axis @ d)
        if overlap <= 0:
            return None  # a separating axis exists
        if best is None or overlap < best[0]:
            best = (overlap, axis if axis @ d >= 0 else -axis)
    return best[0] * best[1]


def project_to_physical(rec: Reconstruction, size: tuple[float, float], gap: float = 0.0002) -> dict[str, Any]:
    """Make the estimate physically possible, in place: layer heights on the table-anchored lattice and no two blocks
    of a layer overlapping (pushed apart along the minimum translation). Returns how far blocks were moved."""
    moved_xy, moved_z = [], []
    for b in rec.blocks.values():
        z = rec.z0_table + (b.layer + 0.5) * rec.layer_height
        moved_z.append(1000 * abs(z - b.z))
        b.z, b.roll, b.pitch = z, 0.0, 0.0
    for layer in sorted({b.layer for b in rec.blocks.values()}):
        members = [b for b in rec.blocks.values() if b.layer == layer]
        start = {b.number: np.array([b.x, b.y]) for b in members}
        for _ in range(200):
            changed = False
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    a, b = members[i], members[j]
                    push = _push_apart(np.array([a.x, a.y, a.yaw]), np.array([b.x, b.y, b.yaw]), size, gap)
                    if push is not None:
                        a.x, a.y, b.x, b.y = a.x - push[0] / 2, a.y - push[1] / 2, b.x + push[0] / 2, b.y + push[1] / 2
                        changed = True
            if not changed:
                break
        moved_xy += [1000 * float(np.linalg.norm(np.array([b.x, b.y]) - start[b.number])) for b in members]
    return dict(z_shift_mm=dict(median=float(np.median(moved_z)), max=float(np.max(moved_z))),
                xy_shift_mm=dict(median=float(np.median(moved_xy)), max=float(np.max(moved_xy)), blocks_moved=int(np.sum(np.array(moved_xy) > 0.05))))


def to_survey_config(rec: Reconstruction, base: SurveyConfig) -> tuple[SurveyConfig, dict[tuple[str, str], int], dict[int, str]]:
    """Survey config whose tower stands where the reconstruction says, plus the sticker ID of every block end.

    Returns ``(config, marker_ids, block_names)``: ``marker_ids[(block name, 'A'|'B')]`` is the sticker on the block's
    local -x / +x end, ``block_names[number]`` the scene block (``block_LL_S``) that holds sticker block ``number``.
    Offsets are relative to the nominal 3-per-layer grid at the fitted tower pose; yaw is folded to (-90, 90] degrees by
    flipping the block (which swaps which sticker faces which end).
    """
    import copy

    rec = copy.deepcopy(rec)  # the physical projection below must not alter the caller's estimate
    scene = base.scene
    # measured geometry: layer height from the fit, neighbour pitch inside layers (block width + gap)
    pitches = []
    R0 = rot_z(rec.tower_yaw)
    for layer in sorted({b.layer for b in rec.blocks.values()}):
        mem = sorted((b for b in rec.blocks.values() if b.layer == layer), key=lambda b: b.slot)
        for a, b in zip(mem, mem[1:]):
            d = R0.T @ np.array([b.x - a.x, b.y - a.y, 0.0])
            pitches.append(abs(d[1] if layer % 2 == 0 else d[0]))
    length, width, _ = scene.block_dimensions
    length = rec.cal.block[0] if getattr(rec, "cal", None) is not None else length
    spacing = float(np.clip(np.median(pitches) - width, 0.0, 0.004)) if pitches else scene.spacing
    # The layer pitch is what a layer really spans (each layer stands on its thickest block, so it exceeds the mean block
    # thickness by a few tenths of a mm). Gaps between layers would just close under gravity, so blocks get the pitch.
    scene = replace(scene, block_dimensions=(length, width, rec.layer_height), spacing=spacing)
    rec.projection = project_to_physical(rec, (length, width))
    shift = np.asarray(scene.robot_base_position)[:2]
    tower_xy = (rec.tower_center[0] + shift[0], rec.tower_center[1] + shift[1])
    n_layers = max(18, 1 + max((b.layer for b in rec.blocks.values()), default=17))  # blocks stacked on top add layers
    scene = replace(scene, tower_xy=tower_xy, tower_yaw=rec.tower_yaw, measured_blocks={}, position_std=(0.0, 0.0, 0.0), yaw_std=0.0,
                    tower_layers=n_layers)
    nominal = {b["name"]: b for b in _blocks(scene)}
    R = rot_z(rec.tower_yaw)
    W = scene.block_dimensions[1] + scene.spacing
    measured, ids, names = {}, {}, {}
    for layer in sorted({b.layer for b in rec.blocks.values()}):
        members = sorted((b for b in rec.blocks.values() if b.layer == layer), key=lambda b: b.slot)
        # nearest free slot by the transverse coordinate (handles layers with fewer than three blocks)
        free = [0, 1, 2]
        for b in sorted(members, key=lambda b: b.slot):
            local = R.T @ np.array([b.x - rec.tower_center[0], b.y - rec.tower_center[1], 0.0])
            t = local[1] if layer % 2 == 0 else local[0]
            slot = min(free, key=lambda s: abs(t - (s - 1) * W))
            free.remove(slot)
            name = f"block_{layer:02d}_{slot}"
            names[b.number] = name
            nom = nominal[name]
            world_pos = np.array([b.x + shift[0], b.y + shift[1], b.z + scene.table_top])
            offset = R.T @ (world_pos - np.asarray(nom["position"]))
            base_yaw = rec.tower_yaw + (layer % 2) * math.pi / 2
            delta = wrap_pi(b.yaw - base_yaw)
            flipped = abs(delta) > math.pi / 2
            if flipped:
                delta = wrap_pi(delta + math.pi)
            measured[name] = dict(position_offset=[float(offset[0]), float(offset[1]), float(offset[2])], yaw_offset=float(delta))
            ida, idb = 2 * b.number, 2 * b.number + 1  # reconstruction: A (even id) at -x_K, B at +x_K
            ids[(name, "A")], ids[(name, "B")] = (idb, ida) if flipped else (ida, idb)
    # blocks the scan did not see keep their nominal pose and nominal ids (flagged by the caller)
    unused = [i for i in range(54) if i not in rec.blocks]
    free_names = [n for n in nominal if n not in names.values()]
    for name, number in zip(sorted(free_names), unused):
        names[number] = name
        ids[(name, "A")], ids[(name, "B")] = 2 * number, 2 * number + 1
    to_survey_config.last_projection = rec.projection  # for reporting
    # slots with no block (it was pulled out and stacked on top, or a stacked layer is not full) stay empty in the twin
    absent = tuple(sorted(n for n in nominal if n not in names.values()))
    return replace(base, scene=replace(scene, measured_blocks=measured, absent_blocks=absent)), ids, names


def settle_test(config: SurveyConfig, seconds: float = 1.5) -> dict[str, Any]:
    """Let the reconstructed tower stand under gravity with the repo's contact model; report how far blocks drift."""
    scene = config.scene
    built = build_scene(scene, ActionConfig(target="block_00_1"))
    model = mujoco.MjModel.from_xml_string(built.xml)
    data = mujoco.MjData(model)
    names = [n for n in built.block_names]
    ids = [model.body(n).id for n in names]
    mujoco.mj_forward(model, data)
    start = data.xpos[ids].copy()
    start_quat = data.xquat[ids].copy()
    steps = int(seconds / model.opt.timestep)
    for _ in range(steps):
        mujoco.mj_step(model, data)
    drift = np.linalg.norm(data.xpos[ids] - start, axis=1)
    dots = np.abs(np.sum(data.xquat[ids] * start_quat, axis=1)).clip(0, 1)
    rotation = np.degrees(2 * np.arccos(dots))
    return dict(seconds=seconds, max_drift_mm=float(1000 * drift.max()), mean_drift_mm=float(1000 * drift.mean()),
                max_rotation_deg=float(rotation.max()), stable=bool(drift.max() < 0.005 and rotation.max() < 2.0),
                worst_block=names[int(np.argmax(drift))])
