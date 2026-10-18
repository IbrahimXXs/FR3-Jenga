"""MuJoCo snapshots of a push: arm at the start and at the end of the stroke."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np

from .config import SceneConfig
from .experiment import Experiment
from .pushability import PushStudyConfig, action_for


def render_push(scene: SceneConfig, row: dict[str, Any], study: PushStudyConfig, *, size=(540, 720),
                azimuth: float = 60.0, elevation: float = -22.0, distance: float = 1.7) -> np.ndarray:
    """Side-by-side images of a feasible push: tool at the end face, then at the end of the stroke."""
    action = action_for(scene, row["block"], row["side"], study)
    experiment = Experiment(scene, action, robot=True)
    model, data, driver = experiment.model, experiment.data, experiment.driver
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [scene.tower_xy[0] - 0.12, scene.tower_xy[1], scene.table_top + 0.22]
    camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
    target = model.body(action.target)
    adr = model.jnt_qposadr[target.jntadr[0]]
    start_position = data.qpos[adr:adr + 3].copy()
    frames = []
    with mujoco.Renderer(model, height=size[0], width=size[1]) as renderer:
        for label, q, travel in (("start", row["q_start"], 0.0), ("end of stroke", row["q_end"], action.max_travel)):
            data.qpos[driver.qpos_indices] = q
            # The block rides ahead of the tool: show it displaced by the stroke.
            data.qpos[adr:adr + 3] = start_position + experiment.direction * travel
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            image = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            cv2.putText(image, f"{row['block']} {row['side']}: {label}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            frames.append(image)
    return cv2.cvtColor(np.hstack(frames), cv2.COLOR_BGR2RGB)
