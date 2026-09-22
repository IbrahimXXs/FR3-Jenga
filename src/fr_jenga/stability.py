"""Sustained physical stability checks for an unacted-on assembly.

Velocities are checked at every integration step. Poses are sampled at most
10 ms apart, while each current pose is also checked against the window's
oldest pose. Passing requires both low velocity and bounded motion for the
entire window; a low velocity at an oscillation's turning point is insufficient.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Iterable

import mujoco
import numpy as np

from .config import SceneConfig


class StabilityGate:
    """Measure one initial-settling attempt without modifying simulator state.

    Construct after initialization, call ``mj_forward`` to refresh body poses,
    then call ``update`` before stepping and after every settling step. The
    caller stops when ``update`` returns true or ``timed_out`` becomes true.
    Recreate the gate after a reset or restore that moves simulation time back.
    """

    def __init__(self, model: mujoco.MjModel, block_names: Iterable[str], config: SceneConfig):
        self.config = config
        self.body_ids = np.asarray([model.body(name).id for name in block_names], dtype=int)
        if not len(self.body_ids):
            raise ValueError("stability gate requires at least one block")
        joint_ids = model.body_jntadr[self.body_ids]
        if np.any(joint_ids < 0) or np.any(model.jnt_type[joint_ids] != mujoco.mjtJoint.mjJNT_FREE):
            raise ValueError("stability gate blocks must have free joints")
        dof_addresses = model.jnt_dofadr[joint_ids]
        self.velocity_indices = dof_addresses[:, None] + np.arange(6)
        self.sample_interval = min(0.01, config.initial_settle_window / 10)
        self._samples: deque[tuple[float, np.ndarray, np.ndarray]] = deque()
        self._start_time: float | None = None
        self._last_time: float | None = None
        self._elapsed = 0.0
        self._stable_duration = 0.0
        self._linear_speed = 0.0
        self._angular_speed = 0.0
        self._position_change = 0.0
        self._rotation_change = 0.0
        self._finite = True
        self._ready = False
        self._reset_pose_metrics = False

    @property
    def elapsed(self) -> float:
        return self._elapsed

    @property
    def timed_out(self) -> bool:
        return not self._ready and self.elapsed + 1e-12 >= self.config.initial_settle_max_time

    @staticmethod
    def _rotation_change_from(reference: np.ndarray, quaternions: np.ndarray) -> float:
        # q and -q encode the same physical orientation.
        dots = np.abs(np.sum(quaternions * reference, axis=-1))
        return float(np.max(2 * np.arccos(np.clip(dots, 0, 1))))

    def update(self, data: mujoco.MjData) -> bool:
        time = float(data.time)
        positions = data.xpos[self.body_ids].copy()
        quaternions = data.xquat[self.body_ids].copy()
        velocities = data.qvel[self.velocity_indices]
        self._ready = False
        # A numerical failure cannot become a valid initial assembly merely
        # because MuJoCo subsequently resets an invalid state automatically.
        self._finite = self._finite and bool(
            np.isfinite(time)
            and np.all(np.isfinite(data.qpos))
            and np.all(np.isfinite(data.qvel))
            and np.all(np.isfinite(positions))
            and np.all(np.isfinite(quaternions))
        )
        if not self._finite:
            self._samples.clear()
            self._stable_duration = 0.0
            return False
        if self._last_time is not None and time < self._last_time - 1e-12:
            raise ValueError("simulation time moved backwards; create a new stability gate")
        self._last_time = time
        if self._start_time is None:
            self._start_time = time
        self._elapsed = time - self._start_time
        if self._reset_pose_metrics:
            self._position_change = self._rotation_change = 0.0
            self._reset_pose_metrics = False
        self._linear_speed = float(np.max(np.linalg.norm(velocities[:, :3], axis=1)))
        self._angular_speed = float(np.max(np.linalg.norm(velocities[:, 3:], axis=1)))
        if (
            self._linear_speed > self.config.initial_linear_speed
            or self._angular_speed > self.config.initial_angular_speed
        ):
            self._samples.clear()
            self._stable_duration = 0.0
            self._position_change = self._rotation_change = 0.0
            return False

        if not self._samples:
            self._samples.append((time, positions, quaternions))
        elif time - self._samples[-1][0] + 1e-12 >= self.sample_interval:
            self._samples.append((time, positions, quaternions))
            # Keep one sample at or before the start of the required window,
            # so a sparse history can never count an incomplete window.
            cutoff = time - self.config.initial_settle_window
            while len(self._samples) > 1 and self._samples[1][0] <= cutoff + 1e-12:
                self._samples.popleft()
            reference_positions, reference_quaternions = self._samples[0][1:]
            self._position_change = max(
                float(np.max(np.linalg.norm(sample_positions - reference_positions, axis=1)))
                for _, sample_positions, _ in self._samples
            )
            self._rotation_change = max(
                self._rotation_change_from(reference_quaternions, sample_quaternions)
                for _, _, sample_quaternions in self._samples
            )

        reference_time, reference_positions, reference_quaternions = self._samples[0]
        self._position_change = max(
            self._position_change,
            float(np.max(np.linalg.norm(positions - reference_positions, axis=1))),
        )
        self._rotation_change = max(
            self._rotation_change,
            self._rotation_change_from(reference_quaternions, quaternions),
        )
        if (
            self._position_change > self.config.initial_position_tolerance
            or self._rotation_change > self.config.initial_rotation_tolerance
        ):
            self._samples.clear()
            self._samples.append((time, positions, quaternions))
            self._stable_duration = 0.0
            # Keep the failed window metrics in report() for this update.
            # A fresh window begins on the next observation.
            self._reset_pose_metrics = True
            return False

        self._stable_duration = time - reference_time
        self._ready = bool(
            self.elapsed + 1e-12 >= self.config.initial_settle_min_time
            and self._stable_duration + 1e-12 >= self.config.initial_settle_window
            and self.elapsed <= self.config.initial_settle_max_time + 1e-12
        )
        return self._ready

    def report(self) -> dict[str, Any]:
        """JSON-safe acceptance evidence; lengths are m, time s, angles rad."""
        return {
            "settled": self._ready,
            "finite": self._finite,
            "timed_out": self.timed_out,
            "elapsed_s": self.elapsed,
            "stable_window_s": self._stable_duration,
            "max_linear_speed_m_s": self._linear_speed,
            "max_angular_speed_rad_s": self._angular_speed,
            "max_position_change_m": self._position_change,
            "max_rotation_change_rad": self._rotation_change,
            "window_samples": len(self._samples),
            "criteria": {
                "minimum_time_s": self.config.initial_settle_min_time,
                "maximum_time_s": self.config.initial_settle_max_time,
                "window_s": self.config.initial_settle_window,
                "linear_speed_m_s": self.config.initial_linear_speed,
                "angular_speed_rad_s": self.config.initial_angular_speed,
                "position_change_m": self.config.initial_position_tolerance,
                "rotation_change_rad": self.config.initial_rotation_tolerance,
            },
        }
