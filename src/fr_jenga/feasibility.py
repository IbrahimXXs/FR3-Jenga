"""Conservative sampled trajectories for one fixed, physically mounted FR3.

This is a feasibility filter, not a motion planner.  It checks a direct joint
transit and Cartesian push/withdrawal against the current frozen block poses.
Only the shaft's intended contact with the selected block is allowed during
the contact stroke.  A physical rollout must still monitor unexpected contact
and collapse: this check cannot predict where pushed blocks will move.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from weakref import WeakKeyDictionary

import mujoco
import numpy as np

from .fr3 import FR3Driver, _orientation


_ROBOT_GEOMS: WeakKeyDictionary = WeakKeyDictionary()


@dataclass
class TrajectoryCheck:
    feasible: bool
    reason: str
    stage: str
    start: np.ndarray
    direction: np.ndarray
    approach_qpos: list[np.ndarray] = field(default_factory=list)
    push_qpos: list[np.ndarray] = field(default_factory=list)
    withdrawal_qpos: list[np.ndarray] = field(default_factory=list)


def unexpected_collisions(model: mujoco.MjModel, data: mujoco.MjData,
                          target_name: str, *, allow_target_contact: bool = False,
                          penetration_tolerance: float = 1e-6) -> list[str]:
    """Return collisions involving arm, shaft or bracket, including self contact.

    Block--block and block--table support contacts are expected.  Target
    contact permissions apply exclusively to ``pusher_geom``, never the wrist
    or bracket.  The model's normal adjacent-link exclusions still apply.
    """
    target = model.geom(target_name + "_geom").id
    shaft = model.geom("pusher_geom").id
    robot_geoms = _ROBOT_GEOMS.get(model)
    if robot_geoms is None:
        robot_geoms = {gid for gid in range(model.ngeom)
                       if model.geom(gid).name.startswith("fr3_link")
                       or model.geom(gid).name in {"pusher_geom", "fr3_tool_bracket"}}
        _ROBOT_GEOMS[model] = robot_geoms
    collisions = set()
    for contact in data.contact:
        pair = {int(contact.geom1), int(contact.geom2)}
        if contact.dist >= -penetration_tolerance or not pair.intersection(robot_geoms):
            continue
        if allow_target_contact and pair == {target, shaft}:
            continue
        names = [model.geom(gid).name or f"geom_{gid}" for gid in sorted(pair)]
        collisions.add(" / ".join(names))
    return sorted(collisions)


def action_frame(scene: Any, data: mujoco.MjData, action: Any) -> tuple[np.ndarray, np.ndarray]:
    """Compute the requested end-face standoff from the block's current pose."""
    action.validate()
    if action.target not in scene.block_names:
        raise ValueError(f"unknown target {action.target!r}")
    block = scene.metadata["blocks"][action.target]
    long_axis = "x" if block["layer"] % 2 == 0 else "y"
    if action.side[-1] != long_axis:
        raise ValueError(f"{action.target} runs along {long_axis}; side must be -{long_axis} or +{long_axis}")
    geom = scene.model.geom(action.target + "_geom")
    direction = data.geom_xmat[geom.id].reshape(3, 3)[:, 0].copy()
    direction *= 1 if action.side[0] == "-" else -1
    start = data.geom_xpos[geom.id] - direction * (geom.size[0] + action.approach_gap)
    return start, direction


def check_trajectory(scene: Any, data: mujoco.MjData, driver: FR3Driver,
                     action: Any) -> TrajectoryCheck:
    """Check approach, entire requested stroke, and return to its standoff.

    All IK assignments occur on copied ``MjData``.  The source integration
    state, model, and controller settings remain unchanged.  Waypoints use
    at most 2.5 mm Cartesian increments, with additional joint interpolants
    below 0.02 rad / 3 mm collision-geometry-center motion.  Sampled checks
    cannot certify continuous collision freedom between their samples.
    """
    start, direction = action_frame(scene, data, action)
    result = TrajectoryCheck(False, "", "approach", start.copy(), direction.copy())
    model = scene.model
    scratch = mujoco.MjData(model)
    mujoco.mj_copyData(scratch, model, data)
    rotation = _orientation(direction)
    # Keep even transient Jacobian workspaces off the live controller.
    solver = FR3Driver(model, start, direction, driver.force_limit)
    qidx = driver.qpos_indices
    bounds = model.jnt_range[driver.joints]
    current = scratch.qpos[qidx].copy()

    def reject(stage: str, reason: str) -> TrajectoryCheck:
        result.stage, result.reason = stage, reason
        return result

    def check_joint_segment(previous: np.ndarray, desired: np.ndarray,
                            stage: str, allow_target: bool,
                            path: list[np.ndarray]) -> str | None:
        if not np.all(np.isfinite(desired)) or np.any(desired < bounds[:, 0]) or np.any(desired > bounds[:, 1]):
            return "joint_limit"
        scratch.qpos[qidx] = previous
        mujoco.mj_forward(model, scratch)
        geom_start = scratch.geom_xpos.copy()
        scratch.qpos[qidx] = desired
        mujoco.mj_forward(model, scratch)
        distance = float(np.max(np.linalg.norm(scratch.geom_xpos - geom_start, axis=1)))
        steps = max(1, int(np.ceil(np.max(np.abs(desired - previous)) / .02)),
                    int(np.ceil(distance / .003)))
        for weight in np.linspace(0, 1, steps + 1):
            q = previous + weight * (desired - previous)
            scratch.qpos[qidx] = q
            mujoco.mj_forward(model, scratch)
            collisions = unexpected_collisions(model, scratch, action.target,
                                               allow_target_contact=allow_target)
            if collisions:
                return "collision: " + "; ".join(collisions)
            if weight > 0:
                path.append(q.copy())
        return None

    # A prior probe may leave the shaft touching this same block.  Permit
    # only its contact on a near-collinear retreat to the new standoff.
    initial_tip = scratch.site_xpos[driver.site].copy()
    displacement = start - initial_tip
    retreat = bool(displacement @ direction <= 1e-6
                   and np.linalg.norm(displacement - direction * (displacement @ direction)) < .0005
                   and np.linalg.norm(scratch.site_xmat[driver.site].reshape(3, 3) - rotation) < .01)
    initial_collisions = unexpected_collisions(model, scratch, action.target,
                                               allow_target_contact=retreat)
    if initial_collisions:
        return reject("approach", "initial_collision: " + "; ".join(initial_collisions))
    if not solver.solve_pose(scratch, start, rotation):
        return reject("approach", "unreachable")
    approached = scratch.qpos[qidx].copy()
    problem = check_joint_segment(current, approached, "approach", retreat, result.approach_qpos)
    if problem:
        return reject("approach", problem)
    # Even when retreat begins in contact, it must actually reach a free
    # standoff before the new contact primitive is permitted to begin.
    collisions = unexpected_collisions(model, scratch, action.target)
    if collisions:
        return reject("approach", "standoff_collision: " + "; ".join(collisions))

    travel = action.probe_travel if action.probe_only else action.max_travel
    stroke = action.approach_gap + travel
    count = max(1, int(np.ceil(stroke / .0025)))
    distances = np.linspace(0, stroke, count + 1)
    previous = approached
    for stage, distances_to_check, path in (
        ("push", distances[1:], result.push_qpos),
        ("withdrawal", distances[-2::-1], result.withdrawal_qpos),
    ):
        for distance in distances_to_check:
            if not solver.solve_pose(scratch, start + direction * distance, rotation):
                return reject(stage, "unreachable")
            desired = scratch.qpos[qidx].copy()
            problem = check_joint_segment(previous, desired, stage, True, path)
            if problem:
                return reject(stage, problem)
            previous = desired
    result.feasible, result.reason, result.stage = True, "feasible", "complete"
    return result
