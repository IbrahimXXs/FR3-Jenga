"""Can the FR3 push every block of the tower all the way out, from either end?

For each of the 108 (block, end face) pushes this module

* checks the whole stroke kinematically (IK for the fixed tool orientation at every
  2.5 mm, collisions against every block, table and the arm itself, then the withdrawal),
  using the same ``check_trajectory`` filter as the contact experiments, but with the
  stroke extended to the full removal distance;
* scores the arm along that stroke: Yoshikawa manipulability, the largest force it can
  push with along the stroke direction before a joint torque limit is hit (with gravity
  taking its share), and the distance to the joint limits;
* optionally runs the full physical push in MuJoCo and records whether the block really
  left the tower, and why not if it did not.

A *push* moves the target along its long axis through the tower until its trailing end
clears the far face.  The tool is the existing horizontal shaft on a 100 mm drop fixture;
``pusher_shaft_length`` must exceed the stroke or the fixture itself runs into the tower.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import multiprocessing
import os
from typing import Any

import mujoco
import numpy as np

from .config import ActionConfig, SceneConfig
from .experiment import Experiment
from .feasibility import check_trajectory
from . import fr3
from .fr3 import TORQUE_LIMITS
from .scene import build_scene

GRAVITY = 9.81


@dataclass(frozen=True)
class PushStudyConfig:
    travel_margin: float = 0.006  # m pushed beyond the geometric removal distance
    speed: float = 0.01  # m/s
    force_limit: float = 20.0  # N, command limit of the physical trial
    timeout: float = 90.0  # s of approach + push for the physical trial
    samples: int = 40  # stroke samples for the manipulability metrics
    extra_ik_seeds: int = 12  # additional IK starts before a pose is called unreachable (0 = built-in three only)


def candidates(scene: SceneConfig) -> list[tuple[str, str]]:
    """Every (block name, side) end-face push of the tower."""
    out = []
    for layer in range(scene.num_layers):
        axis = "x" if layer % 2 == 0 else "y"
        for slot in range(3):
            for sign in "-+":
                out.append((f"block_{layer:02d}_{slot}", sign + axis))
    return out


def required_force(scene: SceneConfig, block: str) -> float:
    """Friction force [N] to start sliding the block, assuming the layers above load it equally.

    The block carries a third of everything above it on its top face and that load plus its own
    weight on its bottom face; both faces slide at the block-block coefficient.
    """
    layer = int(block.split("_")[1])
    above = (scene.num_layers - 1 - layer) * 3 * scene.block_mass * GRAVITY / 3
    return scene.effective_friction["block_block"][0] * (2 * above + scene.block_mass * GRAVITY)


def action_for(scene: SceneConfig, block: str, side: str, study: PushStudyConfig) -> ActionConfig:
    removal = build_scene(scene, ActionConfig(target=block, side=side)).metadata["removal_distance"]
    return ActionConfig(target=block, side=side, max_travel=removal + study.travel_margin,
                        speed=study.speed, force_limit=study.force_limit, timeout=study.timeout)


def stroke_metrics(experiment: Experiment, qs: list[np.ndarray], direction: np.ndarray,
                   samples: int) -> dict[str, float]:
    """Manipulability of the arm at the tool tip along a sampled joint-space stroke."""
    model, driver = experiment.model, experiment.driver
    data = mujoco.MjData(model)
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    picks = np.unique(np.linspace(0, len(qs) - 1, min(samples, len(qs))).round().astype(int))
    yoshikawa, sigma, velocity_gain, force_cap, margin = [], [], [], [], []
    bounds = model.jnt_range[driver.joints]
    for index in picks:
        data.qpos[driver.qpos_indices] = qs[index]
        mujoco.mj_forward(model, data)
        mujoco.mj_jacSite(model, data, jacp, jacr, driver.site)
        jv, jr = jacp[:, driver.dof_indices], jacr[:, driver.dof_indices]
        jac = np.vstack((jv, jr))
        singular = np.linalg.svd(jac, compute_uv=False)
        yoshikawa.append(float(np.prod(singular)))
        sigma.append(float(singular[-1]))
        # Tool-tip speed along the push per unit joint speed: 1 / sqrt(u' (Jv Jv')^-1 u).
        velocity_gain.append(float(1 / math.sqrt(direction @ np.linalg.solve(jv @ jv.T + 1e-12 * np.eye(3), direction))))
        # Largest force along u with every joint torque within its limit, gravity included.
        a = jv.T @ direction
        bias = data.qfrc_bias[driver.dof_indices]
        limit = np.inf
        for ai, bi, ti in zip(a, bias, TORQUE_LIMITS):
            if abs(ai) > 1e-9:
                limit = min(limit, max(0.0, ((ti - bi) / ai) if ai > 0 else ((-ti - bi) / ai)))
        force_cap.append(float(limit))
        margin.append(float(np.min(np.minimum(qs[index] - bounds[:, 0], bounds[:, 1] - qs[index]))))
    return dict(yoshikawa_min=min(yoshikawa), yoshikawa_mean=float(np.mean(yoshikawa)), sigma_min=min(sigma),
                velocity_gain_min=min(velocity_gain), max_push_force_N=min(force_cap), joint_margin_min_rad=min(margin))


def kinematic_push(scene: SceneConfig, block: str, side: str, study: PushStudyConfig) -> dict[str, Any]:
    """Full-stroke feasibility and manipulability of one push; never raises for infeasible ones."""
    record: dict[str, Any] = dict(block=block, side=side, layer=int(block.split("_")[1]), slot=int(block[-1]),
                                  required_force_N=required_force(scene, block))
    action = action_for(scene, block, side, study)
    try:
        experiment = Experiment(scene, action, robot=True)
    except ValueError as exc:
        text = str(exc)
        record.update(feasible=False, stage="initial", reason="unreachable" if "unreachable" in text else "collision",
                      detail=text[:160])
        return record
    check = check_trajectory(experiment.scene, experiment.data, experiment.driver, action)
    record.update(feasible=check.feasible, stage=check.stage, reason=check.reason.split(":")[0] if check.feasible
                  else check.reason.split(";")[0][:120], detail=check.reason[:200])
    if check.feasible:
        start_q = experiment.data.qpos[experiment.driver.qpos_indices].copy()
        record["q_start"] = start_q.tolist()
        record["q_end"] = check.push_qpos[-1].tolist()
        record.update(stroke_metrics(experiment, [start_q, *check.push_qpos], check.direction, study.samples))
        record["force_margin"] = record["max_push_force_N"] / record["required_force_N"]
    return record


def physical_push(scene: SceneConfig, block: str, side: str, study: PushStudyConfig) -> dict[str, Any]:
    """Run the full push in the dynamic simulation and keep the outcome."""
    action = action_for(scene, block, side, study)
    result = Experiment(scene, action, robot=True).run()
    keys = ("success", "termination_reason", "termination_detail", "fully_removed", "target_displacement_m",
            "peak_contact_force_N", "peak_neighbor_displacement_m", "collapse", "time_s")
    return {key: result.get(key) for key in keys} | dict(action_force_limit_N=action.force_limit)


def _ik_seeds(count: int = 12) -> tuple[np.ndarray, ...]:
    """Fixed, spread-out starting postures so an IK local minimum is not mistaken for unreachable."""
    rng = np.random.default_rng(0)
    low, high = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159]), np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])
    return tuple(low + 0.1 * (high - low) + rng.random(7) * 0.8 * (high - low) for _ in range(count))


_JOB: tuple | None = None


def _run(index: int) -> dict[str, Any]:
    assert _JOB is not None
    scene, items, study, mode = _JOB
    block, side = items[index]
    try:
        if mode == "physical":
            return dict(block=block, side=side, **physical_push(scene, block, side, study))
        return kinematic_push(scene, block, side, study)
    except Exception as exc:  # keep a long sweep alive; the failure is recorded, not hidden
        return dict(block=block, side=side, feasible=False, stage="error", reason=type(exc).__name__, detail=str(exc)[:160])


def evaluate(scene: SceneConfig, study: PushStudyConfig, items: list[tuple[str, str]] | None = None,
             *, mode: str = "kinematic", workers: int = 0) -> list[dict[str, Any]]:
    """Evaluate pushes in forked workers (each builds its own model)."""
    global _JOB
    fr3.EXTRA_IK_SEEDS = _ik_seeds(study.extra_ik_seeds)
    items = items if items is not None else candidates(scene)
    _JOB = (scene, items, study, mode)
    workers = min(workers or os.cpu_count() or 1, len(items))
    try:
        if workers == 1:
            return [_run(i) for i in range(len(items))]
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            return pool.map(_run, range(len(items)), chunksize=1)
    finally:
        _JOB = None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    feasible = [r for r in rows if r.get("feasible")]
    blocks = {r["block"] for r in feasible}
    return dict(pushes=len(rows), feasible_pushes=len(feasible), blocks_pushable=len(blocks),
                blocks_total=len({r["block"] for r in rows}),
                both_sides=sum(1 for b in blocks if sum(r["block"] == b for r in feasible) == 2),
                mean_yoshikawa=float(np.mean([r["yoshikawa_min"] for r in feasible])) if feasible else 0.0,
                min_force_margin=float(min(r["force_margin"] for r in feasible)) if feasible else 0.0,
                median_force_margin=float(np.median([r["force_margin"] for r in feasible])) if feasible else 0.0)


def with_tower(scene: SceneConfig, *, distance: float, lateral: float, yaw_deg: float) -> SceneConfig:
    """Place the tower ``distance`` in front of and ``lateral`` to the left of the (fixed) robot base."""
    base = scene.robot_base_position
    return replace(scene, tower_xy=(0.0, 0.0), tower_yaw=math.radians(yaw_deg),
                   robot_base_position=(-distance, -lateral, base[2]))
