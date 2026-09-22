"""Persistent contact episodes and explicit counterfactual snapshots.

Only reset constructs an assembly. Execute never restores blocks or assigns
robot positions; speculative comparisons require an explicit restore_state.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace
import json
from pathlib import Path
import uuid

import mujoco
import numpy as np

from .config import ActionConfig, SceneConfig
from .experiment import Experiment
from .feasibility import TrajectoryCheck, action_frame, check_trajectory, unexpected_collisions
from .outcomes import primary_failure


@dataclass(frozen=True)
class Primitive:
    """A probe holds at its end; push completes and retreats; withdraw retreats."""
    kind: str
    action: ActionConfig | None = None

    def __post_init__(self):
        if self.kind not in {"probe", "push", "withdraw"}:
            raise ValueError("primitive kind must be probe, push, or withdraw")
        if self.kind != "withdraw" and self.action is None:
            raise ValueError("probe and push require an ActionConfig")


@dataclass(frozen=True)
class WorldState:
    """Continuation state for this exact reset generation, not pose playback."""
    generation: str
    integration_state: np.ndarray
    controller: dict
    actuator_ctrlrange: np.ndarray
    actuator_forcerange: np.ndarray
    warnings: tuple[tuple[int, int], ...]
    remaining_blocks: tuple[str, ...]
    history: tuple[dict, ...]
    context: dict | None
    status: str
    initialization_report: dict
    episode_state: dict


class World:
    """One tower, one fixed fixture/robot, and a sequence of physical actions.

    FR3 mode supports retargeting through checked, physically executed joint
    transits. The one-axis rail deliberately lists only approaches on its
    fixed track. It cannot be moved to another slot or face by choosing it.
    """

    def __init__(self, scene_config: SceneConfig | None = None, *, robot: bool = True):
        self.robot = robot
        self.status = "not_reset"
        self.history: list[dict] = []
        self.last_experiment = None
        self._context = None
        self._busy = False
        if scene_config is not None:
            self.reset(scene_config)

    def reset(self, scene_config: SceneConfig) -> dict:
        if self._busy:
            raise RuntimeError("Cannot reset during an action")
        self.scene_config = scene_config
        # A fixed commissioning pose, independent of the next selected action.
        startup = Experiment(scene_config, ActionConfig(), robot=self.robot)
        self.scene, self.model, self.data, self.driver = startup.scene, startup.model, startup.data, startup.driver
        self._generation = uuid.uuid4().hex
        self.history = []
        self._context = None
        self.last_experiment = None
        self.remaining_blocks = set(self.scene.block_names)
        self._rail_origin = self.scene.pusher_start.copy()
        self._rail_direction = self.scene.direction.copy()
        reason, _ = startup.settle_initial()
        self.initialization_report = copy.deepcopy(startup.initialization_report)
        self.status = "ready" if reason is None else "initialization_rejected"
        self._initial_centers = self.data.geom_xpos[startup.gids].copy()
        self._initial_rotations = self.data.geom_xmat[startup.gids].reshape(-1, 3, 3).copy()
        self._initial_sizes = self.model.geom_size[startup.gids, :3].copy()
        self.initialization_trace = startup.rows
        self._block_ids = np.array([self.model.body(name).id for name in self.scene.block_names])
        self.episode_reference_positions = self.data.xpos[self._block_ids].copy()
        self.episode_reference_up = self.data.xmat[self._block_ids].reshape(-1, 3, 3)[:, :, 2].copy()
        self.episode_reference_time_s = float(self.data.time)
        self._episode_peak_displacement = np.zeros(len(self._block_ids))
        self._episode_peak_non_target = 0.0
        self.failure_events = []
        self._transit_reference = None
        self._transit_metrics = {}
        return copy.deepcopy(self.initialization_report)

    def _latch_failure(self, reason, phase, detail):
        event = {"reason": reason, "phase": phase, "time_s": float(self.data.time), "detail": detail}
        if not any(e["reason"] == reason and e["phase"] == phase for e in self.failure_events):
            self.failure_events.append(event)
        self.status = primary_failure(self.failure_events)["reason"]
        return event

    def _monitor_episode(self, phase, *, exclude_target=None):
        """Monitor against the settled assembly, including during tool transit."""
        delta = self.data.xpos[self._block_ids] - self.episode_reference_positions
        distances = np.linalg.norm(delta, axis=1)
        self._episode_peak_displacement = np.maximum(self._episode_peak_displacement, distances)
        mask = np.array([name in self.remaining_blocks and name != exclude_target
                         for name in self.scene.block_names])
        if not np.any(mask):
            return None
        self._episode_peak_non_target = max(self._episode_peak_non_target, float(np.max(distances[mask])))
        up = self.data.xmat[self._block_ids].reshape(-1, 3, 3)[:, :, 2]
        tilt = np.arccos(np.clip(np.sum(up * self.episode_reference_up, axis=1), -1, 1))
        dropped = -delta[:, 2] > np.maximum(0.008, 1.2 * self._initial_sizes[:, 2])
        if np.any(mask & (dropped | (tilt > np.deg2rad(25)))):
            return self._latch_failure("collapse", phase, "Remaining tower dropped or tilted relative to the settled assembly")
        if np.any(mask & (np.linalg.norm(delta[:, :2], axis=1) > 0.025)):
            return self._latch_failure("disturbance_abort", phase, "Remaining tower translated over 25 mm relative to the settled assembly")
        return None

    def episode_metrics(self):
        delta = self.data.xpos[self._block_ids] - self.episode_reference_positions
        return {"reference_time_s": self.episode_reference_time_s,
                "peak_non_target_displacement_m": self._episode_peak_non_target,
                "peak_block_displacement_m": float(np.max(self._episode_peak_displacement)),
                "block_displacements_m": {name: delta[i].tolist() for i, name in enumerate(self.scene.block_names)},
                "failures": copy.deepcopy(self.failure_events)}

    def initial_exit_boundary(self, direction):
        local = np.einsum("nji,j->ni", self._initial_rotations, direction)
        extent = np.sum(np.abs(local) * self._initial_sizes, axis=1)
        return float(np.max(self._initial_centers @ direction + extent))

    def observe(self, *, visible_blocks=None) -> dict:
        """Idealized pose tracking, encoders and tool force; no hidden contacts.

        A perception adapter may restrict visible_blocks. These noiseless
        simulation measurements do not claim real visibility or force fidelity.
        """
        self._require_reset()
        names = list(self.scene.block_names) if visible_blocks is None else list(visible_blocks)
        if not set(names) <= set(self.scene.block_names):
            raise ValueError("visible_blocks contains an unknown block")
        tool_geoms = set(np.flatnonzero(self.model.geom_bodyid == self.model.body("pusher").id))
        force = np.zeros(3)
        for index, contact in enumerate(self.data.contact):
            if contact.efc_address < 0 or not tool_geoms.intersection((contact.geom1, contact.geom2)):
                continue
            wrench = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, index, wrench)
            world_force = contact.frame.reshape(3, 3).T @ wrench[:3]
            force += world_force if contact.geom2 in tool_geoms else -world_force
        observation = {
            "time_s": float(self.data.time), "status": self.status,
            "sensor_model": "ideal pose tracking and tool contact force; no noise/occlusion calibration",
            "tool_position_m": self.data.site_xpos[self.model.site("pusher_tip").id].copy(),
            "tool_contact_force_N": force,
            "block_poses": {name: {"position_m": self.data.xpos[self.model.body(name).id].copy(),
                                    "quaternion_wxyz": self.data.xquat[self.model.body(name).id].copy()}
                            for name in names},
            "remaining_blocks": tuple(sorted(self.remaining_blocks)),
            "episode": self.episode_metrics(), "recovery_required": bool(self.failure_events),
        }
        if self.robot:
            observation["joint_position_rad"] = self.data.qpos[self.driver.qpos_indices].copy()
            observation["joint_velocity_rad_s"] = self.data.qvel[self.driver.dof_indices].copy()
        return observation

    def _require_reset(self):
        if self.status == "not_reset":
            raise RuntimeError("Call reset(scene_config) first")

    def check_action(self, action: ActionConfig) -> TrajectoryCheck:
        self._require_reset()
        action.validate()
        start, direction = action_frame(self.scene, self.data, action)
        def rejected(reason):
            return TrajectoryCheck(False, reason, "approach", start, direction)
        if self.status != "ready":
            return rejected(self.status)
        if action.target not in self.remaining_blocks:
            return rejected("target_already_removed")
        if self.robot:
            return check_trajectory(self.scene, self.data, self.driver, action)
        offset = start - self._rail_origin
        axial = float(offset @ self._rail_direction)
        transverse = offset - axial * self._rail_direction
        if np.linalg.norm(transverse) > 0.0005 or direction @ self._rail_direction < 0.9999:
            return rejected("outside_fixed_rail_track")
        joint = self.model.joint("pusher_slide")
        travel = action.probe_travel if action.probe_only else action.max_travel
        if axial < joint.range[0] or axial + action.approach_gap + travel > joint.range[1]:
            return rejected("rail_travel_limit")
        return TrajectoryCheck(True, "feasible", "complete", start, direction)

    def valid_candidates(self, template: ActionConfig | None = None, *, targets=None) -> list[ActionConfig]:
        """Enumerate remaining end faces and filter from the current world.

        This does not rank candidates or predict removal success. Full stroke
        and withdrawal checks use the template's travel and physical limits.
        """
        self._require_reset()
        if self.status != "ready":
            return []
        template = template or ActionConfig()
        names = sorted(self.remaining_blocks if targets is None else set(targets) & self.remaining_blocks)
        valid = []
        for name in names:
            axis = "x" if self.scene.metadata["blocks"][name]["layer"] % 2 == 0 else "y"
            for side in ("-" + axis, "+" + axis):
                action = replace(template, target=name, side=side)
                if self.check_action(action).feasible:
                    valid.append(action)
        return valid

    def _step_transit(self, target, allow_target_contact):
        previous = self.data.time
        try:
            mujoco.mj_step(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
        except (mujoco.FatalError, ValueError) as exc:
            self._latch_failure("numerical_failure", "transit", str(exc))
            return "numerical_failure"
        if (self.data.time <= previous or not np.all(np.isfinite(self.data.qpos))
                or not np.all(np.isfinite(self.data.qvel)) or not np.all(np.isfinite(self.data.qacc))
                or any(w.number for w in self.data.warning)):
            self._latch_failure("numerical_failure", "transit", "Nonfinite state, reset clock, or MuJoCo warning")
            return "numerical_failure"
        self._update_transit_metrics()
        event = self._monitor_episode("transit")
        if self.robot:
            collisions = unexpected_collisions(self.model, self.data, target,
                                               allow_target_contact=allow_target_contact)
            if collisions:
                self._latch_failure("collision_abort", "transit", "; ".join(collisions))
        if event is not None or self.failure_events:
            return primary_failure(self.failure_events)["reason"]
        return None

    def _update_transit_metrics(self):
        if self._transit_reference is None:
            return
        delta = self.data.xpos[self._block_ids] - self._transit_reference
        peaks = np.maximum(self._transit_metrics["block_peak_displacement_m"], np.linalg.norm(delta, axis=1))
        self._transit_metrics["block_peak_displacement_m"] = peaks.tolist()
        self._transit_metrics["peak_block_displacement_m"] = float(np.max(peaks))
        self._transit_metrics["block_displacements_m"] = {
            name: delta[i].tolist() for i, name in enumerate(self.scene.block_names)}
        force = self.observe(visible_blocks=[])["tool_contact_force_N"]
        self._transit_metrics["peak_contact_force_N"] = max(
            self._transit_metrics["peak_contact_force_N"], float(np.linalg.norm(force)))

    def _transit(self, check, action):
        """Execute the checked approach without changing qpos directly."""
        begin = float(self.data.time)
        block_ids = [self.model.body(name).id for name in self.scene.block_names]
        initial_blocks = self.data.xpos[block_ids].copy()
        self._transit_reference = initial_blocks
        self._transit_metrics = {"block_peak_displacement_m": [0.0] * len(block_ids),
                                 "peak_block_displacement_m": 0.0, "peak_contact_force_N": 0.0}
        rows = []
        def log():
            rows.append({"time_s": float(self.data.time),
                         "tool_position_m": self.data.site_xpos[self.model.site("pusher_tip").id].tolist(),
                         "max_block_motion_m": float(np.max(np.linalg.norm(self.data.xpos[block_ids] - initial_blocks, axis=1)))})
        log()
        # Even a zero-distance transit must not bless a disturbed tower as a
        # fresh per-action baseline. All remaining blocks count during transit.
        event = self._monitor_episode("transit")
        self._update_transit_metrics()
        if event is not None:
            return event["reason"], rows
        if self.robot:
            tip = self.data.site_xpos[self.model.site("pusher_tip").id]
            retreat = check.start - tip
            allow_retreat_contact = bool(
                self._context is not None and self._context["action"].target == action.target
                and retreat @ check.direction <= 1e-6
                and np.linalg.norm(retreat - (retreat @ check.direction) * check.direction) < 0.0005)
            for waypoint in check.approach_qpos:
                # Each dense segment is followed to a small error before the
                # next command. No initialization-only IK reaches live qpos.
                while True:
                    try:
                        self.driver.command_joint(self.data, waypoint)
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        self._latch_failure("numerical_failure", "transit", str(exc))
                        log()
                        return "numerical_failure", rows
                    problem = self._step_transit(action.target, allow_target_contact=allow_retreat_contact)
                    if problem:
                        log()
                        return problem, rows
                    error = np.max(np.abs(waypoint - self.data.qpos[self.driver.qpos_indices]))
                    if error < 0.001 and np.max(np.abs(self.data.qvel[self.driver.dof_indices])) < 0.01:
                        log()
                        break
                    if self.data.time - begin >= action.timeout:
                        log()
                        return "transit_timeout", rows
            self.driver.set_action(check.start, check.direction, action.force_limit)
        else:
            offset = float((check.start - self._rail_origin) @ self._rail_direction)
            self.driver.action = action
            self.driver.start_offset = offset
            self.model.actuator_ctrlrange[self.driver.aid] = [-action.force_limit, action.force_limit]
            self.model.actuator_forcerange[self.driver.aid] = [-action.force_limit, action.force_limit]
            reference = float(self.data.qpos[self.driver.qadr] - offset)
            while abs(self.data.qpos[self.driver.qadr] - offset) > 0.0001 or abs(self.data.qvel[self.driver.vadr]) > 0.001:
                next_reference = reference - np.sign(reference) * min(abs(reference), action.speed * self.model.opt.timestep)
                try:
                    self.driver.command(self.data, next_reference, (next_reference - reference) / self.model.opt.timestep)
                except (ValueError, np.linalg.LinAlgError) as exc:
                    self._latch_failure("numerical_failure", "transit", str(exc))
                    log()
                    return "numerical_failure", rows
                reference = next_reference
                problem = self._step_transit(action.target, allow_target_contact=True)
                if problem:
                    log()
                    return problem, rows
                if self.data.time - begin >= action.timeout:
                    log()
                    return "transit_timeout", rows
            log()
        return None, rows

    def execute(self, primitive: Primitive | ActionConfig, *, output: Path | None = None) -> dict:
        self._require_reset()
        if self.status != "ready":
            raise RuntimeError(f"World cannot execute: {self.status}; reset or explicitly restore a valid state")
        if self._busy:
            raise RuntimeError("An action is already running")
        if isinstance(primitive, ActionConfig):
            action, kind, withdraw_after = primitive, "probe" if primitive.probe_only else "push", True
        elif isinstance(primitive, Primitive):
            kind = primitive.kind
            action = primitive.action
            withdraw_after = kind != "probe"
            if action is not None:
                action = replace(action, probe_only=kind == "probe")
        else:
            raise TypeError("execute expects Primitive or ActionConfig")
        if kind == "withdraw":
            if self._context is None:
                raise RuntimeError("No previous primitive to withdraw from")
            action = self._context["action"]
        action.validate()
        if output is not None:
            output = Path(output)
            if output.exists() and any(output.iterdir()):
                raise FileExistsError(f"Experiment artifacts already exist in {output}")
        self._busy = True
        try:
            self.last_experiment = None
            action_baseline = self.data.xpos[self._block_ids].copy()
            self._transit_metrics = {}
            if kind == "withdraw":
                context = self._context
                runner = Experiment.from_world(self, action, context["start"], context["direction"],
                                               withdraw_only=True, reference=context["reference"],
                                               action_baseline=action_baseline)
                transit = []
            else:
                check = self.check_action(action)
                if not check.feasible:
                    result = {"termination_reason": "trajectory_rejected", "termination_phase": "feasibility",
                              "termination_detail": f"{check.stage}: {check.reason}", "action_started": False,
                              "success": False, "time_s": float(self.data.time)}
                    self.history.append(copy.deepcopy(result))
                    if output is not None:
                        output.mkdir(parents=True, exist_ok=True)
                        (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
                    return result
                problem, transit = self._transit(check, action)
                if problem:
                    if not self.failure_events:
                        self._latch_failure("transit_failed", "transit", problem)
                    failure = primary_failure(self.failure_events)
                    self.status = failure["reason"]
                    delta = self.data.xpos[self._block_ids] - action_baseline
                    other = np.array([name != action.target for name in self.scene.block_names])
                    peaks = np.array(self._transit_metrics["block_peak_displacement_m"])
                    result = {"termination_reason": self.status, "termination_phase": "transit",
                              "termination_detail": failure["detail"], "action_started": True, "success": False,
                              "time_s": float(self.data.time), "transit": transit,
                              "failure_events": copy.deepcopy(self.failure_events), "recovery_required": True,
                              "withdrawal_complete": False, "withdrawal_status": "not_started",
                              "fully_removed": False, "primitive": kind,
                              "target_displacement_m": float(delta[self.scene.block_names.index(action.target)] @ check.direction),
                              "peak_contact_force_N": self._transit_metrics["peak_contact_force_N"],
                              "peak_neighbor_displacement_m": float(np.max(peaks[other])) if np.any(other) else 0.0,
                              "episode": self.episode_metrics(), "transit_metrics": copy.deepcopy(self._transit_metrics)}
                    self.history.append(copy.deepcopy(result))
                    if output is not None:
                        output.mkdir(parents=True, exist_ok=True)
                        (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
                    return result
                runner = Experiment.from_world(self, action, check.start, check.direction,
                                               withdraw_after=withdraw_after, action_baseline=action_baseline,
                                               transit_neighbor_peak=max((peak for name, peak in zip(
                                                   self.scene.block_names, self._transit_metrics["block_peak_displacement_m"])
                                                   if name != action.target), default=0.0),
                                               transit_force_peak=self._transit_metrics["peak_contact_force_N"])
            self.last_experiment = runner
            result = runner.run(output=output)
            result["primitive"] = kind
            result["transit"] = transit
            result["transit_metrics"] = copy.deepcopy(self._transit_metrics)
            result["episode"] = self.episode_metrics()
            result["world_generation"] = self._generation
            if result["fully_removed"]:
                self.remaining_blocks.discard(action.target)
            if result["recovery_required"]:
                self.status = result["termination_reason"]
            self._context = {"action": action, "start": runner.start_tip.copy(),
                             "direction": runner.direction.copy(), "reference": runner.reference}
            self.history.append(copy.deepcopy(result))
            if output is not None:
                # The recorder has already saved arrays, plots and provenance.
                (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
            return result
        finally:
            self._busy = False

    def save_state(self) -> WorldState:
        """Capture all MuJoCo integration inputs plus persistent control state."""
        self._require_reset()
        if self._busy:
            raise RuntimeError("Snapshots are supported only between atomic primitives")
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        integration = np.empty(mujoco.mj_stateSize(self.model, spec))
        mujoco.mj_getState(self.model, self.data, integration, spec)
        integration.flags.writeable = False
        return WorldState(self._generation, integration,
                          copy.deepcopy({key: value for key, value in vars(self.driver).items() if key != "model"}),
                          self.model.actuator_ctrlrange.copy(), self.model.actuator_forcerange.copy(),
                          tuple((int(w.number), int(w.lastinfo)) for w in self.data.warning),
                          tuple(sorted(self.remaining_blocks)), tuple(copy.deepcopy(self.history)),
                          copy.deepcopy(self._context), self.status, copy.deepcopy(self.initialization_report),
                          {"reference_positions": self.episode_reference_positions.copy(),
                           "reference_up": self.episode_reference_up.copy(),
                           "reference_time_s": self.episode_reference_time_s,
                           "peak_displacement": self._episode_peak_displacement.copy(),
                           "peak_non_target": self._episode_peak_non_target,
                           "failures": copy.deepcopy(self.failure_events)})

    def restore_state(self, state: WorldState):
        """Explicit counterfactual operation; execute never calls this method."""
        self._require_reset()
        if self._busy:
            raise RuntimeError("Cannot restore during an action")
        if state.generation != self._generation:
            raise ValueError("Snapshot belongs to a different world reset/model")
        self.model.actuator_ctrlrange[:] = state.actuator_ctrlrange
        self.model.actuator_forcerange[:] = state.actuator_forcerange
        for key in list(vars(self.driver)):
            if key != "model":
                delattr(self.driver, key)
        vars(self.driver).update(copy.deepcopy(state.controller))
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        mujoco.mj_setState(self.model, self.data, state.integration_state, spec)
        mujoco.mj_forward(self.model, self.data)
        # Forward refreshes derived poses/contact forces. Restore integration
        # inputs again so solver warm-start/history match the saved continuation.
        mujoco.mj_setState(self.model, self.data, state.integration_state, spec)
        for warning, (number, lastinfo) in zip(self.data.warning, state.warnings):
            warning.number, warning.lastinfo = number, lastinfo
        self.remaining_blocks = set(state.remaining_blocks)
        self.history = list(copy.deepcopy(state.history))
        self._context = copy.deepcopy(state.context)
        self.status = state.status
        self.initialization_report = copy.deepcopy(state.initialization_report)
        self.episode_reference_positions = state.episode_state["reference_positions"].copy()
        self.episode_reference_up = state.episode_state["reference_up"].copy()
        self.episode_reference_time_s = state.episode_state["reference_time_s"]
        self._episode_peak_displacement = state.episode_state["peak_displacement"].copy()
        self._episode_peak_non_target = state.episode_state["peak_non_target"]
        self.failure_events = copy.deepcopy(state.episode_state["failures"])
        self._transit_reference = None
        self._transit_metrics = {}
        self.last_experiment = None


JengaWorld = World
