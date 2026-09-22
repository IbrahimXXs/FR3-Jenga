"""Closed-loop contact experiments. Block state is never edited during a rollout."""
from __future__ import annotations

import csv
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time
from typing import Any
from zipfile import ZipFile, ZIP_DEFLATED

import mujoco
import numpy as np

from .config import ActionConfig, SceneConfig
from .scene import build_scene
from .stability import StabilityGate
from .outcomes import primary_failure


class RailDriver:
    """A finite-stiffness spring/damper commanding a force-bounded motor."""

    def __init__(self, model, action, config):
        self.model, self.action = model, action
        self.stiffness, self.damping = config.rail_stiffness, config.rail_damping
        joint = model.joint("pusher_slide")
        self.qadr, self.vadr = joint.qposadr[0], joint.dofadr[0]
        self.aid = model.actuator("pusher_motor").id
        self.last_effort = 0.0
        self.saturated = False
        self.start_offset = 0.0

    def bind(self, data):
        pass

    def command(self, data, reference_distance, reference_speed=0.0):
        demand = self.stiffness * (self.start_offset + reference_distance - data.qpos[self.qadr])
        demand += self.damping * (reference_speed - data.qvel[self.vadr])
        self.saturated = abs(demand) >= self.action.force_limit
        self.last_effort = float(np.clip(demand, -self.action.force_limit, self.action.force_limit))
        data.ctrl[self.aid] = self.last_effort


class Experiment:
    def __init__(self, scene_config: SceneConfig, action: ActionConfig, robot: bool = False):
        self.scene_config, self.action, self.robot = scene_config, action, robot
        self.scene = build_scene(scene_config, action)
        if robot:
            from .fr3 import attach_fr3
            self.scene, self.driver = attach_fr3(self.scene, action)
        else:
            self.driver = RailDriver(self.scene.model, action, scene_config)
        self.model = self.scene.model
        self.data = mujoco.MjData(self.model)
        self.driver.bind(self.data)
        mujoco.mj_forward(self.model, self.data)
        self._skip_initial_settle = False
        self._prechecked = False
        self._withdraw_after = True
        self._withdraw_only = False
        self._initial_reference = 0.0
        self.initialization_report = None
        self._world = None
        self._initialize_tracking()

    @classmethod
    def from_world(cls, world, action, start, direction, *, withdraw_after=True,
                   withdraw_only=False, reference=0.0, action_baseline=None,
                   transit_neighbor_peak=0.0, transit_force_peak=0.0):
        """An action recorder sharing the live world; never compile or reset it."""
        self = cls.__new__(cls)
        self.scene_config, self.action, self.robot = world.scene_config, action, world.robot
        self.scene = replace(world.scene, target_name=action.target,
                             pusher_start=np.array(start, copy=True), direction=np.array(direction, copy=True))
        self.model, self.data, self.driver = world.model, world.data, world.driver
        self._skip_initial_settle = True
        self._prechecked = True
        self._withdraw_after, self._withdraw_only = withdraw_after, withdraw_only
        self._initial_reference = reference
        self.initialization_report = world.initialization_report
        self._world = world
        self._initialize_tracking(remaining=world.remaining_blocks)
        if action_baseline is not None:
            self.baseline = np.array(action_baseline, copy=True)
        self.peak_neighbor_motion = transit_neighbor_peak
        self.peak_force = transit_force_peak
        if not self.other.any():
            self.exit_boundary = world.initial_exit_boundary(self.direction)
        return self

    def _initialize_tracking(self, remaining=None):
        self.names = list(self.scene.block_names)
        self.bids = np.array([self.model.body(n).id for n in self.names])
        self.gids = np.array([self.model.geom(n + "_geom").id for n in self.names])
        self.target_idx = self.names.index(self.scene.target_name)
        self.other = np.arange(len(self.names)) != self.target_idx
        if remaining is not None:
            self.other &= np.array([name in remaining for name in self.names])
        self.target_gid = int(self.gids[self.target_idx])
        self.pusher_gid = self.model.geom("pusher_geom").id
        self.pusher_gids = set(np.flatnonzero(self.model.geom_bodyid == self.model.body("pusher").id).tolist())
        self.tip_id = self.model.site("pusher_tip").id
        self.direction = np.asarray(self.scene.direction)
        self.start_tip = np.asarray(self.scene.pusher_start)
        self.initial_positions = self.data.xpos[self.bids].copy()
        self.baseline = self.initial_positions.copy()
        self.rows: list[dict[str, Any]] = []
        self.states: list[tuple] = []
        self.events: list[dict] = []
        self.failure_events: list[dict] = []
        self.stage = "initial_settle"
        self.reference = self._initial_reference
        self.contact_position: float | None = None
        self.contact_time: float | None = None
        self.peak_force = 0.0
        self.peak_neighbor_motion = 0.0
        self.peak_effort = 0.0
        self.peak_command_force = 0.0
        self._last_logged = -np.inf
        self._view = None
        self._wall_start = 0.0
        self._sim_start = 0.0
        self._force = np.zeros(3)
        self._target_contact = False
        self._target_neighbor_contact = False
        self._numerical_detail = ""
        self._set_exit_boundary()

    def _latch_failure(self, reason, detail, *, phase=None):
        phase = phase or self.stage
        event = {"reason": reason, "phase": phase, "time_s": float(self.data.time), "detail": detail}
        if not any(e["reason"] == reason and e["phase"] == phase for e in self.failure_events):
            self.failure_events.append(event)
        if self._world is not None:
            self._world._latch_failure(reason, phase, detail)
        return primary_failure(self.failure_events)

    def settle_initial(self):
        """Hold the tool until every block passes a sustained stability gate."""
        gate = StabilityGate(self.model, self.names, self.scene_config)
        self._transition("initial_settle")
        ready = gate.update(self.data)
        reason, detail = None, ""
        while not ready:
            if not gate.report()["finite"]:
                reason, detail = "initialization_rejected", "nonfinite_initial_state"
                break
            if gate.timed_out:
                reason, detail = "initialization_rejected", "unstable_initial_assembly"
                break
            if not self._step():
                reason, detail = "numerical_failure", self._numerical_detail
                break
            delta = self.data.xpos[self.bids] - self.initial_positions
            tilted = self.data.xmat[self.bids, 8] < np.cos(np.deg2rad(25))
            dropped = delta[:, 2] < -np.maximum(0.008, 1.2 * self.model.geom_size[self.gids, 2])
            if np.any(tilted | dropped):
                reason, detail = "initialization_rejected", "collapsed_initial_assembly"
                break
            ready = gate.update(self.data)
        self.initial_settling_motion = float(np.max(np.linalg.norm(
            self.data.xpos[self.bids] - self.initial_positions, axis=1)))
        self.initialization_report = {**gate.report(), "accepted": bool(ready),
                                      "reason": detail or "settled", "termination_reason": reason,
                                      "time_s": float(self.data.time),
                                      "initial_settling_motion_m": self.initial_settling_motion}
        if ready:
            self.baseline = self.data.xpos[self.bids].copy()
            self._set_exit_boundary()
            # Initial settling has its own measurements; it must not inflate
            # disturbance or force attributed to the subsequent action.
            self.peak_neighbor_motion = self.peak_force = self.peak_effort = self.peak_command_force = 0.0
        return reason, detail

    def _set_exit_boundary(self):
        # Freeze a geometric extraction gate after settling; in the single-block
        # fixture the original footprint is the gate. A 2 cm protrusion fails it.
        ids = np.flatnonzero(self.other) if self.other.any() else [self.target_idx]
        extents = self._projected_extents()
        centers = self.data.xpos[self.bids] @ self.direction
        self.exit_boundary = float(max(centers[ids] + extents[ids]))

    def _projected_extents(self):
        rotations = self.data.geom_xmat[self.gids].reshape(-1, 3, 3)
        local_direction = np.einsum("nji,j->ni", rotations, self.direction)
        return np.sum(np.abs(local_direction) * self.model.geom_size[self.gids, :3], axis=1)

    def _contacts(self):
        force = np.zeros(3)
        target_contact = False
        target_neighbor = False
        other_geoms = set(self.gids[self.other].tolist())
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.efc_address < 0:
                continue
            pair = (int(c.geom1), int(c.geom2))
            if self.target_gid in pair and any(g in other_geoms for g in pair):
                target_neighbor = True
            if not self.pusher_gids.intersection(pair):
                continue
            wrench = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            # mj_contactForce is the wrench on geom2; contact frame axes are rows.
            world_force = c.frame.reshape(3, 3).T @ wrench[:3]
            force += world_force if c.geom2 in self.pusher_gids else -world_force
            if self.target_gid in pair and self.pusher_gid in pair and wrench[0] > 1e-5:
                target_contact = True
        self._force, self._target_contact = force, target_contact
        self._target_neighbor_contact = target_neighbor

    def _motion(self):
        delta = self.data.xpos[self.bids] - self.baseline
        neighbor = float(np.max(np.linalg.norm(delta[self.other], axis=1))) if self.other.any() else 0.0
        return delta, neighbor

    def _collapsed(self):
        if not self.other.any():
            return False
        delta, _ = self._motion()
        rotations = self.data.xmat[self.bids].reshape(-1, 3, 3)
        tilt = np.arccos(np.clip(rotations[:, 2, 2], -1, 1))
        half_heights = self.model.geom_size[self.gids, 2]
        fallen = delta[:, 2] < -np.maximum(0.008, 1.2 * half_heights)
        return bool(np.any((fallen | (tilt > np.deg2rad(25)))[self.other]))

    def _disturbed(self):
        delta, _ = self._motion()
        return bool(self.other.any() and np.any(np.linalg.norm(delta[self.other, :2], axis=1) > 0.025))

    def _removed(self):
        center = self.data.xpos[self.bids[self.target_idx]] @ self.direction
        trailing = center - self._projected_extents()[self.target_idx]
        return bool(trailing > self.exit_boundary + 0.002 and not self._target_neighbor_contact)

    def _transition(self, stage, detail=""):
        self.stage = stage
        self.events.append({"time_s": float(self.data.time), "stage": stage, "detail": detail})
        self._record(force=True)

    def _record(self, force=False):
        if not force and self.data.time - self._last_logged < 0.01 - 1e-9:
            return
        tip = self.data.site_xpos[self.tip_id]
        delta, neighbor = self._motion()
        target = self.data.xpos[self.bids[self.target_idx]]
        row = {
            "time_s": float(self.data.time), "stage": self.stage,
            "reference_travel_m": self.reference,
            "tool_travel_m": float((tip - self.start_tip) @ self.direction),
            "target_displacement_m": float(delta[self.target_idx] @ self.direction),
            "resisting_force_N": float(max(0, -self._force @ self.direction)),
            "contact_force_norm_N": float(np.linalg.norm(self._force)),
            "actuator_effort_N": self.driver.last_effort,
            "command_force_norm_N": float(np.linalg.norm(getattr(self.driver, "last_cartesian_force", [self.driver.last_effort]))),
            "actuator_saturated": int(self.driver.saturated),
            "target_contact": int(self._target_contact),
            "neighbor_max_displacement_m": neighbor,
        }
        for axis, value in zip("xyz", tip):
            row[f"tool_{axis}_m"] = float(value)
        for axis, value in zip("xyz", target):
            row[f"target_{axis}_m"] = float(value)
        for axis, value in zip("xyz", self._force):
            row[f"tool_contact_force_{axis}_N"] = float(value)
        for i, name in enumerate(self.names):
            for axis, value in zip("xyz", delta[i]):
                row[f"{name}_d{axis}_m"] = float(value)
        if self._world is not None:
            episode_delta = self.data.xpos[self.bids] - self._world.episode_reference_positions
            row["episode_neighbor_max_displacement_m"] = float(np.max(np.linalg.norm(episode_delta[self.other], axis=1))) if self.other.any() else 0.0
            for i, name in enumerate(self.names):
                for axis, value in zip("xyz", episode_delta[i]):
                    row[f"{name}_episode_d{axis}_m"] = float(value)
        self.rows.append(row)
        self.states.append((float(self.data.time), self.data.qpos.copy(), self.data.qvel.copy(),
                            self.data.xpos[self.bids].copy(), self.data.xquat[self.bids].copy(),
                            self.data.ctrl.copy()))
        self._last_logged = self.data.time

    def _step(self, speed=0.0):
        previous_time = self.data.time
        try:
            self.driver.command(self.data, self.reference, speed)
            mujoco.mj_step(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
        except (mujoco.FatalError, ValueError, np.linalg.LinAlgError) as exc:
            self._numerical_detail = str(exc)
            self._latch_failure("numerical_failure", self._numerical_detail)
            return False
        if (not np.all(np.isfinite(self.data.qpos)) or not np.all(np.isfinite(self.data.qvel))
                or not np.all(np.isfinite(self.data.qacc)) or self.data.time <= previous_time
                or any(w.number for w in self.data.warning)):
            warnings = {mujoco.mjtWarning(i).name: int(w.number)
                        for i, w in enumerate(self.data.warning) if w.number}
            self._numerical_detail = f"Nonfinite state, reset simulation clock, or MuJoCo warning: {warnings}"
            self._latch_failure("numerical_failure", self._numerical_detail)
            return False
        self._contacts()
        _, neighbor = self._motion()
        self.peak_force = max(self.peak_force, float(np.linalg.norm(self._force)))
        self.peak_neighbor_motion = max(self.peak_neighbor_motion, neighbor)
        self.peak_effort = max(self.peak_effort, abs(self.driver.last_effort))
        self.peak_command_force = max(self.peak_command_force, float(np.linalg.norm(
            getattr(self.driver, "last_cartesian_force", [self.driver.last_effort]))))
        if self._world is not None:
            event = self._world._monitor_episode(self.stage, exclude_target=self.action.target)
            if event is not None:
                self._latch_failure(event["reason"], event["detail"])
        self._record()
        if self._view is not None:
            if not self._view.is_running():
                self._view = None
            elif self.data.time - getattr(self, "_last_sync", -1) >= 1 / 30:
                self._view.sync()
                self._last_sync = self.data.time
                delay = self._wall_start + self.data.time - self._sim_start - time.monotonic()
                if delay > 0:
                    time.sleep(min(delay, 0.05))
        return True

    def run(self, output: Path | None = None, viewer: bool = False):
        if self.rows:
            raise RuntimeError("Create a new Experiment for each repeat.")
        if output is not None:
            output = Path(output)
            output.mkdir(parents=True, exist_ok=True)
            if any((output / name).exists() for name in ("summary.json", "trace.csv", "states.npz")):
                raise FileExistsError(f"Experiment artifacts already exist in {output}")
        if viewer:
            import mujoco.viewer
            with mujoco.viewer.launch_passive(self.model, self.data) as view:
                self._view = view
                view.cam.lookat[:] = self.model.stat.center if self.robot else self.initial_positions.mean(axis=0)
                view.cam.distance = 2.0 if self.robot else 0.65
                view.cam.azimuth, view.cam.elevation = 135, -25
                return self._run(output)
        return self._run(output)

    def _run(self, output):
        a, dt = self.action, self.model.opt.timestep
        self._wall_start, self._sim_start = time.monotonic(), self.data.time
        reason, detail = None, ""
        if not self._skip_initial_settle:
            reason, detail = self.settle_initial()
        else:
            self.initial_settling_motion = self.initialization_report["initial_settling_motion_m"]
        if reason is None and self.robot and not self._prechecked:
            from .feasibility import check_trajectory
            check = check_trajectory(self.scene, self.data, self.driver, a)
            if not check.feasible:
                reason, detail = "trajectory_rejected", f"{check.stage}: {check.reason}"
        action_started = reason is None
        active_start = self.data.time
        force_duration = 0.0
        bound_since = None
        probe_end = None
        if self._withdraw_only and reason is None:
            reason, detail = "withdrawal_complete", "Explicit withdrawal primitive"
        elif reason is None:
            self._transition("approach")
        while reason is None:
            if self.data.time - active_start >= a.timeout:
                reason, detail = "timeout", "Approach/probe/push time budget exhausted"
                break
            bound = a.approach_gap + 0.01 if self.contact_position is None else self.contact_position + a.max_travel
            if self.stage == "probe":
                bound = min(bound, probe_end)
            previous = self.reference
            self.reference = min(bound, self.reference + a.speed * dt)
            commanded_speed = (self.reference - previous) / dt
            if not self._step(commanded_speed):
                reason, detail = "numerical_failure", self._numerical_detail
                break
            if self.failure_events:
                failure = primary_failure(self.failure_events)
                reason, detail = failure["reason"], failure["detail"]
                break
            if self.robot:
                from .feasibility import unexpected_collisions
                collisions = unexpected_collisions(self.model, self.data, a.target, allow_target_contact=True)
                if collisions:
                    reason, detail = "collision_abort", "; ".join(collisions)
                    self._latch_failure(reason, detail)
                    break
            if self._collapsed():
                reason, detail = "collapse", "Non-target block exceeded drop or tilt threshold"
                self._latch_failure(reason, detail)
                break
            if self._disturbed():
                reason, detail = "disturbance_abort", "Non-target horizontal motion exceeded 25 mm"
                self._latch_failure(reason, detail)
                break
            tool_position = float((self.data.site_xpos[self.tip_id] - self.start_tip) @ self.direction)
            if self.stage == "approach" and self._target_contact:
                self.contact_position, self.contact_time = tool_position, float(self.data.time)
                self.reference = tool_position
                probe_end = tool_position + min(a.probe_travel, a.max_travel)
                self._transition("probe", "Physical pusher/target contact detected")
                bound_since = None
            resisting = max(0.0, -float(self._force @ self.direction))
            # Saturation plus near-stall detects a block whose breakaway load is
            # above the motor cap, even if measured force never reaches that cap.
            stalled = (self.driver.saturated and np.linalg.norm(self._force) > 1e-5
                       and tool_position < self.reference - 0.0001)
            limited = (resisting >= a.force_limit * 0.98) or stalled
            force_duration = force_duration + dt if limited else 0.0
            if force_duration >= 0.05:
                reason, detail = "force_limited_abort", "Force threshold or sustained actuator saturation (50 ms)"
                break
            if self.stage in ("probe", "push") and not a.probe_only and self._removed():
                reason, detail = "successful_removal", "Target fully cleared the settled tower footprint"
                break
            if self.reference >= bound - 1e-10:
                bound_since = self.data.time if bound_since is None else bound_since
                if self.data.time - bound_since >= 0.25:
                    if self.stage == "approach":
                        reason, detail = "no_contact", "Approach search travel exhausted without target contact"
                    elif self.stage == "probe" and a.probe_only:
                        reason, detail = "probe_complete", "Bounded probe completed; no removal claimed"
                    elif self.stage == "probe" and a.max_travel > a.probe_travel:
                        self._transition("push")
                        bound_since = None
                    else:
                        reason, detail = "travel_limit", "Push travel exhausted before full geometric clearance"
                    if reason is not None:
                        break
            else:
                bound_since = None

        action_reason = reason if action_started else None
        withdrawal_complete = False
        withdrawal_status = "not_requested" if not self._withdraw_after else "not_started"
        settle_completed = False
        if action_started and reason != "numerical_failure" and self._withdraw_after:
            withdrawal_status = "incomplete"
            self._transition("withdraw", reason)
            withdraw_start = self.data.time
            withdraw_budget = max(2.0, abs(self.reference) / a.speed + 2.0)
            while self.data.time - withdraw_start < withdraw_budget:
                previous = self.reference
                self.reference = max(0.0, self.reference - a.speed * dt)
                if not self._step((self.reference - previous) / dt):
                    reason, detail = "numerical_failure", self._numerical_detail
                    withdrawal_status = "numerical_failure"
                    break
                if self._collapsed():
                    reason, detail = "collapse", "Tower collapsed during withdrawal"
                    self._latch_failure(reason, detail)
                elif self.robot:
                    from .feasibility import unexpected_collisions
                    collisions = unexpected_collisions(self.model, self.data, a.target, allow_target_contact=True)
                    if collisions:
                        reason, detail = "collision_abort", "Withdrawal: " + "; ".join(collisions)
                        self._latch_failure(reason, detail)
                if self._disturbed():
                    self._latch_failure("disturbance_abort", "Non-target horizontal motion exceeded 25 mm during withdrawal")
                tool_position = float((self.data.site_xpos[self.tip_id] - self.start_tip) @ self.direction)
                if self.reference <= 0 and abs(tool_position) < 0.0005:
                    withdrawal_complete = True
                    withdrawal_status = "complete"
                    break
            if not withdrawal_complete and withdrawal_status != "numerical_failure":
                withdrawal_status = "timed_out"
                self._latch_failure("withdrawal_timeout", "Withdrawal failed to return to starting position")
            failure = primary_failure(self.failure_events)
            if failure is not None:
                reason, detail = failure["reason"], failure["detail"]
        if action_started and reason != "numerical_failure" and self._withdraw_after:
            self._transition("settle")
            settle_start = self.data.time
            while self.data.time - settle_start < a.settle_time - dt / 2:
                if not self._step():
                    reason, detail = "numerical_failure", self._numerical_detail
                    break
                if self._collapsed():
                    reason, detail = "collapse", "Tower collapsed during post-action settling"
                    self._latch_failure(reason, detail)
                if self._disturbed():
                    reason, detail = "disturbance_abort", "Non-target horizontal motion exceeded 25 mm during settling"
                    self._latch_failure(reason, detail)
                if self.robot:
                    from .feasibility import unexpected_collisions
                    collisions = unexpected_collisions(self.model, self.data, a.target, allow_target_contact=True)
                    if collisions:
                        self._latch_failure("collision_abort", "Settling: " + "; ".join(collisions))
            settle_completed = reason != "numerical_failure"
        velocities = []
        for name in self.names:
            body = self.model.body(name)
            adr = self.model.jnt_dofadr[body.jntadr[0]]
            velocities.append(self.data.qvel[adr:adr + 6].copy())
        velocities = np.asarray(velocities)
        settled = bool(np.max(np.linalg.norm(velocities[:, :3], axis=1)) < 0.01
                       and np.max(np.linalg.norm(velocities[:, 3:], axis=1)) < 0.2)
        removed = self._removed() if reason != "numerical_failure" else False
        if reason == "successful_removal" and not removed:
            reason, detail = "travel_limit", "Target failed final clearance check after withdrawal and settling"
        if reason == "successful_removal" and not settled:
            reason, detail = "timeout", "Blocks did not settle within the post-action interval"
        failure = primary_failure(self.failure_events)
        if failure is not None:
            reason, detail = failure["reason"], failure["detail"]
        self._transition("done", reason)
        delta, neighbor = self._motion()
        result = {
            "termination_reason": reason, "termination_detail": detail,
            "action_termination_reason": action_reason,
            "action_started": action_started,
            "failure_events": self.failure_events,
            "recovery_required": bool(self.failure_events),
            "termination_phase": ("initialization" if failure["phase"] == "initial_settle" else failure["phase"]) if failure is not None else (
                "action" if action_started else "initialization" if reason != "trajectory_rejected" else "feasibility"),
            "initialization": self.initialization_report,
            "success": reason == "successful_removal", "fully_removed": removed,
            "settled": settled, "settling_completed": settle_completed,
            "withdrawal_complete": withdrawal_complete,
            "withdrawal_status": withdrawal_status,
            "simulation_time_s": float(self.data.time),
            "wall_time_s": time.monotonic() - self._wall_start,
            "contact_time_s": self.contact_time,
            "target_displacement_m": float(delta[self.target_idx] @ self.direction),
            "peak_contact_force_N": self.peak_force,
            "peak_actuator_effort_N": self.peak_effort,
            "peak_command_force_norm_N": self.peak_command_force,
            "peak_neighbor_displacement_m": self.peak_neighbor_motion,
            "final_neighbor_displacement_m": neighbor,
            "initial_settling_motion_m": self.initial_settling_motion,
            "exit_boundary_projection_m": self.exit_boundary,
            "events": self.events, "samples": len(self.rows),
            "scene_config": asdict(self.scene_config), "action": asdict(a), "robot": self.robot,
        }
        if output is not None:
            self._save(Path(output), result)
        return result

    def _save(self, output, result):
        def encode(value):
            if isinstance(value, (np.ndarray,)):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            if isinstance(value, Path):
                return str(value)
            raise TypeError(type(value).__name__)
        (output / "summary.json").write_text(json.dumps(result, indent=2, default=encode) + "\n")
        with (output / "trace.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        np.savez_compressed(output / "states.npz", time_s=np.array([s[0] for s in self.states]),
                            qpos=np.array([s[1] for s in self.states]),
                            qvel=np.array([s[2] for s in self.states]),
                            block_position=np.array([s[3] for s in self.states]),
                            block_quaternion_wxyz=np.array([s[4] for s in self.states]),
                            actuator_ctrl=np.array([s[5] for s in self.states]),
                            block_names=np.array(self.names))
        (output / "scene.xml").write_text(self.scene.xml)
        repo = Path(__file__).resolve().parents[2] / "vendor/mujoco_menagerie"
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
        project_root = Path(__file__).resolve().parents[2]
        source_files = sorted((project_root / "src/fr_jenga").glob("*.py"))
        source_files += [project_root / name for name in ("pyproject.toml", "requirements-lock.txt", "vendor-revisions.json")]
        hashes = {}
        with ZipFile(output / "source.zip", "w", compression=ZIP_DEFLATED) as snapshot:
            for path in source_files:
                if path.exists():
                    content = path.read_bytes()
                    relative = str(path.relative_to(project_root))
                    hashes[relative] = hashlib.sha256(content).hexdigest()
                    snapshot.writestr(relative, content)
        metadata = {"units": {"length": "m", "mass": "kg", "time": "s", "force": "N"},
                    "mujoco": mujoco.__version__, "numpy": np.__version__,
                    "python": platform.python_version(), "platform": platform.platform(),
                    "menagerie_commit": commit, "scene": self.scene.metadata,
                    "source_sha256": hashes,
                    "force_definition": "World-frame sum of contact forces on physical pusher and attached fixture; resisting = max(0,-F dot push_axis). Not a calibrated wrist wrench.",
                    "trace_sampling_s": 0.01, "peak_sampling_s": float(self.model.opt.timestep),
                    "rail_controller": {"stiffness_N_per_m": self.scene_config.rail_stiffness,
                                        "damping_N_s_per_m": self.scene_config.rail_damping},
                    "force_abort_dwell_s": 0.05, "reference_bound_dwell_s": 0.25,
                    "removal_clearance_m": 0.002, "initialization": self.initialization_report,
                    "collapse_definition": "Any non-target block: drop > max(8 mm, 0.6 height) or tilt >25 deg relative to settled baseline.",
                    "disturbance_abort_definition": "Non-target horizontal translation >25 mm; recorded separately from collapse.",
                    "settled_definition": "All blocks' final linear speed <0.01 m/s and angular speed <0.2 rad/s."}
        (output / "metadata.json").write_text(json.dumps(metadata, indent=2, default=encode) + "\n")
        from .plotting import plot_trace
        plot_trace(output / "trace.csv", output / "trace.png")


def run_experiment(scene_config: SceneConfig, action: ActionConfig,
                   output: Path | None = None, robot: bool = False, viewer: bool = False):
    return Experiment(scene_config, action, robot=robot).run(output=output, viewer=viewer)
