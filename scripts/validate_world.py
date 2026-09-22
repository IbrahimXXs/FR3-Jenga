#!/usr/bin/env python3
"""Save numerical evidence for fixed mounting, pair friction and live episodes."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import platform
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from fr_jenga.config import ActionConfig, SceneConfig
from fr_jenga.experiment import Experiment
from fr_jenga.fr3 import attach_fr3
from fr_jenga.scene import build_scene
from fr_jenga.world import Primitive, World


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def _write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, default=_json, allow_nan=False) + "\n")


def _contact_kind(model, contact):
    names = {model.geom(int(gid)).name for gid in (contact.geom1, contact.geom2)}
    if not any(name.startswith("block_") for name in names):
        return None
    if "pusher_geom" in names or "fr3_tool_bracket" in names:
        return "block_tool"
    if names & {"table", "floor"}:
        return "block_table"
    if all(name.startswith("block_") for name in names):
        return "block_block"
    return None


def friction_readback(checks: dict) -> dict:
    config = SceneConfig(scene="stack", layers=2, contact_dimension=6,
                         block_block_friction=(0.41, 0.002, 0.00007),
                         block_table_friction=(0.09, 0.003, 0.00008),
                         block_tool_friction=(0.13, 0.004, 0.00009))
    action = ActionConfig()
    scene = build_scene(config, action)
    model, data = scene.model, mujoco.MjData(scene.model)
    for _ in range(250):
        mujoco.mj_step(model, data)
    # Fixture positioning before observation establishes tool contact. This
    # is an isolated coefficient readback, not an executed robot primitive.
    data.qpos[model.joint("pusher_slide").qposadr[0]] = action.approach_gap + 0.0001
    mujoco.mj_forward(model, data)
    result = {}
    for kind, configured in config.effective_friction.items():
        contacts = [contact for contact in data.contact if _contact_kind(model, contact) == kind]
        sliding, torsional, rolling = configured
        expected = [sliding, sliding, torsional, rolling, rolling]
        checks[f"{kind}_effective_coefficients"] = bool(contacts) and all(
            np.allclose(contact.friction, expected, atol=1e-12, rtol=0)
            and contact.dim == config.contact_dimension
            and np.allclose(contact.solref, config.contact_solref)
            and np.allclose(contact.solimp[:3], config.contact_solimp)
            for contact in contacts
        )
        result[kind] = {"configured": configured, "observed": contacts[0].friction.copy() if contacts else [],
                        "contact_count": len(contacts), "dimension": config.contact_dimension}
    return result


def friction_motion(kind: str, coefficient: float) -> float:
    """Calibration fixture: a constant tangential load above/below mu*N."""
    tool = kind == "block_tool"
    config = SceneConfig(scene="stack" if kind == "block_block" else "single", layers=2,
                         block_table_friction=(0.00001, 0.00001, 0.00001) if tool else (0.9, 0.005, 0.0001))
    config = replace(config, **{f"{kind}_friction": (coefficient, 0.001 if tool else 0.005, 0.0001)})
    target = "block_01_1" if kind == "block_block" else "block_00_1"
    scene = build_scene(config, ActionConfig(target=target, side="-y" if kind == "block_block" else "-x"))
    model = scene.model
    if tool:
        # Lock the tool fixture and block rotation to isolate tangential slip
        # from shaft actuation and yaw. Production blocks keep free joints.
        root = ET.fromstring(scene.xml)
        pusher = root.find("worldbody/body[@name='pusher']")
        pusher.remove(pusher.find("joint"))
        block = root.find("worldbody/body[@name='block_00_1']")
        block.remove(block.find("freejoint"))
        for axis in ("1 0 0", "0 1 0", "0 0 1"):
            ET.SubElement(block, "joint", type="slide", axis=axis)
        root.remove(root.find("actuator"))
        root.remove(root.find("sensor"))
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    body_id = model.body(target).id
    if tool:
        data.xfrc_applied[body_id, 0] = -0.2
    for _ in range(200 if tool else 300):
        mujoco.mj_step(model, data)
    baseline = data.body(target).xpos.copy()
    data.xfrc_applied[body_id, 1] = 0.03
    for _ in range(80 if tool else 120):
        mujoco.mj_step(model, data)
    if any(data.warning.number) or not np.all(np.isfinite(data.qpos)):
        raise RuntimeError(f"Numerical failure in {kind} friction fixture")
    return float(data.body(target).xpos[1] - baseline[1])


def settling_validation(output: Path, checks: dict) -> dict:
    results = {}
    cases = [(name, SceneConfig(scene=name)) for name in ("single", "stack", "tower")]
    cases.append(("variable_stack", SceneConfig(scene="stack", seed=17,
                 dimension_std=(0.00002, 0.00002, 0.00001), mass_std=0.0001,
                 spacing_std=0.00001, position_std=(0.00001, 0.00001, 0), yaw_std=0.0001)))
    for name, config in cases:
        print(f"Initial stability: {name}", flush=True)
        world = World(config, robot=False)
        report = world.initialization_report
        results[name] = {"status": world.status, "gate": report,
                         "scene_config": asdict(config), "warnings": world.data.warning.number.tolist(),
                         "action_count": len(world.history)}
        checks[f"{name}_initial_numerics"] = not any(world.data.warning.number)
        if name == "variable_stack":
            checks["moving_assembly_rejected_before_action"] = (
                world.status == "initialization_rejected" and not report["accepted"]
                and not world.history and not world.valid_candidates()
            )
        else:
            checks[f"{name}_initial_gate_passed"] = world.status == "ready" and report["accepted"]
            checks[f"{name}_sustained_window"] = report["stable_window_s"] + 1e-12 >= config.initial_settle_window
    _write(output / "initialization.json", results)
    return results


def snapshot_validation(output: Path, checks: dict) -> dict:
    print("Counterfactual snapshot replay", flush=True)
    world = World(SceneConfig(), robot=False)
    before = world.save_state()
    primitive = Primitive("probe", ActionConfig())
    first = world.execute(primitive, output=output / "snapshot_probe_first")
    first_end = world.save_state()
    fields = ("time_s", "tool_travel_m", "target_displacement_m", "contact_force_norm_N")
    first_trace = np.array([[row[key] for key in fields] for row in world.last_experiment.rows])
    world.restore_state(before)
    checks["snapshot_restores_integration_inputs"] = np.array_equal(world.save_state().integration_state, before.integration_state)
    second = world.execute(primitive, output=output / "snapshot_probe_replayed")
    second_end = world.save_state()
    second_trace = np.array([[row[key] for key in fields] for row in world.last_experiment.rows])
    trace_difference = float(np.max(np.abs(first_trace - second_trace))) if first_trace.shape == second_trace.shape else None
    state_difference = float(np.max(np.abs(first_end.integration_state - second_end.integration_state)))
    checks["counterfactual_same_force_motion"] = trace_difference is not None and trace_difference < 1e-12
    checks["counterfactual_same_integration_state"] = state_difference < 1e-12
    checks["counterfactual_probe_completes"] = first["termination_reason"] == second["termination_reason"] == "probe_complete"
    np.savez_compressed(output / "snapshot_comparison.npz", before=before.integration_state,
                        first_end=first_end.integration_state, replay_end=second_end.integration_state,
                        first_trace=first_trace, replay_trace=second_trace, trace_columns=np.array(fields))
    # Continue from the executed post-probe state; withdrawal itself is never
    # accompanied by restore. The first withdrawal trace records that baseline.
    post_probe = world.observe()
    withdrew = world.execute(Primitive("withdraw"), output=output / "snapshot_live_withdrawal")
    after_withdrawal = world.observe()
    target = "block_00_1"
    retained_displacement = float(after_withdrawal["block_poses"][target]["position_m"][0])
    checks["withdraw_preserves_probe_effect"] = retained_displacement > 0.0005
    checks["withdraw_continues_simulation_time"] = after_withdrawal["time_s"] > post_probe["time_s"]
    checks["snapshot_withdrawal_completes"] = withdrew["termination_reason"] == "withdrawal_complete"
    return {"trace_max_absolute_difference": trace_difference,
            "integration_max_absolute_difference": state_difference,
            "integration_spec": "mjSTATE_INTEGRATION", "state_vector_size": len(before.integration_state),
            "first_probe": first["termination_reason"], "replayed_probe": second["termination_reason"],
            "post_probe_time_s": post_probe["time_s"], "post_withdrawal_time_s": after_withdrawal["time_s"],
            "post_withdrawal_target_displacement_m": retained_displacement,
            "snapshot_note": "Arrays are comparison evidence; WorldState additionally carries controller, limits, warnings and episode bookkeeping."}


def robot_validation(output: Path, checks: dict) -> dict:
    print("Fixed mounting across actions and faces", flush=True)
    config = SceneConfig(scene="stack")
    poses = []
    for action in (ActionConfig(), ActionConfig(side="+x"), ActionConfig(target="block_00_0"),
                   ActionConfig(target="block_01_2", side="+y")):
        scene, _ = attach_fr3(build_scene(config, action), action)
        poses.append({"target": action.target, "side": action.side,
                      "position_m": scene.model.body("base").pos.copy(),
                      "quaternion_wxyz": scene.model.body("base").quat.copy()})
    checks["base_pose_independent_of_action"] = all(
        np.array_equal(pose["position_m"], poses[0]["position_m"])
        and np.array_equal(pose["quaternion_wxyz"], poses[0]["quaternion_wxyz"])
        for pose in poses
    )
    world = World(config, robot=True)
    model, data = world.model, world.data
    initial = world.observe()
    state_before_check = world.save_state()
    approaches = []
    for action in (ActionConfig(target="block_00_0", probe_only=True),
                   ActionConfig(probe_only=True), ActionConfig(side="+x", probe_only=True)):
        check = world.check_action(action)
        approaches.append({"target": action.target, "side": action.side, "feasible": check.feasible,
                           "stage": check.stage, "reason": check.reason})
    checks["fixed_mount_adjacent_targets_reachable"] = approaches[0]["feasible"] and approaches[1]["feasible"]
    checks["fixed_mount_opposite_face_rejected"] = not approaches[2]["feasible"]
    candidates = world.valid_candidates(ActionConfig(probe_only=True), targets=["block_00_0", "block_00_1"])
    checks["candidate_filter_preserves_physics"] = np.array_equal(world.save_state().integration_state, state_before_check.integration_state)
    rejected = world.execute(Primitive("probe", ActionConfig(side="+x")), output=output / "fr3_opposite_face")
    checks["rejected_action_preserves_physics"] = np.array_equal(world.save_state().integration_state, state_before_check.integration_state)
    checks["unreachable_is_not_executed"] = rejected["termination_reason"] == "trajectory_rejected" and not rejected["action_started"]

    print("Live FR3 probe, withdrawal and changed target", flush=True)
    first = world.execute(Primitive("probe", ActionConfig(target="block_00_0")), output=output / "fr3_live_first_probe")
    post_probe = world.observe()
    withdrew = world.execute(Primitive("withdraw"), output=output / "fr3_live_withdrawal")
    post_withdrawal = world.observe()
    second = world.execute(Primitive("probe", ActionConfig(target="block_00_1")), output=output / "fr3_live_second_probe")
    final = world.observe()
    target = "block_00_0"
    retained = float(final["block_poses"][target]["position_m"][0] - initial["block_poses"][target]["position_m"][0])
    checks["live_fr3_probes_complete"] = first["termination_reason"] == second["termination_reason"] == "probe_complete"
    checks["live_fr3_withdrawal_complete"] = withdrew["termination_reason"] == "withdrawal_complete"
    checks["live_fr3_probe_effect_survives_retarget"] = retained > 0.0005
    checks["live_fr3_preserves_model_and_data"] = world.model is model and world.data is data
    checks["live_fr3_time_is_continuous"] = (
        initial["time_s"] < post_probe["time_s"] < post_withdrawal["time_s"] < final["time_s"]
        and second.get("transit", [{}])[0].get("time_s") == post_withdrawal["time_s"]
    )
    checks["live_fr3_numerics"] = not any(world.data.warning.number) and bool(np.all(np.isfinite(world.data.qpos)))
    checks["live_fr3_mount_unchanged"] = np.array_equal(world.model.body("base").pos, poses[0]["position_m"])
    return {"base_poses": poses, "approach_checks": approaches,
            "valid_candidates": [asdict(candidate) for candidate in candidates],
            "live_outcomes": [first["termination_reason"], withdrew["termination_reason"], second["termination_reason"]],
            "live_times_s": [initial["time_s"], post_probe["time_s"], post_withdrawal["time_s"], final["time_s"]],
            "first_target_displacement_after_retarget_m": retained,
            "warnings": world.data.warning.number.tolist(),
            "limitation": "Sampled collision/IK filter uses current block poses; it does not predict post-contact block motion or certify continuous collision freedom."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/world-validation"))
    parser.add_argument("--skip-fr3", action="store_true", help="Only friction, stability, and rail snapshot checks")
    args = parser.parse_args()
    output = args.output
    if output.exists() and any(output.iterdir()):
        parser.error(f"Output must be empty to preserve previous evidence: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    checks = {}
    readback = friction_readback(checks)
    sensitivity = {}
    for kind in ("block_block", "block_table", "block_tool"):
        low, high = friction_motion(kind, 0.05), friction_motion(kind, 0.7)
        checks[f"{kind}_physical_sensitivity"] = low > (0.001 if kind == "block_tool" else 0.005) and abs(high) < 0.0001
        sensitivity[kind] = {"mu_0.05_displacement_m": low, "mu_0.7_displacement_m": high,
                             "tangential_force_N": 0.03,
                             "fixture": "rotation-constrained block against static tool, normal force .2 N" if kind == "block_tool" else "free rigid block on physical support"}
    initialization = settling_validation(output, checks)
    snapshots = snapshot_validation(output, checks)
    robot = None if args.skip_fr3 else robot_validation(output, checks)
    root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__), *sorted((root / "src/fr_jenga").glob("*.py"))]
    report = {"passed": all(checks.values()), "checks": checks,
              "scope": "Numerical simulator evidence; nominal friction is not calibrated against real blocks.",
              "versions": {"mujoco": mujoco.__version__, "numpy": np.__version__, "python": platform.python_version()},
              "source_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
              "wall_time_s": time.monotonic() - started,
              "effective_friction": readback, "physical_friction_sensitivity": sensitivity,
              "initialization": initialization, "snapshots": snapshots, "fixed_robot_and_live_episode": robot}
    _write(output / "report.json", report)
    lines = ["# Persistent-world numerical validation", "",
             f"Result: **{'PASS' if report['passed'] else 'FAIL'}** ({sum(checks.values())}/{len(checks)} checks).", "", report["scope"], "",
             "## Effective contact parameters", "",
             "All readbacks use actual `data.contact` and verify friction, dimension, solref and solimp.", "",
             "| Pair | Configured sliding/torsional/rolling | Observed five friction coefficients |", "| --- | --- | --- |"]
    for kind, record in readback.items():
        lines.append(f"| {kind} | `{record['configured']}` | `{np.asarray(record['observed']).tolist()}` |")
    lines.extend(["", "| Physical fixture | Displacement at μ=0.05 (mm) | At μ=0.7 (mm) |", "| --- | ---: | ---: |"])
    for kind, record in sensitivity.items():
        lines.append(f"| {kind} | {record['mu_0.05_displacement_m'] * 1000:.6f} | {record['mu_0.7_displacement_m'] * 1000:.6f} |")
    lines.extend(["", "Tool sensitivity uses a stationary tool and a block constrained against rotation to isolate sliding friction. Coefficients are nominal.",
                  "", "## Initial stability gate", "", "| Assembly | Status | Settling time (s) | Accepted stable window (s) | Warnings |", "| --- | --- | ---: | ---: | ---: |"])
    for name, record in initialization.items():
        gate = record["gate"]
        lines.append(f"| {name} | {record['status']} | {gate['elapsed_s']:.3f} | {gate['stable_window_s']:.3f} | {sum(record['warnings'])} |")
    lines.extend(["", "The variable stack has seeded 10–20 μm dimension/assembly variation. Rejection records continued settling without executing a probe.",
                  "", "## Snapshot and live continuation", "",
                  f"Counterfactual force/motion trace maximum difference: `{snapshots['trace_max_absolute_difference']}`.",
                  f"Integration-state maximum difference: `{snapshots['integration_max_absolute_difference']}`.",
                  f"Withdrawal preserves `{snapshots['post_withdrawal_target_displacement_m'] * 1000:.6f}` mm of probe displacement.", ""])
    if robot is not None:
        lines.extend(["## Fixed FR3 and changed targets", "",
                      "| Selected target | Side | Fixed base position (m) | Fixed base quaternion |", "| --- | --- | --- | --- |"])
        for record in robot["base_poses"]:
            lines.append(f"| {record['target']} | {record['side']} | `{record['position_m'].tolist()}` | `{record['quaternion_wxyz'].tolist()}` |")
        lines.extend(["", "| Candidate | Side | Feasible | Reason |", "| --- | --- | --- | --- |"])
        for record in robot["approach_checks"]:
            lines.append(f"| {record['target']} | {record['side']} | {record['feasible']} | {record['stage']}: {record['reason']} |")
        lines.extend(["", f"Live sequence: {' → '.join(robot['live_outcomes'])}.",
                      f"The first target retains `{robot['first_target_displacement_after_retarget_m'] * 1000:.6f}` mm displacement after probing a second target, with no reset/restore in this episode.",
                      "", robot["limitation"], ""])
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        lines.extend(["Failed checks: " + ", ".join(f"`{name}`" for name in failed) + ".", ""])
    lines.extend(["`report.json` includes every check, exact settings, package versions, and source hashes. Action subdirectories include physical traces and source snapshots; `snapshot_comparison.npz` contains comparison vectors, not a portable WorldState.", ""])
    (output / "report.md").write_text("\n".join(lines))
    print(f"Report: {output / 'report.md'}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
