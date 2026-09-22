#!/usr/bin/env python3
"""Run and save the nominal contact regressions; not a real-world calibration."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys
import time

import mujoco
import numpy as np

from fr_jenga.config import ActionConfig, SceneConfig
from fr_jenga.experiment import Experiment
from fr_jenga.scene import build_scene


def trace_metrics(experiment: Experiment, summary: dict) -> dict:
    times = np.array([row["time_s"] for row in experiment.rows])
    forces = np.array([row["resisting_force_N"] for row in experiment.rows])
    return {
        "termination_reason": summary["termination_reason"],
        "target_displacement_m": summary["target_displacement_m"],
        "peak_contact_force_N": summary["peak_contact_force_N"],
        "sampled_resisting_impulse_Ns": float(np.sum(0.5 * (forces[1:] + forces[:-1]) * np.diff(times))),
        "peak_actuator_effort_N": summary["peak_actuator_effort_N"],
        "peak_neighbor_displacement_m": summary["peak_neighbor_displacement_m"],
        "final_neighbor_displacement_m": summary["final_neighbor_displacement_m"],
        "fully_removed": summary["fully_removed"],
        "withdrawal_complete": summary["withdrawal_complete"],
        "settled": summary["settled"],
        "settling_completed": summary["settling_completed"],
        "simulation_time_s": summary["simulation_time_s"],
        "wall_time_s": summary["wall_time_s"],
        "action_started": summary["action_started"],
        "initialization": summary["initialization"],
        "warnings": experiment.data.warning.number.tolist(),
        "finite_state": bool(np.all(np.isfinite(experiment.data.qpos)) and np.all(np.isfinite(experiment.data.qvel))),
    }


def stationary_tower(timestep: float, output: Path) -> dict:
    """Record an unactuated tower's settlement at a specified time step."""
    output.mkdir(parents=True, exist_ok=False)
    config = SceneConfig(scene="tower", timestep=timestep)
    action = ActionConfig()
    scene = build_scene(config, action)
    model, data = scene.model, mujoco.MjData(scene.model)
    ids = [model.body(name).id for name in scene.block_names]
    mujoco.mj_forward(model, data)
    initial = data.xpos[ids].copy()
    times, positions = [0.0], [initial.copy()]
    started = time.monotonic()
    stride = round(0.01 / timestep)
    for step in range(round(2.0 / timestep)):
        mujoco.mj_step(model, data)
        if (step + 1) % stride == 0:
            mujoco.mj_forward(model, data)
            times.append(float(data.time))
            positions.append(data.xpos[ids].copy())
    mujoco.mj_forward(model, data)
    delta = data.xpos[ids] - initial
    result = {
        "timestep_s": timestep,
        "simulation_time_s": float(data.time),
        "wall_time_s": time.monotonic() - started,
        "max_displacement_m": float(np.max(np.linalg.norm(delta, axis=1))),
        "max_lateral_displacement_m": float(np.max(np.linalg.norm(delta[:, :2], axis=1))),
        "max_tilt_rad": float(np.max(np.arccos(np.clip(data.xmat[ids, 8], -1, 1)))),
        "max_generalized_speed": float(np.max(np.abs(data.qvel))),
        "warnings": [int(warning.number) for warning in data.warning],
        "finite_state": bool(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))),
        "scene_config": asdict(config),
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "scene.xml").write_text(scene.xml)
    np.savez_compressed(output / "states.npz", time_s=times, block_position=positions,
                        block_names=np.array(scene.block_names))
    return result


def comparison(first: dict, second: dict, fields: tuple[str, ...],
               labels: tuple[str, str] = ("dt_0.001", "dt_0.0005")) -> dict:
    result = {}
    for field in fields:
        a, b = float(first[field]), float(second[field])
        result[field] = {
            labels[0]: a, labels[1]: b,
            "absolute_difference": abs(a - b),
            "relative_difference_to_second": abs(a - b) / max(abs(b), 1e-12),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/validation"))
    parser.add_argument("--include-fr3", action="store_true", help="Save a fixed-base FR3 single-block removal and tower probe.")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"Output directory must be empty to preserve earlier experiments: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    scene = SceneConfig()
    action = ActionConfig()
    cases = [
        ("single_probe", scene, ActionConfig(probe_only=True), "probe_complete", False),
        ("single_probe_repeat", scene, ActionConfig(probe_only=True), "probe_complete", False),
        ("single_partial_dt_0.001", scene, ActionConfig(max_travel=0.02), "travel_limit", False),
        ("single_partial_dt_0.0005", SceneConfig(timestep=0.0005), ActionConfig(max_travel=0.02), "travel_limit", False),
        ("single_partial_tighter_solver", SceneConfig(solver_iterations=200, solver_tolerance=1e-12), ActionConfig(max_travel=0.02), "travel_limit", False),
        ("single_removal", scene, action, "successful_removal", False),
        ("single_force_abort", scene, ActionConfig(speed=0.005, force_limit=0.02), "force_limited_abort", False),
        ("single_timeout", scene, ActionConfig(timeout=0.05), "timeout", False),
        ("stack_probe", SceneConfig(scene="stack"), ActionConfig(target="block_01_1", side="-y", probe_only=True), "probe_complete", False),
        ("stack_removal", SceneConfig(scene="stack"), ActionConfig(target="block_02_1"), None, False),
        ("tower_probe", SceneConfig(scene="tower"), ActionConfig(target="block_09_1", side="-y", probe_only=True), "probe_complete", False),
        ("tower_removal", SceneConfig(scene="tower"), ActionConfig(target="block_16_1"), None, False),
        ("tower_top_removal", SceneConfig(scene="tower"), ActionConfig(target="block_17_1", side="-y"), "successful_removal", False),
    ]
    if args.include_fr3:
        cases.append(("fr3_single_removal", scene, action, "successful_removal", True))
        cases.append(("fr3_tower_probe", SceneConfig(scene="tower"), ActionConfig(target="block_00_1", probe_only=True), "probe_complete", True))
    challenge_cases = {
        "stack_removal": "Observed challenge: final settling can undo transient clearance; report the actual stopping reason and require evidence for any success claim.",
        "tower_removal": "Observed challenge: pushing under the top layer can disturb neighbors; report the actual physical outcome rather than expecting removal.",
    }
    results, traces, checks = {}, {}, {}
    for name, config, command, expected, robot in cases:
        print(f"Running {name} ...", flush=True)
        experiment = Experiment(config, command, robot=robot)
        summary = experiment.run(output=args.output / name)
        results[name] = trace_metrics(experiment, summary)
        results[name]["expected_termination_reason"] = expected or "observational challenge"
        results[name]["case_purpose"] = challenge_cases.get(name, "Check the nominal action and its reported outcome.")
        if expected is not None:
            checks[f"{name}_outcome"] = summary["termination_reason"] == expected
        checks[f"{name}_finite_without_warnings"] = results[name]["finite_state"] and not any(results[name]["warnings"])
        checks[f"{name}_initial_gate_before_action"] = bool(summary["action_started"] and summary["initialization"]["settled"])
        checks[f"{name}_success_has_final_clearance"] = not summary["success"] or bool(summary["fully_removed"] and summary["settled"])
        checks[f"{name}_withdrawal_and_settling"] = bool(summary["withdrawal_complete"] and summary["settling_completed"] and summary["settled"])
        if not robot:
            checks[f"{name}_actuator_cap"] = summary["peak_actuator_effort_N"] <= command.force_limit + 1e-10
        if name in ("single_probe", "single_probe_repeat"):
            fields = ("time_s", "tool_travel_m", "target_displacement_m", "contact_force_norm_N")
            traces[name] = np.array([[row[field] for field in fields] for row in experiment.rows])
        print(f"  {summary['termination_reason']}: target {summary['target_displacement_m']:.6f} m, peak contact {summary['peak_contact_force_N']:.6f} N", flush=True)

    original, repeated = traces["single_probe"], traces["single_probe_repeat"]
    same_shape = original.shape == repeated.shape
    repeat_difference = float(np.max(np.abs(original - repeated))) if same_shape else None
    checks["identical_probe_force_and_motion"] = bool(same_shape and np.allclose(original, repeated, atol=1e-12, rtol=1e-10))
    step_comparison = comparison(results["single_partial_dt_0.001"], results["single_partial_dt_0.0005"],
                                 ("target_displacement_m", "peak_contact_force_N", "sampled_resisting_impulse_Ns"))
    checks["single_partial_timestep_displacement_agreement"] = step_comparison["target_displacement_m"]["absolute_difference"] < 0.0005
    solver_comparison = comparison(results["single_partial_dt_0.001"], results["single_partial_tighter_solver"],
                                  ("target_displacement_m", "peak_contact_force_N", "sampled_resisting_impulse_Ns"),
                                  ("iterations_100_tolerance_1e-10", "iterations_200_tolerance_1e-12"))
    checks["single_partial_solver_displacement_agreement"] = solver_comparison["target_displacement_m"]["absolute_difference"] < 0.0005
    stationary = {}
    for timestep in (0.001, 0.0005):
        name = f"tower_unforced_dt_{timestep}"
        print(f"Running {name} ...", flush=True)
        result = stationary_tower(timestep, args.output / name)
        stationary[name] = result
        checks[f"{name}_stable"] = bool(result["finite_state"] and not any(result["warnings"])
                                               and result["max_displacement_m"] < 0.001
                                               and result["max_lateral_displacement_m"] < 0.0002
                                               and result["max_tilt_rad"] < np.deg2rad(1)
                                               and result["max_generalized_speed"] < 1e-4)
    tower_comparison = comparison(stationary["tower_unforced_dt_0.001"], stationary["tower_unforced_dt_0.0005"],
                                  ("max_displacement_m", "max_lateral_displacement_m", "max_tilt_rad"))
    report = {
        "passed": all(checks.values()),
        "scope": "Nominal numerical regression only; no real-block calibration or experimental validation.",
        "versions": {"mujoco": mujoco.__version__, "numpy": np.__version__, "python": platform.python_version()},
        "cases": results, "checks": checks,
        "repeatability_max_absolute_trace_difference": repeat_difference,
        "single_partial_timestep_comparison": step_comparison,
        "single_partial_solver_comparison": solver_comparison,
        "expected_challenge_cases": challenge_cases,
        "unforced_tower": stationary,
        "unforced_tower_timestep_comparison": tower_comparison,
        "force_interpretation": "Motor effort is capped; contact impacts can exceed that cap. Contact-force peaks are measured every physics step. Impulse is approximated from 10 ms trace samples.",
        "timestep_interpretation": "Displacement difference <0.5 mm is a regression check. Peak-force and impulse differences are reported without claiming force convergence or agreement with real wood.",
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = ["# Nominal numerical validation", "", f"Overall regression result: **{'PASS' if report['passed'] else 'FAIL'}**.",
             "", report["scope"], "", "Challenge runs record observed outcomes without prescribing success. All actions must pass initialization, remain finite without warnings, and support any success claim with final clearance and settling.",
             "", "| Experiment | Expected outcome | Actual outcome | Target displacement (m) | Peak contact force (N) | Settled |",
             "| --- | --- | --- | ---: | ---: | --- |"]
    for name, result in results.items():
        lines.append(f"| {name} | {result['expected_termination_reason']} | {result['termination_reason']} | {result['target_displacement_m']:.7f} | {result['peak_contact_force_N']:.6f} | {result['settled']} |")
    lines.append("")
    for name, purpose in challenge_cases.items():
        lines.extend([f"`{name}`: {purpose}", ""])
    lines.extend(["", f"Repeated-probe maximum trace difference: `{repeat_difference}` (fields retain their SI units).", "",
                  "## Single-block partial-push time-step comparison", "", "| Metric | 1 ms | 0.5 ms | Absolute difference |",
                  "| --- | ---: | ---: | ---: |"])
    for name, values in step_comparison.items():
        lines.append(f"| {name} | {values['dt_0.001']:.8g} | {values['dt_0.0005']:.8g} | {values['absolute_difference']:.8g} |")
    lines.extend(["", report["force_interpretation"], "", report["timestep_interpretation"], "",
                  "## Single-block partial-push solver comparison", "",
                  "| Metric | 100 iterations, tolerance 1e-10 | 200 iterations, tolerance 1e-12 | Absolute difference |",
                  "| --- | ---: | ---: | ---: |"])
    for name, values in solver_comparison.items():
        lines.append(f"| {name} | {values['iterations_100_tolerance_1e-10']:.8g} | {values['iterations_200_tolerance_1e-12']:.8g} | {values['absolute_difference']:.8g} |")
    lines.extend(["",
                  "## Unforced tower", "", "| Time step (s) | Maximum displacement (m) | Maximum lateral displacement (m) | Warnings |",
                  "| ---: | ---: | ---: | --- |"])
    for result in stationary.values():
        lines.append(f"| {result['timestep_s']} | {result['max_displacement_m']:.8g} | {result['max_lateral_displacement_m']:.8g} | {sum(result['warnings'])} |")
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        lines.extend(["", "Failed checks: " + ", ".join(f"`{name}`" for name in failed) + "."])
    lines.extend(["", "Each action directory contains `summary.json`, `metadata.json`, `trace.csv`, `states.npz`, `scene.xml`, and `trace.png`. See `report.json` for individual checks and exact settings in each experiment's summary.", ""])
    (args.output / "report.md").write_text("\n".join(lines))
    print(f"Report: {args.output / 'report.md'}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
