"""Reproducible, fixed-mount candidate comparisons from saved assemblies.

Selection uses a prescribed target library and geometric feasibility only.
Removal outcomes never decide which candidates enter the benchmark. Restoring
the assembly is an explicit counterfactual comparison, not a robot action.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
import subprocess
import time
from typing import Callable

import mujoco
import numpy as np

from .config import ActionConfig, SceneConfig
from .world import World, WorldState


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def canonical_json(value) -> str:
    return json.dumps(value, default=json_value, sort_keys=True, allow_nan=False,
                      separators=(",", ":"))


def snapshot_digest(state: WorldState) -> str:
    """Digest continuation inputs, excluding the random reset generation ID."""
    fields = asdict(state)
    fields.pop("generation", None)
    return hashlib.sha256(canonical_json(fields).encode()).hexdigest()


def candidate_id(action: ActionConfig) -> str:
    return f"{action.target}:{action.side}"


def candidate_metrics(result: dict) -> dict:
    """Comparable outcomes, including rejected/transit-only executions."""
    reason = result["termination_reason"]
    episode = result.get("episode", result.get("episode_metrics", {}))
    return {
        "success": bool(result.get("success", False)),
        "fully_removed": bool(result.get("fully_removed", False)),
        "collapse": reason == "collapse" or any(failure.get("reason") == "collapse"
                                                for failure in episode.get("failures", [])),
        "peak_contact_force_N": float(result.get("peak_contact_force_N", 0.0)),
        "peak_neighbor_displacement_m": float(result.get("peak_neighbor_displacement_m", 0.0)),
        "episode_peak_neighbor_displacement_m": episode.get("peak_non_target_displacement_m"),
        "termination_reason": reason,
        "termination_phase": result.get("termination_phase"),
        "rejection_reason": result.get("termination_detail", reason) if not result.get("success", False) else None,
        "withdrawal_complete": bool(result.get("withdrawal_complete", False)),
        "world_status": result.get("world_status"),
    }


def evaluate_candidates(world: World, candidates: list[ActionConfig], state: WorldState,
                        *, assembly_id: str = "", include_traces: bool = False,
                        on_record: Callable[[dict], None] | None = None) -> list[dict]:
    """Evaluate each full removal from identical integration/controller state.

    The supplied snapshot also remains live on return, including when an
    exception interrupts an evaluation. No target pose/velocity is assigned.
    `on_record` supports incremental JSONL output without keeping raw traces.
    """
    records = []
    digest = snapshot_digest(state)
    try:
        for action in candidates:
            world.restore_state(state)
            if snapshot_digest(world.save_state()) != digest:
                raise RuntimeError("Snapshot restoration did not reproduce continuation inputs")
            before = float(world.data.time)
            started = time.monotonic()
            result = world.execute(action)
            wall_time = time.monotonic() - started
            metrics = candidate_metrics(result)
            metrics.update(wall_time_s=wall_time,
                           simulation_duration_s=float(world.data.time) - before,
                           world_status=world.status)
            compact = {key: value for key, value in result.items()
                       if key not in {"scene_config", "action", "initialization", "world_generation"}}
            blocks = world.scene.metadata["blocks"]
            layer = blocks[action.target]["layer"]
            load_context = {"layer": layer, "slot": blocks[action.target]["slot"],
                            "layers_above": world.scene_config.num_layers - layer - 1,
                            "assembly_mass_above_kg": sum(block["mass"] for block in blocks.values()
                                                          if block["layer"] > layer),
                            "note": "Mass above the layer is a load descriptor, not measured force on this block."}
            record = {"assembly_id": assembly_id, "candidate_id": candidate_id(action),
                      "action": asdict(action), "initial_state_sha256": digest,
                      "load_context": load_context, "metrics": metrics, "result": compact}
            if include_traces:
                record["trace"] = list(world.last_experiment.rows) if world.last_experiment is not None else []
            records.append(record)
            if on_record is not None:
                on_record(record)
    finally:
        world.restore_state(state)
    return records


def check_candidates(world: World, candidates: list[ActionConfig]) -> tuple[list[ActionConfig], list[dict]]:
    """Filter the prescribed library without executing or ranking candidates."""
    feasible, records = [], []
    before = snapshot_digest(world.save_state())
    for action in candidates:
        check = world.check_action(action)
        records.append({"candidate_id": candidate_id(action), "action": asdict(action),
                        "feasible": check.feasible, "stage": check.stage, "reason": check.reason})
        if check.feasible:
            feasible.append(action)
    if snapshot_digest(world.save_state()) != before:
        raise RuntimeError("Candidate filtering changed the assembly")
    return feasible, records


def sample_scene(config: dict, attempt: int) -> SceneConfig:
    """Draw actual geometry/mass and pair friction variation for one attempt."""
    scene = dict(config["scene"])
    scene["seed"] = int(config.get("seed", 1000)) + attempt
    rng = np.random.default_rng(np.random.SeedSequence([scene["seed"], 1771]))
    for field, interval in config.get("sliding_friction_ranges", {}).items():
        if field not in {"block_block_friction", "block_table_friction", "block_tool_friction"}:
            raise ValueError(f"Unsupported physical variation: {field}")
        if len(interval) != 2 or not 0 <= interval[0] <= interval[1]:
            raise ValueError(f"Invalid sliding friction interval for {field}")
        base = list(scene.get(field, getattr(SceneConfig(), field)))
        base[0] = float(rng.uniform(*interval))
        scene[field] = base
    result = SceneConfig(**scene)
    result.validate()
    return result


def prescribed_candidates(config: dict) -> list[ActionConfig]:
    actions = [ActionConfig(**{**config.get("action", {}), **entry})
               for entry in config["candidate_library"]]
    if len({candidate_id(action) for action in actions}) != len(actions):
        raise ValueError("Candidate library must have unique target/side pairs")
    for action in actions:
        action.validate()
        if action.probe_only:
            raise ValueError("Candidate benchmark requires full pushing, not probe_only")
    return actions


def source_provenance(root: Path) -> dict:
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
    files = sorted((root / "src/fr_jenga").glob("*.py"))
    files += [root / "scripts/benchmark_candidates.py"]
    return {"commit": git("rev-parse", "HEAD"), "worktree_dirty": bool(git("status", "--porcelain")),
            "source_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in files if path.exists()},
            "versions": {"python": platform.python_version(), "mujoco": mujoco.__version__,
                         "numpy": np.__version__}, "platform": platform.platform()}


def _append(path: Path, value) -> None:
    with path.open("a") as stream:
        stream.write(canonical_json(value) + "\n")
        stream.flush()


def _read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _candidate_worker(scene_config: SceneConfig, state: WorldState, model_xml_sha256: str,
                      action: ActionConfig, assembly_id: str, *, check_only: bool = False) -> dict:
    """Copy a benchmark assembly into an isolated, verified-identical model.

    World.restore_state deliberately rejects unrelated resets. This internal
    clone verifies the complete generated XML before remapping the generation
    token; all integration/controller/episode state comes from the saved
    assembly. This is not a reset of an executed robot episode.
    """
    world = World(scene_config, robot=True)
    if hashlib.sha256(world.scene.xml.encode()).hexdigest() != model_xml_sha256:
        raise RuntimeError("Worker generated a different physical model")
    local = replace(state, generation=world._generation)
    world.restore_state(local)
    if snapshot_digest(world.save_state()) != snapshot_digest(state):
        raise RuntimeError("Worker did not reproduce the saved assembly")
    if check_only:
        return check_candidates(world, [action])[1][0]
    return evaluate_candidates(world, [action], local, assembly_id=assembly_id)[0]


def run_benchmark(config: dict, output: Path, *, resume: bool = False, workers: int = 1,
                  progress: Callable[[str], None] = print) -> dict:
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        return _run_benchmark(config, output, resume=resume, progress=progress)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        return _run_benchmark(config, output, resume=resume, progress=progress, executor=executor)


def _run_benchmark(config: dict, output: Path, *, resume: bool = False,
                   progress: Callable[[str], None] = print,
                   executor: ProcessPoolExecutor | None = None) -> dict:
    """Run the pilot, recording every initialization and feasibility rejection."""
    count = int(config.get("accepted_assemblies", 20))
    per_assembly = int(config.get("candidates_per_assembly", 6))
    max_attempts = int(config.get("max_attempts", count * 5))
    library = prescribed_candidates(config)
    if count < 1 or per_assembly < 1 or per_assembly > len(library) or max_attempts < count:
        raise ValueError("Invalid assembly count, candidate count, or attempt budget")
    # Changing seed alone must never be presented as varying an assembly.
    scene = config["scene"]
    explicit = any(np.any(scene.get(key, 0)) for key in
                   ("dimension_std", "mass_std", "spacing_std", "position_std", "yaw_std"))
    if not explicit:
        raise ValueError("Benchmark requires explicit nonzero assembly variation")
    output = Path(output)
    root = Path(__file__).resolve().parents[2]
    provenance = source_provenance(root)
    manifest_path = output / "manifest.json"
    if output.exists() and any(output.iterdir()):
        if not resume or not manifest_path.exists():
            raise FileExistsError(f"Output already contains evidence: {output}; use --resume")
        manifest = json.loads(manifest_path.read_text())
        if manifest["config"] != json.loads(canonical_json(config)):
            raise ValueError("Cannot resume with a changed benchmark config")
        if manifest["provenance"]["source_sha256"] != provenance["source_sha256"]:
            raise ValueError("Cannot combine benchmark records from different source revisions")
    else:
        output.mkdir(parents=True, exist_ok=True)
        manifest = {"schema_version": 1, "config": config, "provenance": provenance,
                    "scope": "Simulation pilot; variation is explicit but uncalibrated. Fixed FR3 mounting, six-layer tower, no outcome-based selection.",
                    "selection": "Prescribed library order; first requested number passing trajectory feasibility. No removal outcome consulted."}
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    assemblies = _read_records(output / "assemblies.jsonl")
    trials = _read_records(output / "trials.jsonl")
    old_attempts = {entry["attempt"]: entry for entry in assemblies}
    accepted = sum(entry["accepted"] for entry in assemblies)
    completed = {(entry["assembly_id"], entry["candidate_id"]) for entry in trials}
    for attempt in range(max_attempts):
        old = old_attempts.get(attempt)
        if old is not None:
            if not old["accepted"]:
                continue
            selected_ids = old["selected_candidate_ids"]
            if all((old["assembly_id"], name) in completed for name in selected_ids):
                continue
        elif accepted >= count:
            break
        config_scene = sample_scene(config, attempt)
        assembly_id = f"assembly_{attempt:04d}"
        progress(f"{assembly_id}: initializing seed {config_scene.seed}")
        begin = time.monotonic()
        world = World(config_scene, robot=True)
        record = {"attempt": attempt, "assembly_id": assembly_id, "scene_config": asdict(config_scene),
                  "sampled_blocks": world.scene.metadata["blocks"],
                  "initialization": world.initialization_report,
                  "initialization_wall_time_s": time.monotonic() - begin,
                  "initialized": world.status == "ready", "accepted": False,
                  "rejection_reason": None, "candidate_checks": [], "selected_candidate_ids": []}
        if world.status != "ready":
            record["rejection_reason"] = "initialization_rejected: " + world.initialization_report["reason"]
            state = None
            selected = []
        else:
            state = world.save_state()
            record["initial_state_sha256"] = snapshot_digest(state)
            if executor is None:
                feasible, record["candidate_checks"] = check_candidates(world, library)
            else:
                model_hash = hashlib.sha256(world.scene.xml.encode()).hexdigest()
                pending_checks = [executor.submit(_candidate_worker, config_scene, state, model_hash,
                                                  action, assembly_id, check_only=True) for action in library]
                record["candidate_checks"] = [future.result() for future in pending_checks]
                feasible = [action for action, check in zip(library, record["candidate_checks"]) if check["feasible"]]
            selected = feasible[:per_assembly]
            record["accepted"] = len(selected) == per_assembly
            if not record["accepted"]:
                record["rejection_reason"] = "insufficient_reachable_candidates"
            record["selected_candidate_ids"] = [candidate_id(action) for action in selected]
        if old is not None:
            if (old["initial_state_sha256"] != record.get("initial_state_sha256")
                    or old["selected_candidate_ids"] != record["selected_candidate_ids"]):
                raise RuntimeError("Resumed assembly is not identical to the recorded initialization")
        else:
            _append(output / "assemblies.jsonl", record)
            assemblies.append(record)
            accepted += int(record["accepted"])
        if not record["accepted"]:
            progress(f"{assembly_id}: rejected ({record['rejection_reason']})")
            continue
        pending = [action for action in selected if (assembly_id, candidate_id(action)) not in completed]

        def save_trial(trial):
            _append(output / "trials.jsonl", trial)
            trials.append(trial)
            completed.add((assembly_id, trial["candidate_id"]))
            metrics = trial["metrics"]
            progress(f"{assembly_id} {trial['candidate_id']}: {metrics['termination_reason']} "
                     f"({metrics['wall_time_s']:.1f} s wall; {metrics['peak_contact_force_N']:.3f} N peak)")

        if executor is None:
            evaluate_candidates(world, pending, state, assembly_id=assembly_id, on_record=save_trial)
        else:
            model_hash = hashlib.sha256(world.scene.xml.encode()).hexdigest()
            pending_trials = [executor.submit(_candidate_worker, config_scene, state, model_hash,
                                              action, assembly_id) for action in pending]
            for future in as_completed(pending_trials):
                save_trial(future.result())
        write_report(output, manifest, assemblies, trials, count, per_assembly)
    return write_report(output, manifest, assemblies, trials, count, per_assembly)


def write_report(output: Path, manifest: dict, assemblies: list[dict], trials: list[dict],
                 requested: int, per_assembly: int) -> dict:
    initialized = sum(record["initialized"] for record in assemblies)
    accepted = sum(record["accepted"] for record in assemblies)
    completed = sum(sum(trial["assembly_id"] == assembly["assembly_id"] for trial in trials) == per_assembly
                    for assembly in assemblies if assembly["accepted"])
    summary = {"complete": completed >= requested, "requested_accepted_assemblies": requested,
               "assembly_attempts": len(assemblies), "initialized_assemblies": initialized,
               "accepted_assemblies": accepted, "completed_assemblies": completed,
               "initialization_rejections": len(assemblies) - initialized,
               "initialization_rejection_rate": (len(assemblies) - initialized) / max(1, len(assemblies)),
               "insufficient_candidates_rejections": initialized - accepted,
               "trials": len(trials), "successful_removals": sum(trial["metrics"]["success"] for trial in trials),
               "collapses": sum(trial["metrics"]["collapse"] for trial in trials),
               "termination_counts": dict(Counter(trial["metrics"]["termination_reason"] for trial in trials)),
               "candidate_rejection_counts": dict(Counter(check["reason"] for assembly in assemblies
                                                          for check in assembly["candidate_checks"] if not check["feasible"])),
               "total_trial_wall_time_s": sum(trial["metrics"]["wall_time_s"] for trial in trials),
               "provenance": manifest["provenance"], "scope": manifest["scope"]}
    (output / "report.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# Candidate-removal simulation pilot", "", manifest["scope"], "",
             f"Commit: `{manifest['provenance']['commit']}`; dirty worktree: `{manifest['provenance']['worktree_dirty']}`. "
             "The manifest records the exact source hashes and complete environment versions.", "",
             f"Assemblies: {completed}/{requested} completed from {len(assemblies)} attempts. "
             f"Initialization rejected {summary['initialization_rejections']} ({summary['initialization_rejection_rate']:.1%}); "
             f"insufficient reachable candidates rejected {initialized - accepted}.", "",
             f"Trials: {len(trials)}; successful full removals: {summary['successful_removals']}; collapses: {summary['collapses']}.", "",
             "| Termination | Count |", "| --- | ---: |"]
    lines += [f"| {reason} | {count} |" for reason, count in sorted(summary["termination_counts"].items())]
    lines += ["", "| Target | Trials | Successes | Collapses | Mean peak force (N) | Mean peak neighbor motion (mm) |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in sorted({trial["candidate_id"] for trial in trials}):
        rows = [trial["metrics"] for trial in trials if trial["candidate_id"] == name]
        lines.append(f"| {name} | {len(rows)} | {sum(row['success'] for row in rows)} | "
                     f"{sum(row['collapse'] for row in rows)} | "
                     f"{np.mean([row['peak_contact_force_N'] for row in rows]):.4f} | "
                     f"{1000 * np.mean([row['peak_neighbor_displacement_m'] for row in rows]):.4f} |")
    lines += ["", "Every candidate starts from the same saved integration and controller state for its assembly. "
              "The trial records include snapshot hashes, motion/force outcomes, runtime, and rejection details. "
              "`assemblies.jsonl` records every attempted assembly, all sampled block properties, friction truth, "
              "initialization gates and geometric candidate decisions. The fixed library includes blocks with different numbers of layers above them.", "",
              "Variation is a deliberately specified synthetic pilot distribution, not measured manufacturing variation. "
              "This does not establish real-block calibration or continuous collision certification.", ""]
    (output / "report.md").write_text("\n".join(lines))
    return summary
