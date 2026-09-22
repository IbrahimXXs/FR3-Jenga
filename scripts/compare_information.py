#!/usr/bin/env python3
"""Compare physics rankings, then isolate information from physical probing."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from fr_jenga.benchmark import (
    canonical_json, check_candidates, prescribed_candidates, sample_scene,
    source_provenance,
)
from fr_jenga.config import ActionConfig
from fr_jenga.information import (
    DEFAULT_FEATURE_NOISE, FrictionModel, UTILITY_DEFINITION, compare_probe,
    compare_rankings,
)
from fr_jenga.world import World


def write_json(path: Path, value):
    path.write_text(json.dumps(json.loads(canonical_json(value)), indent=2) + "\n")


def write_report(output, manifest, attempts, records, requested):
    initialized = sum(row["initialized"] for row in attempts)
    complete = [r for r in records if r.get("probe", {}).get("comparison_status") == "complete"]
    changed = sum(r["rankings"]["comparison"]["preferred_sets_disjoint"] for r in records)
    selected_changes = sum(r["probe"]["comparison"]["selected_candidate_changed"] for r in complete)
    improvement = [r["probe"]["comparison"]["first_oracle_regret"]
                   - r["probe"]["comparison"]["second_oracle_regret"] for r in complete]
    summary = {
        "complete": len(records) >= requested, "requested_assemblies": requested,
        "assembly_attempts": len(attempts), "initialization_rejections": len(attempts) - initialized,
        "initialization_rejection_rate": (len(attempts) - initialized) / max(1, len(attempts)),
        "insufficient_candidates_rejections": initialized - len(records),
        "ranking_comparisons": len(records), "nominal_ensemble_disjoint_preferred_sets": changed,
        "completed_matched_probe_comparisons": len(complete),
        "probe_rejections_or_failures": len(records) - len(complete),
        "updated_vs_ignored_selection_changes": selected_changes,
        "mean_oracle_regret_reduction_after_observations": float(np.mean(improvement)) if improvement else None,
        "all_completed_branches_preserved_identical_probe_effects": all(
            r["probe"]["identical_physical_probe_effects"] for r in complete),
        "adaptive_probe_selection_implemented": False,
        "conclusion": (
            "Pilot only: no information benefit established; no adaptive probe selection added."
            if not improvement or np.mean(improvement) <= 0 else
            "Positive observed mean regret reduction in this small synthetic pilot; statistical or real-world benefit is not established. Adaptive probe selection remains deferred."
        ),
        "provenance": manifest["provenance"],
    }
    write_json(output / "report.json", summary)
    lines = ["# Physics uncertainty and matched-probe pilot", "",
             f"Commit: `{manifest['provenance']['commit']}`; dirty worktree: `{manifest['provenance']['worktree_dirty']}`. "
             "Exact source hashes and environment versions are in `manifest.json`.", "",
             f"{len(records)}/{requested} assembly comparisons from {len(attempts)} attempts; "
             f"initialization rejected {summary['initialization_rejections']} "
             f"({summary['initialization_rejection_rate']:.1%}).", "",
             f"Nominal and ensemble preferred sets were disjoint in {changed}/{len(records)} assemblies. "
             f"Completed matched-probe comparisons: {len(complete)}; observation updates changed the selected removal in {selected_changes}.", "",
             "| Assembly | Nominal preferred | Ensemble preferred | Oracle preferred | Ignore probe observations | Update observations | Oracle regret reduction |",
             "| --- | --- | --- | --- | --- | --- | ---: |"]
    for row in records:
        ranking, probe = row["rankings"], row.get("probe", {})
        if probe.get("comparison_status") == "complete":
            ignored, updated = probe["ignored"]["selected_candidate"], probe["updated"]["selected_candidate"]
            delta = probe["comparison"]["first_oracle_regret"] - probe["comparison"]["second_oracle_regret"]
            benefit = f"{delta:.4f}"
        else:
            ignored = updated = probe.get("reason", "not completed")
            benefit = "n/a"
        lines.append(f"| {row['assembly_id']} | {', '.join(ranking['nominal']['preferred_candidates'])} | "
                     f"{', '.join(ranking['ensemble']['preferred_candidates'])} | "
                     f"{', '.join(ranking['evaluation_only_oracle']['preferred_candidates'])} | "
                     f"{ignored} | {updated} | {benefit} |")
    lines += ["", summary["conclusion"], "", "Decision utility (fixed before collection): " + UTILITY_DEFINITION + ".", "",
              "Each candidate is a full physical rollout from the same saved assembly. The nominal model uses fixed contact coefficients; "
              "the ensemble averages outcomes under explicit friction hypotheses. The true coefficients are used only by the labelled evaluation oracle. "
              "Ranking records retain tied preferred sets, strict pair reversals, and oracle regret; deterministic tie breaking alone is not evidence of consequential uncertainty.", "",
              "The physical probe is prescribed in the config, executed once on the live world, and never undone there. "
              "After capturing its features, one shared physical withdrawal clears the tool before changing targets. "
              "Update and ignore branches fork the identical post-probe-and-withdrawal integration and controller state. "
              "Candidate feasibility is checked once on that common physical state, with every rejection recorded; both branches compare the same feasible subset. "
              "Both retain loosening, displacement and any changed velocities. The same post-probe hypothesis rollouts serve both branches; "
              "only the Gaussian force/displacement likelihood weights differ. Distinct probe-end and branch-start hashes verify the branch states. "
              "Selected true-physics outcomes are evaluations of those choices, not inputs to inference.", "",
              "Scope: small synthetic simulation pilot with known geometry/masses and ideal full-state observation shared by every model. "
              "Only contact friction is uncertain. The finite ensemble may miss the continuous sampled truth; noise floors are stated assumptions, not calibrated sensor statistics. "
              "The benchmark is not evidence of real-block calibration or an implementable robot state estimator.", ""]
    (output / "report.md").write_text("\n".join(lines))
    return summary


def run(config, output, progress=print):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite comparison evidence in {output}")
    output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    provenance = source_provenance(root)
    provenance["source_sha256"]["scripts/compare_information.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest = {
        "config": config, "provenance": provenance, "utility": UTILITY_DEFINITION,
        "observation_assumption": "Known geometry/mass and ideal full simulator state, shared by all models; only friction uncertain",
        "oracle_is_evaluation_only": True,
        "matched_probe_protocol": "Capture probe force/displacement, execute one shared physical withdrawal, filter common feasible candidates, then fork identical states; failed probe/withdrawal prevents comparison",
    }
    write_json(output / "manifest.json", manifest)
    inference = config["inference"]
    nominal = FrictionModel.from_dict(inference["nominal"])
    ensemble = [FrictionModel.from_dict(entry) for entry in inference["ensemble"]]
    prior = inference.get("prior", np.ones(len(ensemble)).tolist())
    library = prescribed_candidates(config)
    requested = int(config.get("accepted_assemblies", 3))
    minimum = int(config.get("candidates_per_assembly", 4))
    max_attempts = int(config.get("max_attempts", requested * 5))
    if requested < 1 or minimum < 1 or minimum > len(library) or max_attempts < requested:
        raise ValueError("Invalid requested assemblies, candidate count, or attempt budget")
    if not any(np.any(config["scene"].get(key, 0)) for key in
               ("dimension_std", "mass_std", "spacing_std", "position_std", "yaw_std")):
        raise ValueError("Comparison requires explicit nonzero assembly variation")
    attempts, records = [], []
    for attempt in range(max_attempts):
        if len(records) >= requested:
            break
        scene = sample_scene(config, attempt)
        assembly_id = f"assembly_{attempt:04d}"
        progress(f"{assembly_id}: initialize seed {scene.seed}", flush=True)
        world = World(scene, robot=bool(config.get("robot", True)))
        row = {"assembly_id": assembly_id, "attempt": attempt, "initialized": world.status == "ready",
               "initialization": world.initialization_report, "scene_config": asdict(scene),
               "sampled_blocks": world.scene.metadata["blocks"], "candidate_checks": []}
        candidates = []
        if world.status == "ready":
            candidates, row["candidate_checks"] = check_candidates(world, library)
        row["accepted"] = len(candidates) >= minimum
        attempts.append(row)
        write_json(output / "assemblies.json", attempts)
        if not row["accepted"]:
            progress(f"{assembly_id}: rejected ({world.status}; {len(candidates)} feasible candidates)", flush=True)
            continue
        candidates = candidates[:minimum]
        begin = time.monotonic()
        progress(f"{assembly_id}: {len(candidates)} candidates, nominal/ensemble/oracle rollouts", flush=True)
        ranking = compare_rankings(world, candidates, nominal, ensemble, prior, assembly_id=assembly_id,
                                   tie_tolerance=inference.get("tie_tolerance", .05))
        record = {"assembly_id": assembly_id, "rankings": ranking}
        write_json(output / f"{assembly_id}.json", record)
        probe = ActionConfig(**{**config.get("action", {}), **inference["probe"], "probe_only": True})
        progress(f"{assembly_id}: fixed physical probe and matched post-probe branches", flush=True)
        record["probe"] = compare_probe(world, candidates, probe, ensemble, prior, assembly_id=assembly_id,
                                        noise=inference.get("feature_noise", DEFAULT_FEATURE_NOISE),
                                        tie_tolerance=inference.get("tie_tolerance", .05))
        record["wall_time_s"] = time.monotonic() - begin
        write_json(output / f"{assembly_id}.json", record)
        records.append(record)
        write_report(output, manifest, attempts, records, requested)
        progress(f"{assembly_id}: done ({record['wall_time_s']:.1f} s); "
                 f"probe comparison {record['probe']['comparison_status']}", flush=True)
    return write_report(output, manifest, attempts, records, requested)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/information-pilot.json"))
    parser.add_argument("--output", type=Path, default=Path("results/information-pilot"))
    parser.add_argument("--assemblies", type=int, help="Override accepted-assembly count for a smoke run")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.assemblies is not None:
        config["accepted_assemblies"] = args.assemblies
    report = run(config, args.output)
    print(json.dumps(report, indent=2))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
