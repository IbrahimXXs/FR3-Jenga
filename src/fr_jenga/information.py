"""Counterfactual physics forecasts and a matched, physically executed probe.

All forecasts use isolated simulator/controller copies. The live episode runs
one probe, physically withdraws, and continues from its resulting state. The true contact parameters
are available only to the labelled evaluation oracle, never to the posterior.
Geometry, masses and the idealized observed full integration state are shared
between models in this first controlled comparison; only friction is unknown.
This is a simulator information experiment, not a deployable state estimator.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, replace
import math
import uuid

import mujoco
import numpy as np

from .benchmark import check_candidates, evaluate_candidates, snapshot_digest
from .config import ActionConfig
from .world import Primitive, World


PAIR_KINDS = ("block_block", "block_table", "block_tool")
FEATURE_NAMES = ("mean_resisting_force_N", "peak_contact_force_N", "target_displacement_m")
# Predeclared Gaussian feature noise/model-mismatch floors, not fitted to truth.
DEFAULT_FEATURE_NOISE = (0.10, 0.15, 0.0002)
UTILITY_DEFINITION = (
    "100 * removal_success - 100 * collapse - 50 * unsafe_or_infeasible_failure "
    "- 1000 * peak_neighbor_displacement_m - 0.1 * peak_contact_force_N; "
    "runtime excluded; utilities within 0.05 are tied by default"
)


@dataclass(frozen=True)
class FrictionModel:
    """Effective sliding/torsional/rolling coefficients of all three pairs."""
    name: str
    block_block: tuple[float, float, float]
    block_table: tuple[float, float, float]
    block_tool: tuple[float, float, float]

    def __post_init__(self):
        if not self.name:
            raise ValueError("A friction model needs a name")
        for kind in PAIR_KINDS:
            values = getattr(self, kind)
            if len(values) != 3 or any(not math.isfinite(v) or v < 0 for v in values):
                raise ValueError(f"{kind} must contain three finite nonnegative coefficients")

    @classmethod
    def from_dict(cls, values: dict) -> FrictionModel:
        return cls(values["name"], *(tuple(values[k]) for k in PAIR_KINDS))


def clone_world(world: World) -> World:
    """Fork the current exact world without resetting or mutating its episode.

    MuJoCo supports deep copying both MjModel and MjData. Python's shared-copy
    memo preserves ownership links (scene.model and driver.model). A new reset
    generation deliberately prevents users interchanging WorldState objects.
    The current state, controller, episode references and history are copied.
    """
    world._require_reset()
    if world._busy:
        raise RuntimeError("Cannot fork a running primitive")
    memo = {} if world.last_experiment is None else {id(world.last_experiment): None}
    clone = copy.deepcopy(world, memo)
    clone._generation = uuid.uuid4().hex
    clone.last_experiment = None
    if clone.model is world.model or clone.data is world.data:
        raise RuntimeError("MuJoCo copy unexpectedly shared mutable simulator state")
    if clone.driver.model is not clone.model or clone.scene.model is not clone.model:
        raise RuntimeError("World copy lost simulator ownership links")
    return clone


def set_friction(world: World, model: FrictionModel) -> None:
    """Change only explicit contact pairs on an isolated forecast world.

    Re-derive contacts under the hypothesis while retaining every integration
    input, including solver warm start. Mass, geometry, poses and robot base
    remain the measured assembly used by the live world.
    """
    snapshot = world.save_state()
    for index in range(world.model.npair):
        names = [world.model.geom(int(g)).name for g in
                 (world.model.pair_geom1[index], world.model.pair_geom2[index])]
        blocks = sum(name.startswith("block_") for name in names)
        if blocks == 2:
            kind = "block_block"
        elif blocks == 1 and set(names) & {"table", "floor"}:
            kind = "block_table"
        elif blocks == 1:
            kind = "block_tool"
        else:
            continue
        sliding, torsional, rolling = getattr(model, kind)
        world.model.pair_friction[index] = (sliding, sliding, torsional, rolling, rolling)
    world.scene_config = replace(
        world.scene_config,
        **{f"{kind}_friction": getattr(model, kind) for kind in PAIR_KINDS},
        block_friction=None, table_friction=None, pusher_friction=None,
    )
    world.scene.metadata["scene_config"] = asdict(world.scene_config)
    world.scene.metadata["contact_parameters"]["friction"] = {
        kind: list(getattr(model, kind)) for kind in PAIR_KINDS
    }
    world.restore_state(snapshot)


def utility(metrics: dict) -> float:
    """Fixed scalar objective used by every model and evaluation-only oracle."""
    terminal = metrics.get("termination_reason") in {
        "collision_abort", "numerical_failure", "disturbance_abort", "transit_failed",
        "withdrawal_failed", "withdrawal_timeout", "recovery_required", "trajectory_rejected",
    }
    return float(100 * bool(metrics.get("success"))
                 - 100 * bool(metrics.get("collapse")) - 50 * terminal
                 - 1000 * metrics.get("peak_neighbor_displacement_m", 0.0)
                 - 0.1 * metrics.get("peak_contact_force_N", 0.0))


def _weights(values, count: int) -> np.ndarray:
    weights = np.asarray(values, dtype=float)
    if (weights.shape != (count,) or not np.all(np.isfinite(weights))
            or np.any(weights < 0) or weights.sum() <= 0):
        raise ValueError("Weights must be finite, nonnegative, and sum to a positive value")
    return weights / weights.sum()


def rank_predictions(predictions: list[list[dict]], weights, *, tie_tolerance: float = .05) -> dict:
    """Rank expected physical-rollout utilities, retaining explicit ties."""
    if not predictions or not predictions[0]:
        raise ValueError("At least one model and candidate are required")
    if not math.isfinite(tie_tolerance) or tie_tolerance < 0:
        raise ValueError("tie_tolerance must be finite and nonnegative")
    weights = _weights(weights, len(predictions))
    ids = [r["candidate_id"] for r in predictions[0]]
    if len(set(ids)) != len(ids):
        raise ValueError("Candidate IDs must be unique")
    if any([r["candidate_id"] for r in records] != ids for records in predictions):
        raise ValueError("Every hypothesis must evaluate the same ordered candidates")
    values = np.array([[utility(r["metrics"]) for r in records] for records in predictions])
    expected = weights @ values
    order = sorted(range(len(ids)), key=lambda i: (-expected[i], ids[i]))
    groups: list[list[str]] = []
    group_score = None
    for index in order:
        if group_score is None or group_score - expected[index] > tie_tolerance:
            groups.append([])
            group_score = expected[index]
        groups[-1].append(ids[index])
    return {
        "candidate_utilities": {name: float(score) for name, score in zip(ids, expected)},
        "rank_groups": groups, "preferred_candidates": groups[0],
        # A reproducible deployment choice; preferred sets determine conclusions.
        "selected_candidate": sorted(groups[0])[0],
        "weights": weights.tolist(), "tie_tolerance": tie_tolerance,
        "utility_definition": UTILITY_DEFINITION,
    }


def ranking_comparison(first: dict, second: dict, oracle: dict) -> dict:
    ids = sorted(first["candidate_utilities"])
    if set(ids) != set(second["candidate_utilities"]) or set(ids) != set(oracle["candidate_utilities"]):
        raise ValueError("Rankings must cover the same candidates")
    def rank_map(ranking):
        return {name: group for group, members in enumerate(ranking["rank_groups"]) for name in members}
    a, b = rank_map(first), rank_map(second)
    strict_reversals = sum((a[x] - a[y]) * (b[x] - b[y]) < 0
                           for i, x in enumerate(ids) for y in ids[i + 1:])
    optimum = max(oracle["candidate_utilities"].values())
    regret = lambda ranking: optimum - oracle["candidate_utilities"][ranking["selected_candidate"]]
    return {
        "preferred_sets_differ": set(first["preferred_candidates"]) != set(second["preferred_candidates"]),
        "preferred_sets_disjoint": not bool(set(first["preferred_candidates"]) & set(second["preferred_candidates"])),
        "selected_candidate_changed": first["selected_candidate"] != second["selected_candidate"],
        "strict_pairwise_reversals": strict_reversals,
        "first_oracle_regret": float(regret(first)), "second_oracle_regret": float(regret(second)),
    }


def _forecast(world: World, candidates: list[ActionConfig], physics: FrictionModel | None,
              assembly_id: str) -> list[dict]:
    sandbox = clone_world(world)
    if physics is not None:
        set_friction(sandbox, physics)
    return evaluate_candidates(sandbox, candidates, sandbox.save_state(), assembly_id=assembly_id)


def compare_rankings(world: World, candidates: list[ActionConfig], nominal: FrictionModel,
                     ensemble: list[FrictionModel], prior=None, *, assembly_id="",
                     tie_tolerance=.05) -> dict:
    """Nominal/ensemble forecasts plus a separately labelled truth oracle."""
    if not ensemble or len({m.name for m in ensemble}) != len(ensemble):
        raise ValueError("Use a nonempty ensemble with unique hypothesis names")
    weights = _weights(np.ones(len(ensemble)) if prior is None else prior, len(ensemble))
    before = snapshot_digest(world.save_state())
    # Build model predictions without access to oracle outcomes.
    forecasts = [_forecast(world, candidates, model, assembly_id) for model in ensemble]
    matches = [i for i, model in enumerate(ensemble)
               if all(getattr(model, k) == getattr(nominal, k) for k in PAIR_KINDS)]
    nominal_forecast = forecasts[matches[0]] if matches else _forecast(world, candidates, nominal, assembly_id)
    nominal_ranking = rank_predictions([nominal_forecast], [1], tie_tolerance=tie_tolerance)
    ensemble_ranking = rank_predictions(forecasts, weights, tie_tolerance=tie_tolerance)
    # Deliberately computed only after both decision rankings are finalized.
    truth = _forecast(world, candidates, None, assembly_id)
    oracle_ranking = rank_predictions([truth], [1], tie_tolerance=tie_tolerance)
    after = snapshot_digest(world.save_state())
    if before != after:
        raise RuntimeError("A forecast changed the live assembly")
    return {
        "initial_state_sha256": before, "live_state_preserved": before == after,
        "nominal": nominal_ranking, "ensemble": ensemble_ranking,
        "evaluation_only_oracle": oracle_ranking,
        "comparison": ranking_comparison(nominal_ranking, ensemble_ranking, oracle_ranking),
        "nominal_rollouts": nominal_forecast,
        "ensemble_rollouts": {m.name: rows for m, rows in zip(ensemble, forecasts)},
        "evaluation_only_oracle_rollouts": truth,
    }


def probe_features(result: dict, trace: list[dict]) -> np.ndarray:
    active = [r for r in trace if r.get("stage") in {"probe", "push"}]
    mean_force = float(np.mean([r["resisting_force_N"] for r in active])) if active else 0.0
    return np.asarray([mean_force, result.get("peak_contact_force_N", 0.0),
                       result.get("target_displacement_m", 0.0)], dtype=float)


def update_weights(prior, predicted_features, observed_features, *, noise=DEFAULT_FEATURE_NOISE,
                   use_observations: bool = True) -> np.ndarray:
    """Independent Gaussian feature likelihood with a stated mismatch floor."""
    predictions = np.asarray(predicted_features, dtype=float)
    weights = _weights(prior, len(predictions))
    if not use_observations:
        return weights.copy()
    observed, sigma = np.asarray(observed_features, dtype=float), np.asarray(noise, dtype=float)
    if predictions.ndim != 2 or predictions.shape[1:] != observed.shape or sigma.shape != observed.shape:
        raise ValueError("Probe feature/noise dimensions do not match")
    if not np.all(np.isfinite(predictions)) or not np.all(np.isfinite(observed)) or not np.all(np.isfinite(sigma)) or np.any(sigma <= 0):
        raise ValueError("Probe features must be finite and noise floors positive")
    log_weight = np.full(len(weights), -np.inf)
    positive = weights > 0
    log_weight[positive] = np.log(weights[positive]) - .5 * np.sum(
        ((predictions[positive] - observed) / sigma) ** 2, axis=1)
    posterior = np.exp(log_weight - np.max(log_weight))
    return posterior / posterior.sum()


def compare_probe(world: World, candidates: list[ActionConfig], probe: ActionConfig,
                  ensemble: list[FrictionModel], prior=None, *, assembly_id="",
                  noise=DEFAULT_FEATURE_NOISE, tie_tolerance=.05) -> dict:
    """Execute one fixed probe; compare observing vs ignoring its measurements.

    Both branches start from the same post-probe-and-withdrawal integration
    and controller state. Withdrawal is necessary before changing targets.
    Forecast probes run before the physical probe, on isolated model copies.
    Model predictions are conditioned on the *same* observed post-probe state
    in both branches; only belief weights differ. Candidate alternatives are
    controlled rollouts. The passed live World retains the probe and retreat.
    """
    if not ensemble or len({m.name for m in ensemble}) != len(ensemble):
        raise ValueError("Use a nonempty ensemble with unique hypothesis names")
    weights = _weights(np.ones(len(ensemble)) if prior is None else prior, len(ensemble))
    pre_probe = world.save_state()
    predictions, predicted_results = [], []
    for physics in ensemble:
        sandbox = clone_world(world)
        set_friction(sandbox, physics)
        result = sandbox.execute(Primitive("probe", probe))
        trace = sandbox.last_experiment.rows if sandbox.last_experiment is not None else []
        predictions.append(probe_features(result, trace))
        predicted_results.append({"model": physics.name, "termination_reason": result["termination_reason"],
                                  "features": predictions[-1].tolist()})
    # This is the sole physical probe on the live episode. No restore follows.
    probe_result = world.execute(Primitive("probe", probe))
    trace = world.last_experiment.rows if world.last_experiment is not None else []
    observed = probe_features(probe_result, trace)
    probe_end = world.save_state()
    before_hash, probe_end_hash = snapshot_digest(pre_probe), snapshot_digest(probe_end)
    result = {
        "probe": asdict(probe), "probe_result": probe_result,
        "pre_probe_state_sha256": before_hash, "probe_end_state_sha256": probe_end_hash,
        "post_probe_state_sha256": probe_end_hash,
        "physical_probe_changed_state": before_hash != probe_end_hash,
        "feature_names": FEATURE_NAMES, "observed_features": observed.tolist(),
        "noise_floor": list(noise), "predicted_probe_features": predicted_results,
        "prior_weights": weights.tolist(),
        "likelihood": "Independent Gaussian residuals on mean resisting force, peak force, displacement; fixed noise floors",
    }
    if world.status != "ready" or probe_result["termination_reason"] != "probe_complete":
        result.update(comparison_status="probe_rejected_or_failed", reason=probe_result["termination_reason"])
        return result
    # A held probe is still in contact with its target. Retreat physically on
    # the same live episode so candidate changes are not rejected merely for
    # touching the previously probed block. Both branches inherit this exact
    # common retreat and its physical effects; no pre-probe state is restored.
    withdrawal = world.execute(Primitive("withdraw"))
    post_probe = world.save_state()
    after_hash = snapshot_digest(post_probe)
    result.update(withdrawal_result=withdrawal, post_probe_state_sha256=after_hash,
                  branch_start_state_sha256=after_hash)
    if world.status != "ready" or not withdrawal.get("withdrawal_complete", False):
        result.update(comparison_status="withdrawal_failed", reason=withdrawal["termination_reason"])
        return result
    candidates, candidate_checks = check_candidates(world, candidates)
    result["post_probe_candidate_checks"] = candidate_checks
    result["compared_candidate_ids"] = [f"{action.target}:{action.side}" for action in candidates]
    if not candidates:
        result.update(comparison_status="no_feasible_post_probe_candidate",
                      reason="All candidate approaches rejected from the common post-withdrawal state")
        return result
    updated = update_weights(weights, predictions, observed, noise=noise)
    ignored = update_weights(weights, predictions, observed, noise=noise, use_observations=False)
    # These explicit forks contain the same real physical loosening and the
    # same controller/reference state; neither is the pre-probe assembly.
    update_branch, ignore_branch = clone_world(world), clone_world(world)
    update_hash = snapshot_digest(update_branch.save_state())
    ignore_hash = snapshot_digest(ignore_branch.save_state())
    if update_hash != after_hash or ignore_hash != after_hash:
        raise RuntimeError("Matched branches did not retain the same physical probe effects")
    # Identical branch state means each hypothesis rollout can be reused; the
    # update vs ignore comparison changes weights only, not simulated physics.
    forecasts = [_forecast(update_branch, candidates, model, assembly_id) for model in ensemble]
    updated_rank = rank_predictions(forecasts, updated, tie_tolerance=tie_tolerance)
    ignored_rank = rank_predictions(forecasts, ignored, tie_tolerance=tie_tolerance)
    # True simulation parameters appear solely in this evaluation-only pass.
    oracle_forecasts = _forecast(ignore_branch, candidates, None, assembly_id)
    oracle_rank = rank_predictions([oracle_forecasts], [1], tie_tolerance=tie_tolerance)
    truth_by_id = {r["candidate_id"]: r for r in oracle_forecasts}
    if snapshot_digest(world.save_state()) != after_hash:
        raise RuntimeError("Comparison reset or modified the live post-probe world")
    result.update(
        comparison_status="complete", posterior_weights=updated.tolist(),
        ignored_weights=ignored.tolist(), updated=updated_rank, ignored=ignored_rank,
        evaluation_only_oracle=oracle_rank,
        comparison=ranking_comparison(ignored_rank, updated_rank, oracle_rank),
        branch_initial_state_sha256={"updates_observations": update_hash, "ignores_observations": ignore_hash},
        identical_physical_probe_effects=True, live_world_remains_post_probe=True,
        ensemble_post_probe_rollouts={m.name: rows for m, rows in zip(ensemble, forecasts)},
        evaluation_only_oracle_post_probe_rollouts=oracle_forecasts,
        branch_selected_outcomes={"updates_observations": truth_by_id[updated_rank["selected_candidate"]],
                                  "ignores_observations": truth_by_id[ignored_rank["selected_candidate"]]},
    )
    return result
