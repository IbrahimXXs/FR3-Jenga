"""Counterfactual integrity and experiment-population checks for the pilot."""
import hashlib

import numpy as np
import pytest

from fr_jenga.benchmark import (candidate_metrics, check_candidates, evaluate_candidates,
                                sample_scene, snapshot_digest, _candidate_worker)
from fr_jenga.config import ActionConfig, SceneConfig
from fr_jenga.world import World


def test_counterfactual_candidates_restore_identical_continuation_and_forces():
    world = World(SceneConfig(), robot=False)
    state = world.save_state()
    action = ActionConfig(probe_only=True)
    rows = evaluate_candidates(world, [action, action], state, include_traces=True)
    assert snapshot_digest(world.save_state()) == snapshot_digest(state)
    assert rows[0]["initial_state_sha256"] == rows[1]["initial_state_sha256"]
    assert rows[0]["metrics"]["termination_reason"] == "probe_complete"
    for key in ("target_displacement_m", "peak_contact_force_N", "peak_neighbor_displacement_m"):
        assert rows[0]["result"][key] == rows[1]["result"][key]
    first = [[row["time_s"], row["contact_force_norm_N"]] for row in rows[0]["trace"]]
    second = [[row["time_s"], row["contact_force_norm_N"]] for row in rows[1]["trace"]]
    assert np.array_equal(first, second)


def test_failed_candidate_does_not_contaminate_next_comparison():
    world = World(SceneConfig(), robot=False)
    state = world.save_state()
    rows = evaluate_candidates(world, [ActionConfig(side="+x"), ActionConfig(probe_only=True)], state)
    assert rows[0]["metrics"]["termination_reason"] == "trajectory_rejected"
    assert rows[1]["metrics"]["termination_reason"] == "probe_complete"
    assert world.history == []


def test_evaluation_restores_snapshot_after_callback_error():
    world = World(SceneConfig(), robot=False)
    state = world.save_state()
    def error(_):
        raise RuntimeError("Interrupted output")
    with pytest.raises(RuntimeError, match="Interrupted"):
        evaluate_candidates(world, [ActionConfig(probe_only=True)], state, on_record=error)
    assert snapshot_digest(world.save_state()) == snapshot_digest(state)


def test_fixed_rail_candidate_filter_records_rejection_without_execution():
    world = World(SceneConfig(), robot=False)
    candidates, checks = check_candidates(world, [ActionConfig(), ActionConfig(side="+x")])
    assert len(candidates) == 1
    assert checks[1]["reason"] == "outside_fixed_rail_track"
    assert not world.history


def test_seed_reproduces_explicit_geometry_and_pair_parameter_distribution():
    config = {"seed": 123, "scene": {"scene": "stack", "dimension_std": [1e-6, 1e-6, 5e-7],
                                     "mass_std": .001},
              "sliding_friction_ranges": {"block_block_friction": [.2, .65]}}
    first, repeat, next_ = sample_scene(config, 0), sample_scene(config, 0), sample_scene(config, 1)
    assert first == repeat
    assert first.seed != next_.seed
    assert first.block_block_friction != next_.block_block_friction
    assert first.mass_std > 0 and first.dimension_std[2] > 0


def test_transit_rejection_is_not_misclassified_as_removal():
    metrics = candidate_metrics({"termination_reason": "collision_abort", "termination_phase": "transit",
                                 "termination_detail": "unexpected contact", "success": False})
    assert not metrics["success"]
    assert metrics["rejection_reason"] == "unexpected contact"
    assert metrics["termination_phase"] == "transit"


def test_worker_clone_preserves_the_assembly_and_rejects_different_models():
    world = World(SceneConfig(), robot=True)
    state = world.save_state()
    model_hash = hashlib.sha256(world.scene.xml.encode()).hexdigest()
    check = _candidate_worker(world.scene_config, state, model_hash,
                              ActionConfig(side="+x"), "test", check_only=True)
    assert not check["feasible"]
    assert snapshot_digest(world.save_state()) == snapshot_digest(state)
    with pytest.raises(RuntimeError, match="different physical model"):
        _candidate_worker(world.scene_config, state, "wrong model hash",
                          ActionConfig(), "test", check_only=True)
