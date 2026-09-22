"""Physics-based uncertainty and matched post-probe counterfactual evidence."""
from dataclasses import replace

import numpy as np
import pytest

from fr_jenga.benchmark import snapshot_digest
from fr_jenga.config import ActionConfig, SceneConfig
from fr_jenga.information import (
    FrictionModel, clone_world, compare_probe, compare_rankings, rank_predictions,
    ranking_comparison, set_friction, update_weights, utility,
)
from fr_jenga.world import Primitive, World


def model(name, friction):
    return FrictionModel(name, (friction, .005, .0001),
                         (friction, .005, .0001), (.3, .001, .0001))


def records(successes, force=1):
    return [{"candidate_id": name, "metrics": {"success": success,
              "collapse": False, "peak_contact_force_N": force,
              "peak_neighbor_displacement_m": 0., "termination_reason": "travel_limit"}}
            for name, success in successes.items()]


@pytest.mark.parametrize("robot", [False, True])
def test_fork_preserves_full_integration_and_controller_without_sharing_mutability(robot):
    live = World(SceneConfig(), robot=robot)
    live.execute(Primitive("probe", ActionConfig()))
    live.data.qacc_warmstart[:] += .0001
    live.data.qfrc_applied[:] = .003
    saved = live.save_state()
    fork = clone_world(live)
    assert fork._generation != live._generation
    assert snapshot_digest(fork.save_state()) == snapshot_digest(saved)
    assert fork._context["reference"] == saved.context["reference"]
    fork.data.qpos[0] += .01
    fork.driver.reference_for_test = .02
    np.testing.assert_array_equal(live.save_state().integration_state, saved.integration_state)
    assert not hasattr(live.driver, "reference_for_test")
    with pytest.raises(ValueError, match="different world"):
        fork.restore_state(saved)


def test_friction_hypothesis_changes_actual_contacts_without_state_change():
    live = World(SceneConfig(), robot=False)
    sandbox = clone_world(live)
    original = live.model.pair_friction.copy()
    before = snapshot_digest(sandbox.save_state())
    set_friction(sandbox, model("high", .85))
    assert snapshot_digest(sandbox.save_state()) == before
    np.testing.assert_array_equal(live.model.pair_friction, original)
    table = sandbox.model.geom("table").id
    contacts = [c for c in sandbox.data.contact if table in (c.geom1, c.geom2)]
    assert contacts
    assert all(c.friction[0] == pytest.approx(.85) for c in contacts)
    assert sandbox.scene_config.block_table_friction[0] == .85
    sandbox.execute(Primitive("probe", ActionConfig()))
    live.execute(Primitive("probe", ActionConfig()))
    assert sandbox.last_experiment.peak_force > live.last_experiment.peak_force * 1.2


def test_rankings_use_expected_physical_utilities_and_explicit_ties():
    low = records({"a": True, "b": False, "c": True})
    high = records({"a": False, "b": True, "c": False})
    nominal = rank_predictions([low], [1])
    uncertain = rank_predictions([low, high], [.2, .8])
    oracle = rank_predictions([high], [1])
    assert set(nominal["preferred_candidates"]) == {"a", "c"}
    assert uncertain["preferred_candidates"] == ["b"]
    comparison = ranking_comparison(nominal, uncertain, oracle)
    assert comparison["preferred_sets_disjoint"]
    assert comparison["first_oracle_regret"] == pytest.approx(100)
    assert comparison["second_oracle_regret"] == 0
    assert comparison["strict_pairwise_reversals"] == 2
    with pytest.raises(ValueError, match="same ordered"):
        rank_predictions([low, high[::-1]], [.5, .5])


def test_ignored_observations_do_not_update_prior_even_for_incompatible_features():
    prior = [.25, .75]
    predictions = [[.1, .15, .001], [.6, .7, .0003]]
    observed = predictions[1]
    updated = update_weights(prior, predictions, observed)
    ignored = update_weights(prior, predictions, observed, use_observations=False)
    assert updated[1] > .999
    np.testing.assert_array_equal(ignored, prior)
    other = update_weights(prior, predictions, [999., 999., 999.], use_observations=False)
    np.testing.assert_array_equal(other, prior)
    with pytest.raises(ValueError, match="positive"):
        update_weights(prior, predictions, observed, noise=[0, 1, 1])


def test_real_probe_comparison_retains_identical_physical_effects_and_live_episode():
    live = World(SceneConfig(), robot=False)
    initial = live.observe()["block_poses"]["block_00_1"]["position_m"].copy()
    live_generation = live._generation
    hypotheses = [model("low", .1), model("high", .7)]
    candidate = ActionConfig(speed=.02, max_travel=.01, settle_time=.1)
    result = compare_probe(live, [candidate, replace(candidate, side="+x")],
                           replace(candidate, probe_travel=.001), hypotheses)
    assert result["comparison_status"] == "complete"
    assert result["identical_physical_probe_effects"]
    assert set(result["branch_initial_state_sha256"].values()) == {result["post_probe_state_sha256"]}
    assert result["post_probe_state_sha256"] != result["pre_probe_state_sha256"]
    assert result["post_probe_state_sha256"] == snapshot_digest(live.save_state())
    assert result["live_world_remains_post_probe"]
    np.testing.assert_array_equal(result["ignored_weights"], [.5, .5])
    assert len(live.history) == 2
    assert [entry["primitive"] for entry in live.history] == ["probe", "withdraw"]
    assert result["withdrawal_result"]["withdrawal_complete"]
    assert result["probe_end_state_sha256"] != result["branch_start_state_sha256"]
    assert result["compared_candidate_ids"] == ["block_00_1:-x"]
    rejected = [row for row in result["post_probe_candidate_checks"] if not row["feasible"]]
    assert [row["candidate_id"] for row in rejected] == ["block_00_1:+x"]
    assert live._generation == live_generation
    moved = live.observe()["block_poses"]["block_00_1"]["position_m"] - initial
    assert moved[0] > .0005
    for rows in result["ensemble_post_probe_rollouts"].values():
        assert rows[0]["initial_state_sha256"] == result["post_probe_state_sha256"]


def test_oracle_parameters_do_not_leak_into_nominal_or_prior_rankings():
    # Identical initial states at rest under two truth parameters; forecast
    # physics override both truths. The isolated oracle alone should change.
    first = World(SceneConfig(), robot=False)
    second = clone_world(first)
    set_friction(second, model("truth_high", .9))
    candidate = ActionConfig(speed=.02, max_travel=.006, settle_time=.1)
    hypotheses = [model("low", .1), model("high", .6)]
    nominal = model("nominal", .4)
    first_result = compare_rankings(first, [candidate], nominal, hypotheses)
    second_result = compare_rankings(second, [candidate], nominal, hypotheses)
    assert first_result["live_state_preserved"] and second_result["live_state_preserved"]
    assert first_result["nominal"] == second_result["nominal"]
    assert first_result["ensemble"] == second_result["ensemble"]
    oracle_first = first_result["evaluation_only_oracle_rollouts"][0]["metrics"]["peak_contact_force_N"]
    oracle_second = second_result["evaluation_only_oracle_rollouts"][0]["metrics"]["peak_contact_force_N"]
    assert oracle_second > oracle_first * 1.2


def test_unsuccessful_physical_probe_is_recorded_without_rewinding_or_recommending():
    live = World(SceneConfig(), robot=False)
    before = snapshot_digest(live.save_state())
    probe = ActionConfig(force_limit=.005, probe_travel=.001, max_travel=.005)
    result = compare_probe(live, [ActionConfig(max_travel=.005)], probe, [model("nominal", .4)])
    assert result["comparison_status"] == "probe_rejected_or_failed"
    assert result["reason"] == "force_limited_abort"
    assert "updated" not in result and "branch_selected_outcomes" not in result
    assert len(live.history) == 1
    assert snapshot_digest(live.save_state()) == result["post_probe_state_sha256"]
    assert snapshot_digest(live.save_state()) != before


def test_shared_fr3_withdrawal_allows_an_unprobed_target_after_the_same_probe():
    live = World(SceneConfig(scene="stack", layers=3), robot=True)
    action = ActionConfig(target="block_00_0", speed=.02, max_travel=.004, settle_time=.2)
    other = replace(action, target="block_00_1")
    start = live.observe()["block_poses"][action.target]["position_m"].copy()
    result = compare_probe(live, [action, other], action, [model("nominal", .4)])
    assert result["comparison_status"] == "complete"
    assert result["withdrawal_result"]["withdrawal_complete"]
    assert result["probe_end_state_sha256"] != result["branch_start_state_sha256"]
    assert result["branch_start_state_sha256"] == snapshot_digest(live.save_state())
    assert set(result["branch_initial_state_sha256"].values()) == {result["branch_start_state_sha256"]}
    truth = {r["candidate_id"]: r for r in result["evaluation_only_oracle_post_probe_rollouts"]}
    assert truth["block_00_1:-x"]["metrics"]["termination_reason"] == "travel_limit"
    assert live.observe()["block_poses"][action.target]["position_m"][0] > start[0] + .0005
    assert [entry["primitive"] for entry in live.history] == ["probe", "withdraw"]


def test_failed_shared_withdrawal_blocks_comparison_and_leaves_recovery_state(monkeypatch):
    live = World(SceneConfig(), robot=False)
    execute = World.execute
    def collision_on_withdrawal(world, primitive, **kwargs):
        result = execute(world, primitive, **kwargs)
        if world is live and isinstance(primitive, Primitive) and primitive.kind == "withdraw":
            world.status = "collision_abort"
            result.update(termination_reason="collision_abort", withdrawal_complete=False)
            world.history[-1].update(result)
        return result
    monkeypatch.setattr(World, "execute", collision_on_withdrawal)
    result = compare_probe(live, [ActionConfig(max_travel=.005)], ActionConfig(), [model("nominal", .4)])
    assert result["comparison_status"] == "withdrawal_failed"
    assert result["reason"] == "collision_abort"
    assert live.status == "collision_abort"
    assert "updated" not in result and "branch_selected_outcomes" not in result
    assert len(live.history) == 2
    assert result["branch_start_state_sha256"] == snapshot_digest(live.save_state())
    with pytest.raises(RuntimeError, match="collision_abort"):
        live.execute(ActionConfig())


def test_infeasible_forecast_does_not_outscore_a_safe_force_limited_abort():
    rejected = {"success": False, "collapse": False, "termination_reason": "trajectory_rejected",
                "peak_contact_force_N": 0., "peak_neighbor_displacement_m": 0.}
    force_limited = {**rejected, "termination_reason": "force_limited_abort", "peak_contact_force_N": .8}
    assert utility(rejected) == -50.
    assert utility(force_limited) > utility(rejected)
