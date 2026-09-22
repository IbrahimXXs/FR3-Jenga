"""Persistent physical probes and explicit, deterministic counterfactuals."""

import copy

import mujoco
import numpy as np
import pytest

from fr_jenga.config import ActionConfig, SceneConfig
from fr_jenga.world import Primitive, World


def integration_state(world):
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(world.model, spec))
    mujoco.mj_getState(world.model, world.data, state, spec)
    return state


def target_position(world):
    return world.observe()["block_poses"]["block_00_1"]["position_m"].copy()


def test_real_probe_persists_through_explicit_withdrawal() -> None:
    world = World(SceneConfig(), robot=False)
    model, data = world.model, world.data
    initial = target_position(world)
    initialization = copy.deepcopy(world.initialization_report)
    probe = world.execute(Primitive("probe", ActionConfig()))
    probed = target_position(world)
    assert probe["termination_reason"] == "probe_complete"
    assert not probe["withdrawal_complete"] and not probe["settling_completed"]
    assert probed[0] - initial[0] > 0.0005
    assert world.observe()["time_s"] == pytest.approx(probe["simulation_time_s"])
    assert world.data is data and world.model is model

    withdrawal = world.execute(Primitive("withdraw"))
    after = target_position(world)
    assert withdrawal["termination_reason"] == "withdrawal_complete"
    assert withdrawal["withdrawal_complete"] and withdrawal["settling_completed"]
    assert after[0] - initial[0] > 0.0005  # No implicit pre-probe restore.
    assert abs(after[0] - probed[0]) < 0.00005
    assert withdrawal["simulation_time_s"] > probe["simulation_time_s"]
    assert all(event["stage"] != "initial_settle" for event in withdrawal["events"])
    assert world.initialization_report == initialization
    assert world.data is data and world.model is model
    assert len(world.history) == 2


def test_probe_then_push_removes_from_the_same_physical_assembly() -> None:
    world = World(SceneConfig(), robot=False)
    initial = target_position(world)
    world.execute(Primitive("probe", ActionConfig()))
    probed = target_position(world)
    time_after_probe = world.data.time
    result = world.execute(Primitive("push", ActionConfig()))
    assert result["termination_reason"] == "successful_removal"
    assert result["fully_removed"] and result["success"]
    # New action baselines describe the physically modified assembly. The
    # immutable initial extraction boundary still prevents redefining removal.
    assert world.last_experiment.initial_positions[0, 0] > initial[0] + 0.0005
    assert world.last_experiment.initial_positions[0, 0] >= probed[0] - 0.00001
    assert result["transit"][0]["time_s"] == pytest.approx(time_after_probe)
    assert result["simulation_time_s"] > time_after_probe
    assert target_position(world)[0] - initial[0] > 0.075
    assert "block_00_1" not in world.remaining_blocks
    assert world.valid_candidates() == []
    assert all(event["stage"] != "initial_settle" for event in result["events"])


def test_snapshot_restores_integration_inputs_and_controller_context() -> None:
    world = World(SceneConfig(), robot=False)
    world.execute(Primitive("probe", ActionConfig(force_limit=1.2)))
    world.data.qfrc_applied[0] = 0.002
    world.data.xfrc_applied[world.model.body("block_00_1").id, 1] = 0.003
    # Include nonzero solver history and controls; qpos/qvel-only snapshots
    # could pass a pose comparison while failing the actual continuation.
    world.data.qacc_warmstart[:] += np.linspace(0.001, 0.002, world.model.nv)
    world.data.ctrl[:] = 0.02
    snapshot = world.save_state()
    expected = integration_state(world)
    context = copy.deepcopy(world._context)
    ranges = world.model.actuator_forcerange.copy()
    history_count = len(world.history)
    world.data.qpos[0] += 0.02
    world.data.qvel[:] = 0.1
    world.data.qacc_warmstart[:] = -7
    world.data.qfrc_applied[:] = 0
    world.data.xfrc_applied[:] = 0
    world.data.ctrl[:] = -0.5
    world.driver.start_offset = 0.2
    world.driver.action = ActionConfig(force_limit=8)
    world.model.actuator_forcerange[:] = [-8, 8]
    world.model.actuator_ctrlrange[:] = [-8, 8]
    world._context = None
    world.remaining_blocks.clear()
    world.history.clear()
    world.status = "collapse"

    world.restore_state(snapshot)
    np.testing.assert_array_equal(integration_state(world), expected)
    np.testing.assert_array_equal(world.model.actuator_forcerange, ranges)
    np.testing.assert_array_equal(world.model.actuator_ctrlrange, snapshot.actuator_ctrlrange)
    assert world.driver.action.force_limit == 1.2
    assert world.driver.start_offset == snapshot.controller["start_offset"]
    assert world._context["reference"] == context["reference"]
    np.testing.assert_array_equal(world._context["start"], context["start"])
    np.testing.assert_array_equal(world._context["direction"], context["direction"])
    assert world._context["action"] == context["action"]
    assert world.remaining_blocks == {"block_00_1"}
    assert world.status == "ready"
    assert len(world.history) == history_count
    assert not snapshot.integration_state.flags.writeable


def test_restored_post_probe_branches_repeat_force_and_motion() -> None:
    world = World(SceneConfig(), robot=False)
    world.execute(Primitive("probe", ActionConfig()))
    snapshot = world.save_state()
    primitive = Primitive("push", ActionConfig(max_travel=0.004))
    first = world.execute(primitive)
    first_state = integration_state(world)
    first_trace = np.asarray([
        [row["time_s"], row["target_displacement_m"], row["contact_force_norm_N"]]
        for row in world.last_experiment.rows
    ])
    world.restore_state(snapshot)
    assert len(world.history) == 1
    second = world.execute(primitive)
    second_trace = np.asarray([
        [row["time_s"], row["target_displacement_m"], row["contact_force_norm_N"]]
        for row in world.last_experiment.rows
    ])
    assert first["termination_reason"] == second["termination_reason"] == "travel_limit"
    np.testing.assert_array_equal(integration_state(world), first_state)
    np.testing.assert_array_equal(first_trace, second_trace)
    assert len(world.history) == 2


def test_snapshot_cannot_be_restored_into_another_reset() -> None:
    world = World(SceneConfig(), robot=False)
    snapshot = world.save_state()
    world.reset(SceneConfig(seed=1))
    current = integration_state(world)
    with pytest.raises(ValueError, match="different world reset/model"):
        world.restore_state(snapshot)
    np.testing.assert_array_equal(integration_state(world), current)


def test_candidate_queries_and_rejected_actions_preserve_live_state() -> None:
    world = World(SceneConfig(), robot=False)
    world.execute(Primitive("probe", ActionConfig()))
    snapshot = world.save_state()
    candidates = world.valid_candidates(ActionConfig(max_travel=0.02))
    assert [(action.target, action.side) for action in candidates] == [("block_00_1", "-x")]
    rejected = world.check_action(ActionConfig(side="+x"))
    assert not rejected.feasible and rejected.reason == "outside_fixed_rail_track"
    np.testing.assert_array_equal(integration_state(world), snapshot.integration_state)
    assert len(world.history) == len(snapshot.history)

    result = world.execute(Primitive("push", ActionConfig(side="+x")))
    assert result["termination_reason"] == "trajectory_rejected"
    assert result["termination_phase"] == "feasibility"
    assert not result["action_started"]
    np.testing.assert_array_equal(integration_state(world), snapshot.integration_state)
    assert world._context["reference"] == snapshot.context["reference"]
    assert world.driver.start_offset == snapshot.controller["start_offset"]
    assert len(world.history) == len(snapshot.history) + 1


def test_fixed_rail_cannot_retarget_another_slot_or_layer() -> None:
    world = World(SceneConfig(scene="stack"), robot=False)
    candidates = world.valid_candidates(ActionConfig(max_travel=0.02))
    assert [(action.target, action.side) for action in candidates] == [("block_00_1", "-x")]
    assert not world.check_action(ActionConfig(target="block_00_0")).feasible
    assert not world.check_action(ActionConfig(target="block_01_1", side="-y")).feasible


def test_observations_are_copied_and_can_restrict_visible_blocks() -> None:
    world = World(SceneConfig(scene="stack"), robot=False)
    observation = world.observe(visible_blocks=["block_00_1"])
    initial = target_position(world)
    assert set(observation["block_poses"]) == {"block_00_1"}
    observation["block_poses"]["block_00_1"]["position_m"][:] = 99
    observation["tool_position_m"][:] = 99
    np.testing.assert_array_equal(target_position(world), initial)
    assert np.max(np.abs(world.observe()["tool_position_m"])) < 1
