"""Actual state machines under injected faults and physical transit disturbance."""
import copy

import mujoco
import numpy as np
import pytest

from fr_jenga.config import ActionConfig, SceneConfig
from fr_jenga.world import Primitive, World


@pytest.mark.parametrize("collision", [False, True])
def test_incomplete_withdrawal_requires_recovery_and_preserves_collision(monkeypatch, collision):
    world = World(SceneConfig(), robot=True)
    action = ActionConfig(settle_time=0)
    probe = world.execute(Primitive("probe", action))
    assert probe["termination_reason"] == "probe_complete"
    snapshot = world.save_state()
    command = world.driver.command
    hold_reference = world._context["reference"]
    # Real dynamics and withdrawal loop; inject a stuck controller and the
    # collision detector's input, reproducing the reported control-flow bug.
    monkeypatch.setattr(world.driver, "command", lambda data, reference, speed=0: command(data, hold_reference, 0))
    if collision:
        monkeypatch.setattr("fr_jenga.feasibility.unexpected_collisions", lambda *a, **k: ["synthetic robot contact"])
    result = world.execute(Primitive("withdraw"))
    expected = "collision_abort" if collision else "withdrawal_timeout"
    assert result["termination_reason"] == expected
    assert not result["withdrawal_complete"]
    assert result["withdrawal_status"] == "timed_out"
    assert result["recovery_required"]
    reasons = {event["reason"] for event in result["failure_events"]}
    assert "withdrawal_timeout" in reasons
    if collision:
        assert "collision_abort" in reasons
    assert world.status == expected
    with pytest.raises(RuntimeError, match="reset or explicitly restore"):
        world.execute(Primitive("push", action))
    assert world.valid_candidates() == []
    world.restore_state(snapshot)
    assert world.status == "ready" and not world.observe()["recovery_required"]


def test_physical_transit_disturbance_is_terminal_and_recorded():
    world = World(SceneConfig(scene="stack"), robot=False)
    probe = world.execute(Primitive("probe", ActionConfig()))
    assert probe["termination_reason"] == "probe_complete"
    reference = world.episode_reference_positions.copy()
    # An external force acts only once real stepping resumes during retreat
    # transit. No mocked monitor and no pose rewrite can create this outcome.
    world.data.xfrc_applied[world.model.body("block_02_0").id, 1] = 1.0
    result = world.execute(Primitive("push", ActionConfig()))
    assert result["termination_phase"] == "transit"
    assert result["termination_reason"] in {"collapse", "disturbance_abort"}
    assert result["recovery_required"] and world.status != "ready"
    assert result["transit_metrics"]["peak_block_displacement_m"] > 0.008
    assert result["episode"]["peak_non_target_displacement_m"] > 0.008
    assert result["transit"][-1]["time_s"] == pytest.approx(world.data.time)
    np.testing.assert_array_equal(reference, world.episode_reference_positions)
    with pytest.raises(RuntimeError):
        world.execute(Primitive("withdraw"))


@pytest.mark.parametrize("axis,offset,reason", [(0, 0.026, "disturbance_abort"), (2, -0.01, "collapse")])
def test_transit_checks_selected_target_against_episode_reference(axis, offset, reason):
    world = World(SceneConfig(scene="stack"), robot=False)
    body = world.model.body("block_00_1")
    address = world.model.jnt_qposadr[body.jntadr[0]]
    world.data.qpos[address + axis] += offset
    mujoco.mj_forward(world.model, world.data)
    # Even a transit that needs no motion must inspect all remaining blocks,
    # including the block the next action would otherwise exclude as target.
    check = world.check_action(ActionConfig())
    problem, trace = world._transit(check, ActionConfig())
    assert problem == reason
    assert world.failure_events[0]["phase"] == "transit"
    assert world.status == reason
    assert trace


def test_action_reference_precedes_transit_and_episode_state_restores(monkeypatch):
    world = World(SceneConfig(scene="stack"), robot=False)
    snapshot = world.save_state()
    episode_before = copy.deepcopy(world.episode_metrics())
    original_transit = world._transit
    block = world.model.body("block_02_0")
    address = world.model.jnt_qposadr[block.jntadr[0]]
    def inject_small_motion(check, action):
        # Controlled below-threshold disturbance at the transit/action
        # boundary: it must remain in both references and the peak metrics.
        problem, trace = original_transit(check, action)
        world.data.qpos[address] += 0.001
        mujoco.mj_forward(world.model, world.data)
        world._update_transit_metrics()
        world._monitor_episode("transit")
        return problem, trace
    monkeypatch.setattr(world, "_transit", inject_small_motion)
    result = world.execute(Primitive("probe", ActionConfig()))
    assert result["peak_neighbor_displacement_m"] >= 0.001 - 1e-9
    assert result["episode"]["peak_non_target_displacement_m"] >= 0.001 - 1e-9
    np.testing.assert_array_equal(world.last_experiment.baseline, snapshot.episode_state["reference_positions"])
    world.restore_state(snapshot)
    assert world.episode_metrics() == episode_before
    assert not world.failure_events
