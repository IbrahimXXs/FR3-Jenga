"""Sequential FR3 primitives keep one mounting pose and one physical tower."""

import numpy as np

from fr_jenga.config import ActionConfig, SceneConfig
from fr_jenga.world import Primitive, World


def test_robot_probes_two_targets_with_physical_withdrawal_and_world_continuity():
    world = World(SceneConfig(scene="stack"), robot=True)
    assert world.status == "ready"
    model, data = world.model, world.data
    base_position = model.body("base").pos.copy()
    base_quaternion = model.body("base").quat.copy()
    table_position = model.geom("table").pos.copy()
    initial = world.observe()
    first_target = "block_00_0"
    first_initial = initial["block_poses"][first_target]["position_m"]

    first = world.execute(Primitive("probe", ActionConfig(target=first_target)))
    assert first["termination_reason"] == "probe_complete"
    assert not first["withdrawal_complete"]
    assert first["target_displacement_m"] > .0005
    assert len(first["transit"]) > 2
    assert first["transit"][-1]["time_s"] > first["transit"][0]["time_s"]
    # A free-space target change must not disturb the assembly before contact.
    assert max(row["max_block_motion_m"] for row in first["transit"]) < .00001
    after_probe = world.observe()
    assert after_probe["time_s"] > initial["time_s"]
    assert np.linalg.norm(after_probe["block_poses"][first_target]["position_m"] - first_initial) > .0005

    withdrew = world.execute(Primitive("withdraw"))
    assert withdrew["termination_reason"] == "withdrawal_complete"
    assert withdrew["withdrawal_complete"]
    after_withdrawal = world.observe()
    # Retraction does not restore the block's pre-probe position.
    assert after_withdrawal["block_poses"][first_target]["position_m"][0] - first_initial[0] > .0005

    second = world.execute(Primitive("probe", ActionConfig(target="block_00_1")))
    assert second["termination_reason"] == "probe_complete"
    assert second["target_displacement_m"] > .0005
    assert second["transit"][0]["time_s"] == after_withdrawal["time_s"]
    assert world.observe()["block_poses"][first_target]["position_m"][0] - first_initial[0] > .0005
    assert world.status == "ready"
    assert world.model is model and world.data is data
    np.testing.assert_array_equal(model.body("base").pos, base_position)
    np.testing.assert_array_equal(model.body("base").quat, base_quaternion)
    np.testing.assert_array_equal(model.geom("table").pos, table_position)
    assert len(world.history) == 3


def test_robot_post_probe_snapshot_replays_same_withdrawal():
    world = World(SceneConfig(), robot=True)
    result = world.execute(Primitive("probe", ActionConfig()))
    assert result["termination_reason"] == "probe_complete"
    saved = world.save_state()
    first = world.execute(Primitive("withdraw"))
    first_end = world.save_state()
    assert first["termination_reason"] == "withdrawal_complete"
    world.restore_state(saved)
    np.testing.assert_array_equal(world.save_state().integration_state, saved.integration_state)
    second = world.execute(Primitive("withdraw"))
    second_end = world.save_state()
    assert second["termination_reason"] == first["termination_reason"]
    np.testing.assert_allclose(second_end.integration_state, first_end.integration_state, atol=1e-12, rtol=0)
    np.testing.assert_allclose(second_end.controller["last_cartesian_force"],
                               first_end.controller["last_cartesian_force"], atol=1e-12, rtol=0)


def test_rejected_robot_face_preserves_live_physics():
    world = World(SceneConfig(), robot=True)
    saved = world.save_state()
    result = world.execute(Primitive("probe", ActionConfig(side="+x")))
    assert result["termination_reason"] == "trajectory_rejected"
    assert not result["action_started"]
    after = world.save_state()
    np.testing.assert_array_equal(after.integration_state, saved.integration_state)
    assert after.generation == saved.generation
    assert world.status == "ready"
