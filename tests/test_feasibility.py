"""Fixed-mount reachability and collision filtering without world mutations."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from fr_jenga.config import ActionConfig, SceneConfig
from fr_jenga.feasibility import action_frame, check_trajectory, unexpected_collisions
from fr_jenga.fr3 import attach_fr3
from fr_jenga.scene import build_scene


def robot_scene(config=None):
    action = ActionConfig()
    scene, driver = attach_fr3(build_scene(config or SceneConfig(), action), action)
    data = mujoco.MjData(scene.model)
    driver.bind(data)
    return scene, data, driver


def integration_state(model, data):
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, state, spec)
    return state


def move_block(scene, data, name, position):
    joint = scene.model.joint(name + "_joint")
    address = int(joint.qposadr[0])
    data.qpos[address:address + 3] = position
    mujoco.mj_forward(scene.model, data)


def test_base_and_tower_mounts_are_independent_of_target_slot_and_face():
    config = SceneConfig(scene="stack", tower_xy=(.01, -.02), tower_yaw=.12,
                         robot_base_position=(-.72, .03, .45),
                         robot_base_quaternion=(np.cos(.15), 0, 0, np.sin(.15)))
    expected_blocks = None
    for action in (ActionConfig(), ActionConfig(side="+x"),
                   ActionConfig(target="block_00_0"),
                   ActionConfig(target="block_01_2", side="+y")):
        scene, _ = attach_fr3(build_scene(config, action), action)
        np.testing.assert_allclose(scene.model.body("base").pos, config.robot_base_position)
        np.testing.assert_allclose(scene.model.body("base").quat, config.robot_base_quaternion)
        assert scene.metadata["robot"]["base_position_m"] == list(config.robot_base_position)
        blocks = np.array([scene.model.body(name).pos for name in scene.block_names])
        if expected_blocks is None:
            expected_blocks = blocks
        np.testing.assert_array_equal(blocks, expected_blocks)


def test_candidate_check_preserves_integration_and_controller_state():
    scene, data, driver = robot_scene()
    data.time = .123
    data.qacc_warmstart[:] = .01
    data.qfrc_applied[:] = .002
    data.ctrl[:] = .003
    before = integration_state(scene.model, data)
    control_before = {key: value.copy() if isinstance(value, np.ndarray) else value
                      for key, value in vars(driver).items() if key != "model"}
    result = check_trajectory(scene, data, driver, ActionConfig())
    assert result.feasible
    assert result.approach_qpos and result.push_qpos and result.withdrawal_qpos
    np.testing.assert_array_equal(integration_state(scene.model, data), before)
    for key, value in control_before.items():
        np.testing.assert_equal(getattr(driver, key), value)
    # The whole commanded push is checked, followed by a return to standoff.
    scratch = mujoco.MjData(scene.model)
    mujoco.mj_copyData(scratch, scene.model, data)
    scratch.qpos[driver.qpos_indices] = result.push_qpos[-1]
    mujoco.mj_forward(scene.model, scratch)
    np.testing.assert_allclose(scratch.site_xpos[driver.site], result.start + .103 * result.direction, atol=3e-5)
    scratch.qpos[driver.qpos_indices] = result.withdrawal_qpos[-1]
    mujoco.mj_forward(scene.model, scratch)
    np.testing.assert_allclose(scratch.site_xpos[driver.site], result.start, atol=3e-5)


def test_fixed_robot_rejects_opposite_face_but_reaches_adjacent_slot():
    scene, data, driver = robot_scene(SceneConfig(scene="stack"))
    assert check_trajectory(scene, data, driver, ActionConfig(target="block_00_0")).feasible
    far = check_trajectory(scene, data, driver, ActionConfig(side="+x"))
    assert not far.feasible and far.stage == "approach"
    assert far.reason == "unreachable" or "collision" in far.reason


def test_joint_transit_checks_intermediate_collisions():
    scene, data, driver = robot_scene(SceneConfig(scene="stack"))
    action = ActionConfig(target="block_00_0")
    assert check_trajectory(scene, data, driver, action).feasible
    # A small independent rigid body lies between, but clear of, both
    # neighboring-slot standoffs.  Checking only IK endpoints would miss it.
    gid = scene.model.geom("block_00_2_geom").id
    scene.model.geom_size[gid] = [.002, .002, .002]
    move_block(scene, data, "block_00_2", [-.07, -.0126, .4075])
    assert not unexpected_collisions(scene.model, data, action.target)
    result = check_trajectory(scene, data, driver, action)
    assert not result.feasible and result.stage == "approach"
    assert "block_00_2_geom / pusher_geom" in result.reason
    assert len(result.approach_qpos) > 0


def test_collision_filter_checks_full_push_and_includes_bracket():
    scene, data, driver = robot_scene()
    assert check_trajectory(scene, data, driver, ActionConfig()).feasible
    result = check_trajectory(scene, data, driver, ActionConfig(max_travel=.20))
    assert not result.feasible and result.stage == "push"
    assert "fr3_tool_bracket" in result.reason
    # A probe with that same maximum allowance checks only its requested
    # short stroke; it never authorizes the rejected full push.
    assert check_trajectory(scene, data, driver,
                            ActionConfig(max_travel=.20, probe_only=True)).feasible


def test_non_target_obstacle_blocks_full_push():
    scene, data, driver = robot_scene(SceneConfig(scene="stack"))
    move_block(scene, data, "block_00_2", [.09, 0, .4075])
    result = check_trajectory(scene, data, driver, ActionConfig())
    assert not result.feasible and result.stage == "push"
    assert "block_00_2_geom / pusher_geom" in result.reason


def test_action_frame_uses_post_probe_block_pose_and_retarget_does_not_teleport():
    scene, data, driver = robot_scene()
    move_block(scene, data, "block_00_1", [.008, -.001, .4075])
    action = replace(ActionConfig(), force_limit=.7)
    start, direction = action_frame(scene, data, action)
    np.testing.assert_allclose(start, [-.0325, -.001, .4075])
    state = integration_state(scene.model, data)
    driver.set_action(start, direction, action.force_limit)
    np.testing.assert_array_equal(integration_state(scene.model, data), state)
    assert driver.force_limit == .7
    driver.command(data, 10)
    assert np.linalg.norm(driver.last_cartesian_force) == pytest.approx(.7)
