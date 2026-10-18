import math

import numpy as np
import pytest

pytest.importorskip("ompl")

from fr_jenga.dual import DT, FR3_QD_MAX, build_trajectory, validate_trajectory  # noqa: E402
from fr_jenga.planner import plan_path_ompl  # noqa: E402
from fr_jenga.survey import HandConfig, SurveyConfig, SurveyWorld, real_tower_scene  # noqa: E402

START = np.array([-0.1106, -0.1469, 0.0341, -1.7525, 0.051, 1.5957, 0.8139])


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    config = SurveyConfig(scene=real_tower_scene(robot_base_position=(-0.6, 0.0, 0.4), tower_yaw=math.pi / 4), hand=HandConfig(enabled=True))
    return SurveyWorld(config, tmp_path_factory.mktemp("textures"))


def test_trajectory_is_rest_to_rest_and_within_speed_limits():
    path = [START, START + [0.3, 0.1, 0, 0, 0, 0, 0.5], START + [0.3, 0.4, 0, 0, 0.2, 0, 0.5]]
    traj = build_trajectory(path, speed=0.2)
    assert np.allclose(traj.q[0], path[0]) and np.allclose(traj.q[-1], path[-1])
    assert [np.allclose(traj.q[k], p) for k, p in zip(traj.knots, path)] == [True] * 3
    velocity = np.diff(traj.q, axis=0) / DT
    assert np.max(np.abs(velocity) / FR3_QD_MAX) <= 0.2 * 1.01
    for k in traj.knots[1:-1]:  # at rest at the waypoint
        assert np.max(np.abs(velocity[k - 1:k + 1])) < 1e-3 * 1000 * 0.05
    assert np.max(np.abs(np.diff(velocity, axis=0) / DT)) < 5.0  # rad/s^2, far below the robot's limit


def test_hand_blocks_poses_that_collide_and_virtual_tower_can_be_ignored(world):
    assert any("fh_" in c for c in world.collisions(START))  # hand overlaps the virtual tower
    world.set_tower_collidable(False)
    try:
        assert world.collisions(START) == []
    finally:
        world.set_tower_collidable(True)


def test_ompl_path_is_collision_free_and_executable(world):
    world.set_tower_collidable(False)
    goal = START.copy()
    goal[0] += 1.2
    goal[3] -= 0.3
    world.set_tower_collidable(True)
    assert not world.collisions(goal), "test goal must be valid with the tower present"
    world.set_tower_collidable(False)
    path = plan_path_ompl(world, START, goal, timeout=10, seed=3)
    assert path is not None and np.allclose(path[0], START) and np.allclose(path[-1], goal)
    traj = build_trajectory(path, speed=0.15)
    assert validate_trajectory(world, traj) == []
    world.set_tower_collidable(True)


def test_keep_out_box_blocks_the_arm(tmp_path):
    base = SurveyConfig.from_dict({"scene": {"tower_yaw": 0.0, "robot_base_position": [-0.6, 0.0, 0.4]},
                                   "planning": {"keep_out": [[0.3, 0.0, 0.2, 0.3, 0.3, 0.3]]}, "hand": {"enabled": True}})
    blocked = SurveyWorld(base, tmp_path)
    blocked.set_tower_collidable(False)
    assert blocked.collisions(START)  # the arm's hand sits inside the keep-out box


def test_franka_hand_matches_the_real_tcp_and_fingers_open_and_close(world):
    import mujoco

    world.set_tower_collidable(False)
    world.set_q(START)
    hand = world.model.body("fh_hand").id
    tcp = world.data.xpos[hand] + world.data.xmat[hand].reshape(3, 3) @ np.array([0.0, 0.0, 0.1034])
    # libfranka reported O_T_EE xyz = (0.5073, -0.0275, 0.5157) in the base frame at this pose
    assert tcp - world.base_position == pytest.approx([0.5073, -0.0275, 0.5157], abs=1e-3)
    left, right = world.model.body("fh_left_finger").id, world.model.body("fh_right_finger").id
    try:
        for width in (0.08, 0.04, 0.0):
            world.set_gripper(width)
            world.set_q(START)
            assert np.linalg.norm(world.data.xpos[left] - world.data.xpos[right]) == pytest.approx(width, abs=1e-6)
    finally:
        world.set_gripper(0.08)
        world.set_tower_collidable(True)
    assert mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_JOINT, "fh_finger_joint1") >= 0


def test_d405_is_mounted_on_the_hand_with_the_calibrated_optical_frame(tmp_path):
    import json
    from pathlib import Path

    config = SurveyConfig.from_dict(json.loads((Path(__file__).parents[1] / "configs" / "survey-real.json").read_text()))
    real = SurveyWorld(config, tmp_path)
    report = real.mount_report()
    assert report["gap_hand_top_to_camera_base_mm"] == pytest.approx(real.mount_gap * 1000)
    assert 0 < real.mount_gap < 0.03  # spacer between the hand and the camera base
    names = {real.model.geom(g).name for g in range(real.model.ngeom)}
    assert {"fr3_camera_spacer", "d405_visual_body", "d405_visual_imager0", "d405_visual_imager1"} <= names
    # the optical frame (what images and poses refer to) is the calibrated mount, not the housing
    assert np.allclose(real.model.body("wrist_camera").pos, np.array([0, 0, 0.107]) + np.array(config.camera.mount_position))
