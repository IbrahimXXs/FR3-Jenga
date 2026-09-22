"""The imported dynamic robot must actually move its attached physical tool."""

import mujoco
import numpy as np
import pytest

from fr_jenga.config import ActionConfig, SceneConfig
from fr_jenga.experiment import Experiment
from fr_jenga.feasibility import check_trajectory


def test_fr3_attachment_initialization_and_bounded_force():
    experiment = Experiment(SceneConfig(), ActionConfig(), robot=True)
    model, data, driver = experiment.model, experiment.data, experiment.driver
    assert model.nu == 7
    assert model.body("pusher").parentid == model.body("fr3_link7").id
    assert np.count_nonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE) == 1
    assert driver.initial_position_error < 5e-5
    assert driver.initial_orientation_error < 1e-4
    assert not any(contact.dist < -1e-5 for contact in data.contact)
    assert np.all(model.actuator_biastype == mujoco.mjtBias.mjBIAS_NONE)
    assert np.all(model.dof_frictionloss[driver.dof_indices] == 0)

    driver.command(data, 10.0, 1.0)
    assert driver.saturated
    assert np.linalg.norm(driver.last_cartesian_force) == pytest.approx(2.0)
    assert np.all(np.abs(data.ctrl) <= model.actuator_ctrlrange[:, 1])
    robot_metadata = experiment.scene.metadata["robot"]
    assert robot_metadata["commanded_translation_force_norm_limit_N"] == 2.0
    assert robot_metadata["controller_gains"]["axial_stiffness_N_per_m"] == 450.0


def test_fr3_contact_removes_block_through_dynamic_joint_motion():
    experiment = Experiment(SceneConfig(), ActionConfig(), robot=True)
    robot_initial = experiment.data.qpos[experiment.driver.qpos_indices].copy()
    target_initial = experiment.data.xpos[experiment.bids[experiment.target_idx]].copy()
    result = experiment.run()
    assert result["termination_reason"] == "successful_removal"
    assert result["fully_removed"] and result["withdrawal_complete"] and result["settled"]
    assert result["target_displacement_m"] > 0.077
    assert result["peak_contact_force_N"] > 0.01
    assert result["peak_actuator_effort_N"] <= 2.0 + 1e-12
    assert any(row["target_contact"] for row in experiment.rows)
    robot_history = np.array([state[1][experiment.driver.qpos_indices] for state in experiment.states])
    assert np.max(np.abs(robot_history - robot_initial)) > 0.05
    target_final = experiment.data.xpos[experiment.bids[experiment.target_idx]]
    assert np.linalg.norm(target_final - target_initial) > 0.077
    assert np.linalg.norm(experiment.data.site_xpos[experiment.tip_id] - experiment.start_tip) < 0.001
    with pytest.raises(ValueError, match="time zero"):
        experiment.driver.bind(experiment.data)


def test_retargeted_robot_transits_with_joint_torques_and_no_reinitialization():
    experiment = Experiment(SceneConfig(scene="stack"), ActionConfig(), robot=True)
    driver, model, data = experiment.driver, experiment.model, experiment.data
    candidate = check_trajectory(experiment.scene, data, driver,
                                 ActionConfig(target="block_00_0", probe_only=True))
    assert candidate.feasible
    before = data.qpos.copy()
    desired = candidate.approach_qpos[-1]
    driver.command_joint(data, desired)
    np.testing.assert_array_equal(data.qpos, before)
    assert np.all(np.abs(data.ctrl[driver.motors]) <= model.actuator_ctrlrange[driver.motors, 1])
    for _ in range(1500):
        driver.command_joint(data, desired)
        mujoco.mj_step(model, data)
    assert np.max(np.abs(data.qpos[driver.qpos_indices] - before[driver.qpos_indices])) > .01
    np.testing.assert_allclose(data.site_xpos[driver.site], candidate.start, atol=.0005)
    with pytest.raises(ValueError, match="time zero"):
        driver.bind(data)
