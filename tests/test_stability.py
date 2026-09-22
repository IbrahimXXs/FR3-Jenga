"""Initial settling requires a sustained quiet assembly, not a fixed delay."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from fr_jenga.config import ActionConfig, SceneConfig
from fr_jenga.scene import build_scene
from fr_jenga.stability import StabilityGate


def floating_block(config: SceneConfig):
    """A free block with no external forces makes drift checks unambiguous."""
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><option gravity="0 0 0" timestep="0.001"/>'
        '<worldbody><body name="block"><freejoint/>'
        '<geom type="box" size=".0375 .0125 .0075" mass=".015"/>'
        '</body></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, StabilityGate(model, ["block"], config)


def step(model, data, gate):
    mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    return gate.update(data)


def test_quiet_window_and_minimum_time_are_both_required() -> None:
    config = SceneConfig(initial_settle_min_time=0.4)
    model, data, gate = floating_block(config)
    assert not gate.update(data)
    for _ in range(399):
        assert not step(model, data, gate)
    assert step(model, data, gate)
    report = gate.report()
    assert report["settled"] and report["finite"]
    assert report["elapsed_s"] == pytest.approx(0.4)
    assert report["stable_window_s"] >= config.initial_settle_window - 1e-12
    assert not gate.timed_out


@pytest.mark.parametrize("angular", [False, True])
def test_continuous_slow_drift_cannot_pass_velocity_check_alone(angular) -> None:
    config = SceneConfig(initial_settle_max_time=0.8)
    model, data, gate = floating_block(config)
    data.qvel[5 if angular else 0] = 0.009 if angular else 0.0005
    mujoco.mj_forward(model, data)
    assert not gate.update(data)
    while not gate.timed_out:
        assert not step(model, data, gate)
    report = gate.report()
    assert report["max_linear_speed_m_s"] < config.initial_linear_speed
    assert report["max_angular_speed_rad_s"] < config.initial_angular_speed
    assert report["timed_out"] and not report["settled"]
    assert report["elapsed_s"] == pytest.approx(0.8)


def test_oscillation_turning_points_do_not_count_as_settled() -> None:
    config = SceneConfig(initial_settle_max_time=1.0)
    model, data, gate = floating_block(config)
    # Measured observations of a 5 Hz oscillation: every turning point has
    # zero velocity, but no complete window is quiet.
    amplitude, omega = 0.0001, 2 * np.pi * 5
    turning_points = 0
    for index in range(1001):
        time = index * model.opt.timestep
        data.time = time
        data.qpos[0] = amplitude * np.cos(omega * time)
        data.qvel[0] = -amplitude * omega * np.sin(omega * time)
        mujoco.mj_forward(model, data)
        if abs(data.qvel[0]) < 1e-12:
            turning_points += 1
        assert not gate.update(data)
    assert turning_points >= 10
    assert gate.timed_out


def test_one_step_velocity_spike_restarts_the_entire_window() -> None:
    config = SceneConfig()
    model, data, gate = floating_block(config)
    gate.update(data)
    for _ in range(200):
        assert not step(model, data, gate)
    data.qvel[0] = 0.002
    assert not gate.update(data)
    data.qvel[0] = 0
    for _ in range(250):
        assert not step(model, data, gate)
    assert step(model, data, gate)
    assert gate.elapsed == pytest.approx(0.451)


def test_quaternion_sign_changes_do_not_indicate_rotation() -> None:
    model, data, gate = floating_block(SceneConfig())
    gate.update(data)
    for index in range(250):
        data.qpos[3:7] *= -1
        ready = step(model, data, gate)
        assert ready == (index == 249)
    assert gate.report()["max_rotation_change_rad"] == pytest.approx(0)


def test_nonfinite_state_permanently_rejects_the_assembly() -> None:
    model, data, gate = floating_block(SceneConfig())
    gate.update(data)
    data.qvel[0] = np.nan
    assert not gate.update(data)
    data.qvel[:] = 0
    for _ in range(300):
        assert not step(model, data, gate)
    assert not gate.report()["finite"]


def test_gate_cannot_be_reused_across_a_time_rewind() -> None:
    model, data, gate = floating_block(SceneConfig())
    gate.update(data)
    step(model, data, gate)
    data.time = 0
    with pytest.raises(ValueError, match="backwards"):
        gate.update(data)


@pytest.mark.parametrize("variation", [False, True])
def test_physical_stack_can_settle_with_measured_assembly_variation(variation) -> None:
    config = SceneConfig(scene="stack", seed=17)
    if variation:
        config = replace(
            config,
            dimension_std=(0.00002, 0.00002, 0.000005),
            mass_std=0.0001,
            spacing_std=0.00001,
            position_std=(0.00001, 0.00001, 0),
            yaw_std=0.0001,
        )
    scene = build_scene(config, ActionConfig())
    data = mujoco.MjData(scene.model)
    mujoco.mj_forward(scene.model, data)
    gate = StabilityGate(scene.model, scene.block_names, config)
    ready = gate.update(data)
    while not ready and not gate.timed_out:
        ready = step(scene.model, data, gate)
    assert ready, gate.report()
    assert gate.elapsed < config.initial_settle_max_time
    if variation:
        assert gate.elapsed > 1.0  # A fixed one-second delay was too short.
    assert all(warning.number == 0 for warning in data.warning)


def test_jittering_varied_assembly_is_rejected_at_maximum_settling_time() -> None:
    config = SceneConfig(
        scene="stack", seed=17,
        dimension_std=(0.00002, 0.00002, 0.00001), mass_std=0.0001,
        spacing_std=0.00001, position_std=(0.00001, 0.00001, 0), yaw_std=0.0001,
    )
    scene = build_scene(config, ActionConfig())
    data = mujoco.MjData(scene.model)
    mujoco.mj_forward(scene.model, data)
    gate = StabilityGate(scene.model, scene.block_names, config)
    gate.update(data)
    while not gate.timed_out:
        assert not step(scene.model, data, gate)
    assert gate.report()["finite"]
    assert gate.elapsed == pytest.approx(config.initial_settle_max_time)
