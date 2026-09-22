"""Experiment actions are conditional on acceptance of the initial assembly."""

import numpy as np
import pytest

from fr_jenga.config import ActionConfig, SceneConfig
from fr_jenga.experiment import Experiment


def test_nominal_probe_begins_only_after_a_sustained_settled_window() -> None:
    config = SceneConfig()
    experiment = Experiment(config, ActionConfig(probe_only=True))
    result = experiment.run()
    report = result["initialization"]
    assert report["accepted"] and report["settled"] and report["finite"]
    assert report["stable_window_s"] >= config.initial_settle_window - 1e-12
    assert report["elapsed_s"] >= config.initial_settle_min_time
    assert report["max_position_change_m"] <= config.initial_position_tolerance
    assert report["max_rotation_change_rad"] <= config.initial_rotation_tolerance
    approach = next(event for event in result["events"] if event["stage"] == "approach")
    assert approach["time_s"] == pytest.approx(report["time_s"])
    assert result["action_started"] and result["termination_phase"] == "action"
    assert result["termination_reason"] == "probe_complete"
    assert report["termination_reason"] is None


def test_varied_stack_waits_longer_than_one_second_before_action() -> None:
    config = SceneConfig(
        scene="stack", seed=17,
        dimension_std=(0.00002, 0.00002, 0.000005), mass_std=0.0001,
        spacing_std=0.00001, position_std=(0.00001, 0.00001, 0), yaw_std=0.0001,
    )
    result = Experiment(config, ActionConfig(timeout=0.001, settle_time=0)).run()
    assert result["initialization"]["accepted"]
    assert 1.0 < result["initialization"]["elapsed_s"] < config.initial_settle_max_time
    assert result["action_started"]
    assert result["termination_phase"] == "action"
    assert result["termination_reason"] == "timeout"
    assert result["contact_time_s"] is None
    # Settling is measured separately; the action's displacement starts at the
    # accepted physical assembly, even though the original geometry has moved.
    assert result["initial_settling_motion_m"] > 1e-6
    assert abs(result["target_displacement_m"]) < 1e-6


def test_unstable_initial_assembly_is_rejected_without_an_action() -> None:
    config = SceneConfig(
        scene="stack", seed=17,
        dimension_std=(0.00002, 0.00002, 0.00001), mass_std=0.0001,
        spacing_std=0.00001, position_std=(0.00001, 0.00001, 0), yaw_std=0.0001,
    )
    experiment = Experiment(config, ActionConfig(probe_only=True))
    result = experiment.run()
    assert result["termination_reason"] == "initialization_rejected"
    assert result["termination_detail"] == "unstable_initial_assembly"
    assert result["termination_phase"] == "initialization"
    assert not result["action_started"]
    assert result["action_termination_reason"] is None
    assert not result["initialization"]["accepted"]
    assert result["initialization"]["timed_out"]
    assert result["initialization"]["elapsed_s"] == pytest.approx(config.initial_settle_max_time)
    assert [event["stage"] for event in result["events"]] == ["initial_settle", "done"]
    assert not result["withdrawal_complete"] and not result["settling_completed"]
    assert result["contact_time_s"] is None
    assert not result["success"]


def test_numerical_failure_during_settling_is_marked_as_initialization(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)  # MuJoCo may emit a numerical warning log.
    experiment = Experiment(SceneConfig(), ActionConfig(probe_only=True))
    command = experiment.driver.command

    def corrupt_velocity_during_command(data, reference, speed=0.0):
        command(data, reference, speed)
        data.qvel[0] = np.nan

    monkeypatch.setattr(experiment.driver, "command", corrupt_velocity_during_command)
    result = experiment.run()
    assert result["termination_reason"] == "numerical_failure"
    assert result["termination_phase"] == "initialization"
    assert "mjWARN_BADQVEL" in result["termination_detail"]
    assert not result["action_started"] and result["action_termination_reason"] is None
    assert not result["initialization"]["accepted"]
    assert [event["stage"] for event in result["events"]] == ["initial_settle", "done"]
    assert not result["withdrawal_complete"] and not result["settling_completed"]
    assert result["contact_time_s"] is None
    assert not result["success"]


def test_initial_settling_is_excluded_from_action_neighbor_motion() -> None:
    result = Experiment(
        SceneConfig(scene="stack"), ActionConfig(timeout=0.001, settle_time=0)
    ).run()
    assert result["initialization"]["accepted"]
    assert result["initial_settling_motion_m"] > 1e-6
    assert result["peak_neighbor_displacement_m"] < result["initial_settling_motion_m"] / 10
