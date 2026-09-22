"""Physical regression checks, using the nominal (uncalibrated) parameter set."""

from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest

from fr_jenga.config import ActionConfig, SceneConfig
from fr_jenga.experiment import Experiment
from fr_jenga.scene import build_scene


@pytest.mark.parametrize("kind,count", [("single", 1), ("stack", 9), ("tower", 54)])
def test_every_block_is_an_independent_free_body(kind: str, count: int) -> None:
    scene = build_scene(SceneConfig(scene=kind), ActionConfig())
    model = scene.model
    assert len(scene.block_names) == count
    assert np.count_nonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE) == count
    dofs: set[int] = set()
    for name in scene.block_names:
        body = model.body(name)
        assert body.jntnum[0] == 1
        joint_id = int(body.jntadr[0])
        assert model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE
        dofs.add(int(model.jnt_dofadr[joint_id]))
    assert len(dofs) == count


@pytest.mark.slow
def test_unforced_tower_settles_without_drift_or_collapse() -> None:
    scene = build_scene(SceneConfig(scene="tower"), ActionConfig())
    model = scene.model
    data = mujoco.MjData(model)
    ids = [model.body(name).id for name in scene.block_names]
    mujoco.mj_forward(model, data)
    initial = data.xpos[ids].copy()
    for _ in range(round(2.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    displacement = data.xpos[ids] - initial
    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))
    assert all(warning.number == 0 for warning in data.warning)
    # Contact compliance allows a small vertical compression under gravity.
    # A millimetre is <7% of nominal block height and safely bounds observed
    # nominal tower compression without blessing a visibly drifting tower.
    assert np.max(np.linalg.norm(displacement, axis=1)) < 0.001
    assert np.max(np.linalg.norm(displacement[:, :2], axis=1)) < 0.0002
    assert np.min(data.xmat[ids, 8]) > np.cos(np.deg2rad(1))
    assert np.max(np.abs(data.qvel)) < 1e-4


@pytest.fixture(scope="module")
def probe_run():
    experiment = Experiment(SceneConfig(), ActionConfig(probe_only=True))
    return experiment, experiment.run()


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    output = tmp_path_factory.mktemp("full_removal")
    experiment = Experiment(SceneConfig(), ActionConfig())
    return experiment, experiment.run(output=output), output


def test_target_motion_follows_physical_contact(full_run) -> None:
    experiment, summary, _ = full_run
    assert summary["contact_time_s"] is not None
    before_contact = [row for row in experiment.rows if row["time_s"] < summary["contact_time_s"]]
    assert max(abs(row["target_displacement_m"]) for row in before_contact) < 1e-6
    contacts = [row for row in experiment.rows if row["target_contact"]]
    assert contacts
    assert max(row["contact_force_norm_N"] for row in contacts) > 0.01
    assert summary["target_displacement_m"] > 0.075
    # Removing tool collisions provides a physical negative control. The motor
    # still moves the pusher, but it can no longer translate the target.
    control = Experiment(SceneConfig(), ActionConfig(probe_only=True, timeout=2))
    control.model.geom_contype[control.pusher_gid] = 0
    control.model.geom_conaffinity[control.pusher_gid] = 0
    # Explicit pairs override geom masks; deactivate those pairs as well.
    for pair in range(control.model.npair):
        if control.pusher_gid in (control.model.pair_geom1[pair], control.model.pair_geom2[pair]):
            # A negative margin excludes the entire reachable contact stroke.
            control.model.pair_margin[pair] = -1.0
    uncontacted = control.run()
    assert uncontacted["contact_time_s"] is None
    assert uncontacted["peak_contact_force_N"] == 0
    assert abs(uncontacted["target_displacement_m"]) < 1e-6
    assert not uncontacted["success"]


def test_probe_stays_bounded_and_withdraws(probe_run) -> None:
    experiment, summary = probe_run
    assert summary["termination_reason"] == "probe_complete"
    assert not summary["fully_removed"]
    assert not summary["success"]
    assert summary["withdrawal_complete"] and summary["settling_completed"]
    assert summary["settled"]
    assert 0.0001 < summary["target_displacement_m"] < 0.00125
    contact_travel = experiment.contact_position
    assert contact_travel is not None
    assert max(row["tool_travel_m"] for row in experiment.rows) - contact_travel < 0.00125
    assert abs(experiment.rows[-1]["tool_travel_m"]) < 0.0005
    stages = [event["stage"] for event in summary["events"]]
    assert stages == ["initial_settle", "approach", "probe", "withdraw", "settle", "done"]


def test_two_centimetre_push_is_partial_but_full_push_is_removed(full_run) -> None:
    partial = Experiment(SceneConfig(), ActionConfig(max_travel=0.02)).run()
    assert partial["termination_reason"] == "travel_limit"
    assert 0.018 < partial["target_displacement_m"] < 0.021
    assert not partial["fully_removed"] and not partial["success"]
    experiment, full, _ = full_run
    assert full["termination_reason"] == "successful_removal"
    assert full["success"] and full["fully_removed"]
    assert full["withdrawal_complete"] and full["settling_completed"] and full["settled"]
    assert 0.075 < full["target_displacement_m"] < experiment.action.max_travel + 0.001
    assert full["simulation_time_s"] > full["events"][-2]["time_s"] + 1.99


def test_identical_experiments_repeat_force_and_motion(probe_run) -> None:
    first, summary = probe_run
    second = Experiment(first.scene_config, first.action)
    repeated = second.run()
    assert repeated["termination_reason"] == summary["termination_reason"]
    fields = ["time_s", "tool_travel_m", "target_displacement_m", "contact_force_norm_N", "resisting_force_N"]
    trace_a = np.array([[row[field] for field in fields] for row in first.rows])
    trace_b = np.array([[row[field] for field in fields] for row in second.rows])
    np.testing.assert_allclose(trace_b, trace_a, atol=1e-12, rtol=1e-10)


def test_force_limit_aborts_after_contact_and_bounds_motor_effort() -> None:
    action = ActionConfig(speed=0.005, force_limit=0.02)
    experiment = Experiment(SceneConfig(), action)
    summary = experiment.run()
    assert summary["termination_reason"] == "force_limited_abort"
    assert summary["contact_time_s"] is not None
    assert summary["peak_contact_force_N"] > 0
    assert summary["peak_actuator_effort_N"] <= action.force_limit + 1e-12
    assert max(abs(row["actuator_effort_N"]) for row in experiment.rows) <= action.force_limit + 1e-12
    assert abs(summary["target_displacement_m"]) < 0.0005
    assert not summary["fully_removed"] and not summary["success"]
    assert summary["withdrawal_complete"]


def test_stack_probe_records_neighbor_motion() -> None:
    experiment = Experiment(SceneConfig(scene="stack"), ActionConfig(target="block_01_1", side="-y", probe_only=True))
    summary = experiment.run()
    assert summary["termination_reason"] == "probe_complete"
    assert summary["settled"] and summary["withdrawal_complete"]
    assert 1e-5 < summary["peak_neighbor_displacement_m"] < 0.005
    for name in experiment.scene.block_names:
        for axis in "xyz":
            values = [row[f"{name}_d{axis}_m"] for row in experiment.rows]
            assert np.all(np.isfinite(values))
    assert np.asarray(experiment.states[-1][3]).shape == (9, 3)


def test_timeout_is_distinct_from_success_and_still_settles() -> None:
    summary = Experiment(SceneConfig(), ActionConfig(timeout=0.05)).run()
    assert summary["termination_reason"] == "timeout"
    assert not summary["fully_removed"] and not summary["success"]
    assert summary["withdrawal_complete"] and summary["settling_completed"]


def test_unstable_assembly_is_rejected_before_action() -> None:
    scene = SceneConfig(scene="stack", measured_blocks={"block_02_0": {"position_offset": [0.08, 0, 0]}})
    summary = Experiment(scene, ActionConfig(probe_only=True)).run()
    assert summary["termination_reason"] == "initialization_rejected"
    assert summary["termination_phase"] == "initialization"
    assert not summary["action_started"]
    assert not summary["success"]


def test_nonfinite_velocity_reports_numerical_failure(tmp_path, monkeypatch) -> None:
    # Deliberately corrupt a state to check that MuJoCo's automatic reset and
    # warning cannot be mistaken for a valid completed rollout.
    monkeypatch.chdir(tmp_path)  # MuJoCo can emit its warning log here.
    experiment = Experiment(SceneConfig(), ActionConfig(probe_only=True))
    experiment.data.qvel[0] = np.nan
    summary = experiment.run()
    assert summary["termination_reason"] == "initialization_rejected"
    assert not summary["success"]
    assert not summary["settling_completed"]
    assert summary["termination_detail"] == "nonfinite_initial_state"


def test_saved_artifacts_capture_trace_state_settings_and_provenance(full_run) -> None:
    experiment, summary, output = full_run
    assert {"summary.json", "trace.csv", "states.npz", "metadata.json", "scene.xml", "trace.png"} <= {
        path.name for path in output.iterdir()
    }
    saved = json.loads((output / "summary.json").read_text())
    assert saved["termination_reason"] == summary["termination_reason"]
    assert saved["scene_config"]["timestep"] == experiment.scene_config.timestep
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["mujoco"] == mujoco.__version__
    assert metadata["units"]["force"] == "N"
    with np.load(output / "states.npz") as states:
        assert len(states["time_s"]) == summary["samples"]
        assert np.all(np.isfinite(states["qpos"]))
        assert states["block_position"].shape == (summary["samples"], 1, 3)
    with pytest.raises(FileExistsError):
        Experiment(SceneConfig(), ActionConfig()).run(output=output)
