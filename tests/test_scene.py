"""Geometry checks for measured blocks and reproducible assembly variation."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from fr_jenga.config import ActionConfig, SceneConfig
from fr_jenga.scene import build_scene


def test_seed_reproduces_variable_geometry_and_mass() -> None:
    config = SceneConfig(
        scene="stack",
        seed=17,
        dimension_std=(0.00002, 0.00002, 0.00001),
        mass_std=0.0001,
        spacing_std=0.00001,
        position_std=(0.00001, 0.00001, 0),
        yaw_std=0.0001,
    )
    first = build_scene(config, ActionConfig())
    repeated = build_scene(config, ActionConfig())
    different = build_scene(replace(config, seed=18), ActionConfig())

    assert first.xml == repeated.xml
    np.testing.assert_array_equal(first.model.qpos0, repeated.model.qpos0)
    np.testing.assert_array_equal(first.model.geom_size, repeated.model.geom_size)
    np.testing.assert_array_equal(first.model.body_mass, repeated.model.body_mass)
    assert not np.array_equal(first.model.qpos0, different.model.qpos0)
    assert not np.array_equal(first.model.body_mass, different.model.body_mass)


def test_measured_properties_reach_the_physical_model() -> None:
    dimensions = np.array([0.076, 0.024, 0.014])
    offset = np.array([0.0004, -0.0003, 0.0002])
    yaw = 0.003
    config = SceneConfig(
        dimension_std=(0.00001, 0.00001, 0.00001),
        mass_std=0.0001,
        position_std=(0.00001, 0.00001, 0.00001),
        yaw_std=0.0001,
        measured_blocks={
            "block_00_1": {
                "dimensions": dimensions.tolist(),
                "mass": 0.019,
                "position_offset": offset.tolist(),
                "yaw_offset": yaw,
            }
        },
    )
    scene = build_scene(config, ActionConfig())
    data = mujoco.MjData(scene.model)
    mujoco.mj_forward(scene.model, data)
    body = scene.model.body("block_00_1")
    geom = scene.model.geom("block_00_1_geom")

    np.testing.assert_allclose(geom.size, dimensions / 2, atol=1e-12)
    assert float(body.mass[0]) == pytest.approx(0.019)
    expected_position = offset + [0, 0, config.table_top + dimensions[2] / 2]
    np.testing.assert_allclose(data.body("block_00_1").xpos, expected_position, atol=1e-12)
    expected_quaternion = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    np.testing.assert_allclose(data.body("block_00_1").xquat, expected_quaternion, atol=1e-12)
    # For a uniform box, changing measured dimensions and mass must also
    # affect inertia, not just the display geometry or metadata.
    expected_inertia = 0.019 / 12 * np.array([
        dimensions[1] ** 2 + dimensions[2] ** 2,
        dimensions[0] ** 2 + dimensions[2] ** 2,
        dimensions[0] ** 2 + dimensions[1] ** 2,
    ])
    np.testing.assert_allclose(np.sort(body.inertia), np.sort(expected_inertia), rtol=1e-10)


@pytest.mark.parametrize(
    "side,target,direction",
    [
        ("-x", "block_00_1", [1, 0, 0]),
        ("+x", "block_00_1", [-1, 0, 0]),
        ("-y", "block_01_1", [0, 1, 0]),
        ("+y", "block_01_1", [0, -1, 0]),
    ],
)
def test_approach_side_places_physical_tip_before_target(side, target, direction) -> None:
    config = SceneConfig(scene="stack")
    action = ActionConfig(side=side, target=target)
    scene = build_scene(config, action)
    data = mujoco.MjData(scene.model)
    mujoco.mj_forward(scene.model, data)
    direction = np.asarray(direction, dtype=float)

    np.testing.assert_array_equal(scene.direction, direction)
    np.testing.assert_array_equal(scene.model.joint("pusher_slide").axis, direction)
    tip = data.site("pusher_tip").xpos
    center = data.body(target).xpos
    np.testing.assert_allclose(tip, scene.pusher_start, atol=1e-12)
    np.testing.assert_allclose(center - tip, direction * (config.block_dimensions[0] / 2 + action.approach_gap), atol=1e-12)
    # Capsule center is behind the leading tip; its leading collision surface
    # must coincide with the site used by the experiment's controller/logs.
    pusher_geom = scene.model.geom("pusher_geom")
    capsule_center = data.geom("pusher_geom").xpos
    leading_surface = capsule_center + direction * (pusher_geom.size[0] + pusher_geom.size[1])
    np.testing.assert_allclose(leading_surface, tip, atol=1e-12)
    assert float(np.linalg.norm(tip[:2] - center[:2])) > action.approach_gap


@pytest.mark.parametrize(
    "dimensions",
    [[0.075, 0.025, 0], [0.075, -0.025, 0.015], [0.075, 0.025], [0.075, np.nan, 0.015]],
)
def test_invalid_measured_dimensions_are_rejected(dimensions) -> None:
    config = SceneConfig(measured_blocks={"block_00_1": {"dimensions": dimensions}})
    with pytest.raises(ValueError, match="dimensions"):
        build_scene(config, ActionConfig())


def test_measurements_for_absent_blocks_are_rejected() -> None:
    config = SceneConfig(measured_blocks={"block_08_1": {"mass": 0.018}})
    with pytest.raises(ValueError, match="absent"):
        build_scene(config, ActionConfig())
