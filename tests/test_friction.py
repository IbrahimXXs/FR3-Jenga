"""Effective contact coefficients and independent physical calibration fixtures."""

from dataclasses import replace
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from fr_jenga.config import ActionConfig, SceneConfig
from fr_jenga.scene import build_scene


def _contacts(model, data, first, second):
    geom_ids = {model.geom(first).id, model.geom(second).id}
    return [contact for contact in data.contact if {contact.geom1, contact.geom2} == geom_ids]


def test_effective_pair_coefficients_reach_data_contact() -> None:
    config = SceneConfig(
        scene="stack", layers=2, contact_dimension=6,
        block_block_friction=(0.41, 0.002, 0.00007),
        block_table_friction=(0.09, 0.003, 0.00008),
        block_tool_friction=(0.13, 0.004, 0.00009),
    )
    action = ActionConfig()
    scene = build_scene(config, action)
    model, data = scene.model, mujoco.MjData(scene.model)
    for _ in range(250):
        mujoco.mj_step(model, data)
    data.qpos[model.joint("pusher_slide").qposadr[0]] = action.approach_gap + 0.0001
    mujoco.mj_forward(model, data)
    for geoms, kind in (
        (("block_00_1_geom", "block_01_1_geom"), "block_block"),
        (("block_00_1_geom", "table"), "block_table"),
        (("block_00_1_geom", "pusher_geom"), "block_tool"),
    ):
        contacts = _contacts(model, data, *geoms)
        assert contacts, f"fixture must exercise {kind} contacts"
        sliding, torsional, rolling = config.effective_friction[kind]
        for contact in contacts:
            np.testing.assert_allclose(contact.friction, [sliding, sliding, torsional, rolling, rolling])
            assert contact.dim == config.contact_dimension
            np.testing.assert_allclose(contact.solref, config.contact_solref)
            np.testing.assert_allclose(contact.solimp[:3], config.contact_solimp)

    # Fallen blocks use the same explicitly calibrated surface coefficient.
    address = model.joint("block_00_1_joint").qposadr[0]
    data.qpos[address:address + 3] = [0.8, 0, config.block_dimensions[2] / 2 - 0.00001]
    mujoco.mj_forward(model, data)
    contacts = _contacts(model, data, "block_00_1_geom", "floor")
    assert contacts
    assert contacts[0].friction[0] == pytest.approx(0.09)


@pytest.mark.parametrize("kind", ["block_block", "block_table", "block_tool"])
def test_changing_pair_parameter_leaves_other_pair_coefficients_unchanged(kind) -> None:
    base = SceneConfig(scene="stack", layers=2)
    low = build_scene(replace(base, **{f"{kind}_friction": (0.05, 0.001, 0.00001)}), ActionConfig())
    high = build_scene(replace(base, **{f"{kind}_friction": (0.7, 0.008, 0.0002)}), ActionConfig())
    changed = 0
    for index in range(low.model.npair):
        names = {low.model.geom(int(geom)).name for geom in (low.model.pair_geom1[index], low.model.pair_geom2[index])}
        pair_kind = "block_tool" if "pusher_geom" in names else ("block_table" if names & {"table", "floor"} else "block_block")
        if pair_kind == kind:
            assert low.model.pair_friction[index, 0] == pytest.approx(0.05)
            assert high.model.pair_friction[index, 0] == pytest.approx(0.7)
            changed += 1
        else:
            np.testing.assert_array_equal(low.model.pair_friction[index], high.model.pair_friction[index])
    assert changed


def _slide_displacement(kind: str, coefficient: float) -> float:
    """Apply one known horizontal force below/above the friction threshold."""
    config = SceneConfig(scene="single" if kind == "block_table" else "stack", layers=2,
                         block_table_friction=(0.9, 0.005, 0.0001))
    config = replace(config, **{f"{kind}_friction": (coefficient, 0.005, 0.0001)})
    target = "block_00_1" if kind == "block_table" else "block_01_1"
    action = ActionConfig(target=target, side="-x" if kind == "block_table" else "-y")
    model = build_scene(config, action).model
    data = mujoco.MjData(model)
    for _ in range(300):
        mujoco.mj_step(model, data)
    baseline = data.body(target).xpos.copy()
    data.xfrc_applied[model.body(target).id, 1] = 0.03
    for _ in range(120):
        mujoco.mj_step(model, data)
    return float(data.body(target).xpos[1] - baseline[1])


@pytest.mark.parametrize("kind", ["block_block", "block_table"])
def test_lowering_pair_sliding_friction_changes_motion(kind) -> None:
    low = _slide_displacement(kind, 0.05)
    high = _slide_displacement(kind, 0.7)
    assert low > 0.005
    assert abs(high) < 0.0001


def _tool_slip(coefficient: float) -> float:
    # A stationary physical tool and translation-only block fixture isolate
    # tangential friction from the axial controller and block yaw. The block
    # is pressed against the tip with 0.2 N; a 0.03 N lateral force should
    # slip at mu=.05 and stick at mu=.7.
    config = SceneConfig(block_table_friction=(0.00001, 0.00001, 0.00001),
                         block_tool_friction=(coefficient, 0.001, 0.0001))
    scene = build_scene(config, ActionConfig())
    root = ET.fromstring(scene.xml)
    pusher = root.find("worldbody/body[@name='pusher']")
    pusher.remove(pusher.find("joint"))
    block = root.find("worldbody/body[@name='block_00_1']")
    block.remove(block.find("freejoint"))
    for axis in ("1 0 0", "0 1 0", "0 0 1"):
        ET.SubElement(block, "joint", type="slide", axis=axis)
    root.remove(root.find("actuator"))
    root.remove(root.find("sensor"))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    body_id = model.body("block_00_1").id
    data.xfrc_applied[body_id, 0] = -0.2
    for _ in range(200):
        mujoco.mj_step(model, data)
    assert _contacts(model, data, "block_00_1_geom", "pusher_geom")
    baseline = data.body("block_00_1").xpos.copy()
    data.xfrc_applied[body_id, 1] = 0.03
    for _ in range(80):
        mujoco.mj_step(model, data)
    return float(data.body("block_00_1").xpos[1] - baseline[1])


def test_lowering_tool_friction_changes_tangential_slip() -> None:
    low, high = _tool_slip(0.05), _tool_slip(0.7)
    assert low > 0.001
    assert abs(high) < 0.0001


def test_legacy_friction_alias_is_an_effective_pair_value() -> None:
    config = SceneConfig(table_friction=(0.08, 0.002, 0.00003))
    config.validate()
    assert config.effective_friction["block_table"] == (0.08, 0.002, 0.00003)
    with pytest.raises(ValueError, match="conflicts"):
        replace(config, block_table_friction=(0.7, 0.002, 0.00003)).validate()


def test_tower_pose_transforms_assembly_and_action_consistently() -> None:
    config = SceneConfig(scene="stack", tower_xy=(0.06, -0.04), tower_yaw=math.pi / 3)
    action = ActionConfig(target="block_01_2", side="+y")
    scene = build_scene(config, action)
    baseline = build_scene(replace(config, tower_xy=(0, 0), tower_yaw=0), action)
    cosine, sine = math.cos(config.tower_yaw), math.sin(config.tower_yaw)
    rotation = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
    offset = [*config.tower_xy, 0]
    for name in scene.block_names:
        np.testing.assert_allclose(scene.metadata["blocks"][name]["position"],
                                   rotation @ baseline.metadata["blocks"][name]["position"] + offset)
    np.testing.assert_allclose(scene.direction, rotation @ baseline.direction)
    np.testing.assert_allclose(scene.pusher_start, rotation @ baseline.pusher_start + offset)
    assert scene.metadata["removal_distance"] == pytest.approx(baseline.metadata["removal_distance"])
    assert scene.metadata["scene_config"]["robot_base_position"] == config.robot_base_position
