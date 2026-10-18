import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from fr_jenga.config import SceneConfig
from fr_jenga.fr3 import HOME
from fr_jenga.markers import MarkerConfig, markers_for_blocks, sticker_image
from fr_jenga.scene import _blocks
from fr_jenga.survey import SurveyConfig, SurveyWorld, real_tower_scene


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    config = SurveyConfig(scene=real_tower_scene(robot_base_position=(-0.5, 0.0, 0.4), tower_yaw=math.pi / 4))
    return SurveyWorld(config, tmp_path_factory.mktemp("textures"))


def test_real_tower_dimensions_and_marker_ids():
    scene = real_tower_scene()
    blocks = {b["name"]: b for b in _blocks(scene)}
    assert len(blocks) == 54 and scene.num_layers == 18
    assert all(b["dimensions"] == [0.152, 0.05, 0.03] for b in blocks.values())
    markers = markers_for_blocks(blocks, MarkerConfig())
    assert [m.id for m in markers] == list(range(108))
    block_1, block_54 = markers[0], markers[-1]
    assert (block_1.block, block_1.end) == ("block_00_0", "A")
    assert block_54.block == "block_17_2" and block_54.end == "B"
    # Both end faces of a block face opposite ways, flush with the 152 mm length.
    a, b = markers[0], markers[1]
    assert np.allclose(a.normal, -b.normal) and np.isclose(np.linalg.norm(a.center - b.center), 0.152)
    assert {m.face for m in markers if m.layer % 2 == 0} == {"-x", "+x"}
    assert {m.face for m in markers if m.layer % 2 == 1} == {"-y", "+y"}


def test_sticker_decodes_as_its_id():
    config = MarkerConfig()
    detector = cv2.aruco.ArucoDetector(config.aruco_dictionary(), cv2.aruco.DetectorParameters())
    for marker_id in (0, 57, 107):
        image = cv2.cvtColor(sticker_image(config, marker_id, 0.05, 0.03), cv2.COLOR_BGR2GRAY)
        assert image.shape == (300, 500)
        _, ids, _ = detector.detectMarkers(image)
        assert ids is not None and ids.ravel().tolist() == [marker_id]


def test_survey_model_is_collision_free_at_home_and_camera_matches_flange(world):
    assert world.collisions(HOME) == []
    flange, rotation = world.flange_pose(np.array([0, -math.pi / 4, 0, -3 * math.pi / 4, 0, math.pi / 2, math.pi / 4]))
    # libfranka reports O_T_F = (0.307, 0, 0.590) with the hand-down axis for this ready pose.
    assert np.allclose(flange - world.base_position, [0.3069, 0, 0.5903], atol=1e-3)
    assert np.allclose(rotation[:, 2], [0, 0, -1], atol=1e-6)
    position, camera = world.camera_pose()
    assert np.allclose(position, flange + rotation @ [0, 0, 0.05], atol=1e-9)  # default mount: 50 mm along the flange axis
    assert np.allclose(camera, rotation, atol=1e-9)


def test_far_face_is_not_visible_from_the_near_side(world):
    # Camera aimed at a marker on the face turned away from the robot: occluded by the tower itself.
    far = max(world.markers, key=lambda m: float((m.center - world.base_position) @ np.array([1.0, 0, 0])))
    position = far.center + far.normal * 0.25
    rotation = np.column_stack((np.cross(-far.normal, [0, 0, 1]), [0, 0, -1], -far.normal))
    world.set_q(HOME)
    assert far.id in world.visible_markers(position, rotation)  # unobstructed from its own side
    behind = far.center - far.normal * 0.25
    world.set_q(HOME)
    assert far.id not in world.visible_markers(behind, np.column_stack((np.cross(far.normal, [0, 0, 1]), [0, 0, -1], far.normal)))


def test_ik_viewpoint_reads_a_marker_and_is_reachable(world):
    poses = world.candidates()
    near = min(range(len(world.markers)), key=lambda i: float(np.linalg.norm(world.markers[i].center[:2] - world.base_position[:2])))
    view = next(v for k, p in enumerate(poses) if p[0] == near and (v := world.evaluate(k, p)) is not None)
    assert world.collisions(view.q) == []
    assert np.all(view.q > world.lo) and np.all(view.q < world.hi)
    assert len(view.visible) > 0


def test_survey_config_rejects_unknown_settings():
    with pytest.raises(ValueError):
        SurveyConfig.from_dict({"camera": {"focal": 1}})
    with pytest.raises(ValueError):
        SurveyConfig.from_dict({"scene": {"scene": "stack"}}).validate()
