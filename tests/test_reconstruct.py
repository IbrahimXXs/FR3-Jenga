import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from fr_jenga.reconstruct import BLOCK, Calibration, R_K_M, block_from_marker, make_T, reconstruct  # noqa: E402
from fr_jenga.reconstruct_sim import (compare, hand_eye_truth, perturb, random_marker_ids, simulate_scan,  # noqa: E402
                                      survey_joint_configs, truth_blocks, truth_config)
from fr_jenga.survey import SurveyConfig, SurveyWorld  # noqa: E402

ROOT = Path(__file__).parents[1]


def test_block_pose_from_a_marker_inverts_the_sticker_geometry():
    # a block at yaw 30 deg, centre (0.5, 0.1, 0.045): its end-B marker is at +L/2 along the block x axis
    yaw, centre = math.radians(30), np.array([0.5, 0.1, 0.045])
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    for end, s in (("A", -1.0), ("B", 1.0)):
        T_BM = make_T(R @ R_K_M(end), centre + R @ np.array([s * BLOCK[0] / 2, 0, 0]))
        est, phi = block_from_marker(T_BM, end, BLOCK[0])
        assert phi == 0.0
        assert np.allclose([est.x, est.y, est.z], centre, atol=1e-9) and est.yaw == pytest.approx(yaw)
    # a sticker turned 90 degrees on its face is detected and undone
    T_BM = make_T(R @ R_K_M("A", math.pi / 2), centre - R @ np.array([BLOCK[0] / 2, 0, 0]))
    est, phi = block_from_marker(T_BM, "A", BLOCK[0])
    assert phi == pytest.approx(math.pi / 2) and est.yaw == pytest.approx(yaw)


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    """A shuffled, perturbed 'real' tower scanned in simulation with a 4 mm / 0.5 deg hand-eye error."""
    root = tmp_path_factory.mktemp("scan")
    base = SurveyConfig.from_dict(json.loads((ROOT / "configs" / "survey-real.json").read_text()))
    nominal = SurveyWorld(base, root / "a")
    world = SurveyWorld(truth_config(base, seed=3), root / "b", marker_ids=random_marker_ids(nominal, seed=11))
    qs = survey_joint_configs(world, views_per_marker=3)
    rng = np.random.default_rng(5)
    cal = Calibration(K=world.config.camera.matrix, dist=np.zeros(5), T_flange_cam=perturb(hand_eye_truth(world), rng, 4.0, 0.5))
    return world, base, cal, simulate_scan(world, qs, cal, seed=1)


@pytest.mark.slow
def test_reconstruction_of_a_shuffled_tower_matches_the_truth(scan):
    """Random block order and end, perturbed block placement and tower pose, 4 mm hand-eye error."""
    world, _, cal, views = scan
    rec = reconstruct(views, cal)
    result = compare(rec, truth_blocks(world))
    assert result["blocks"] == 54 and rec.missing == []
    assert result["layer_accuracy"] == 1.0
    assert result["xy_rms_mm"] < 1.0 and result["z_rms_mm"] < 1.0 and result["yaw_rms_deg"] < 0.6
    correction = rec.metrics["hand_eye_correction"]
    assert 2.0 < np.linalg.norm(correction["translation_mm"]) < 7.0  # it found the error that was injected
    assert rec.moved == {}
    assert rec.metrics["sticker_size_scale"] == pytest.approx(1.0, abs=0.02)  # the stickers really are 20 mm here


@pytest.mark.slow
def test_a_block_that_moves_during_the_scan_is_detected_and_its_latest_pose_kept(scan):
    from dataclasses import replace

    world, _, cal, views = scan
    truth = truth_blocks(world)
    number = 20
    late = [v.index for v in views if number * 2 in v.corners or number * 2 + 1 in v.corners]
    assert len(late) >= 4
    cut = late[len(late) // 2]  # the block "moves" after the first half of the views that see it
    bumped = [replace(v, corners={m: (c + np.array([35.0, -20.0]) if (m // 2 == number and v.index < cut) else c)
                                  for m, c in v.corners.items()}) for v in views]
    rec = reconstruct(bumped, cal)
    assert number in rec.moved and rec.moved[number]["first_consistent_view"] >= cut - 1
    t, b = truth[number], rec.blocks[number]
    assert 1000 * math.hypot(b.x - t["x"], b.y - t["y"]) < 2.5  # the later (true) pose, not an average with the bad one


@pytest.mark.slow
def test_reconstructed_twin_is_physically_stable_and_keeps_the_ids(scan, tmp_path):
    from fr_jenga.reconstruct_export import settle_test, to_survey_config

    world, base, cal, views = scan
    rec = reconstruct(views, cal)
    config, ids, names = to_survey_config(rec, base)
    assert settle_test(config)["stable"]
    twin = SurveyWorld(config, tmp_path, marker_ids=ids)
    truth_world = {m.id: world.blocks[m.block]["layer"] for m in world.markers}
    twin_world = {m.id: twin.blocks[m.block]["layer"] for m in twin.markers}
    assert truth_world == twin_world  # every sticker ID sits on a block of the right layer
