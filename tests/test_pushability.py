import pytest

from fr_jenga.pushability import PushStudyConfig, candidates, kinematic_push, required_force, summarize, with_tower
from fr_jenga.survey import real_tower_scene

STUDY = PushStudyConfig(extra_ik_seeds=0)


@pytest.fixture(scope="module")
def scene():
    # Recommended placement from docs/push-study.md
    return with_tower(real_tower_scene(pusher_shaft_length=0.20), distance=0.60, lateral=0.0, yaw_deg=45)


def test_candidates_are_every_end_face_of_the_54_blocks(scene):
    items = candidates(scene)
    assert len(items) == 108 and len({b for b, _ in items}) == 54
    assert {s for b, s in items if int(b.split("_")[1]) % 2 == 0} == {"-x", "+x"}
    assert {s for b, s in items if int(b.split("_")[1]) % 2 == 1} == {"-y", "+y"}


def test_required_force_grows_with_weight_above(scene):
    assert required_force(scene, "block_00_1") > required_force(scene, "block_08_1") > required_force(scene, "block_17_1") > 0
    # top block: just its own weight at the nominal block-block friction 0.4
    assert required_force(scene, "block_17_1") == pytest.approx(0.4 * 0.12 * 9.81)


def test_feasible_push_has_manipulability_and_force_margin(scene):
    row = kinematic_push(scene, "block_09_1", "+y", STUDY)
    assert row["feasible"], row
    assert row["yoshikawa_min"] > 0.01 and row["joint_margin_min_rad"] > 0
    assert row["max_push_force_N"] > row["required_force_N"]
    assert len(row["q_start"]) == len(row["q_end"]) == 7


def test_far_end_of_the_tower_is_unreachable_and_short_shaft_collides(scene):
    far = kinematic_push(scene, "block_09_1", "-y", STUDY)
    assert not far["feasible"] and far["reason"] == "unreachable"
    short = with_tower(real_tower_scene(pusher_shaft_length=0.12), distance=0.60, lateral=0.0, yaw_deg=45)
    assert not kinematic_push(short, "block_09_1", "+y", STUDY)["feasible"]  # fixture runs into the tower
    assert summarize([far])["feasible_pushes"] == 0
