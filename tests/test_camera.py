import math
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).parents[1] / "camera"))

from board import SQUARE_M, SQUARES_X, SQUARES_Y, BoardDetector, make_board  # noqa: E402
from geometry import inv, lift_to_plane, pose, project, rotation_angle, solve_hand_eye, tower_footprint_base  # noqa: E402


def rot(axis, deg):
    return cv2.Rodrigues(np.radians(deg) * np.asarray(axis, float))[0]


def test_hand_eye_recovers_camera_mount_and_board_position():
    rng = np.random.default_rng(1)
    T_fc = pose(rot([0, 0, 1], 30) @ rot([1, 0, 0], 10), [0.05, -0.03, 0.08])
    T_bb = pose(rot([0, 0, 1], 20), [0.5, 0.1, 0.0])
    flanges, boards = [], []
    for _ in range(20):
        R = rot([1, 0, 0], 180) @ rot([0, 0, 1], rng.uniform(-60, 60)) @ rot([1, 0, 0], rng.uniform(-25, 25)) @ rot([0, 1, 0], rng.uniform(-25, 25))
        T_bf = pose(R, [0.5 + rng.uniform(-.1, .1), 0.1 + rng.uniform(-.1, .1), rng.uniform(0.25, 0.4)])
        T_cb = inv(T_bf @ T_fc) @ T_bb
        T_cb = pose(T_cb[:3, :3] @ rot(rng.normal(size=3), rng.normal(0, 0.1)), T_cb[:3, 3] + rng.normal(0, 0.0005, 3))  # 0.5 mm / 0.1 deg noise
        flanges.append(T_bf), boards.append(T_cb)
    best = solve_hand_eye(flanges, boards)[0]
    assert np.linalg.norm(best["T_flange_cam"][:3, 3] - T_fc[:3, 3]) < 0.004
    assert rotation_angle(best["T_flange_cam"][:3, :3].T @ T_fc[:3, :3]) < 1.0
    assert np.linalg.norm(best["T_base_board"][:3, 3] - T_bb[:3, 3]) < 0.004
    assert best["trans_std_mm"] < 3


def test_tower_footprint_follows_the_simulation_convention():
    corners = tower_footprint_base(0.6, 0.1, 45, 0.152)
    assert np.allclose(corners.mean(axis=0), [0.6, 0.1])
    side = np.linalg.norm(corners[1] - corners[0])
    assert side == pytest.approx(0.152)
    d = corners[1] - corners[0]  # tower +x axis, rotated 45 deg counter-clockwise
    assert math.degrees(math.atan2(d[1], d[0])) == pytest.approx(45)


def test_projection_of_the_board_plane_matches_the_board_pose():
    K = np.array([[650.0, 0, 640], [0, 650, 360], [0, 0, 1]])
    T_cam_board = pose(rot([1, 0, 0], 150), [0.05, 0.02, 0.30])
    T_base_board = pose(rot([0, 0, 1], 10), [0.4, 0.1, 0.02])
    T_cam_base = T_cam_board @ inv(T_base_board)
    xy = np.array([[0.45, 0.12], [0.5, 0.2]])
    px, front = project(lift_to_plane(xy, T_base_board), T_cam_base, K, np.zeros(5))
    assert front.all()
    pts_board = (inv(T_base_board) @ np.column_stack([lift_to_plane(xy, T_base_board), np.ones(2)]).T).T[:, :3]
    assert np.allclose(pts_board[:, 2], 0, atol=1e-9)  # footprint lies in the board plane
    expected, _ = cv2.projectPoints(pts_board, cv2.Rodrigues(T_cam_board[:3, :3])[0], T_cam_board[:3, 3], K, np.zeros(5))
    assert np.allclose(px, expected.reshape(-1, 2), atol=1e-6)


def test_board_is_detected_with_the_right_pose_in_a_rendered_view():
    board = make_board(1.0)
    px_per_sq = 80
    img = board.generateImage((SQUARES_X * px_per_sq, SQUARES_Y * px_per_sq), marginSize=0, borderBits=1)
    img = cv2.copyMakeBorder(img, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    K = np.array([[650.0, 0, 640], [0, 650, 360], [0, 0, 1]])
    T = pose(rot([1, 0, 0], 20) @ rot([0, 1, 0], -15) @ rot([0, 0, 1], 12), [-0.12, -0.08, 0.32])
    scale = SQUARE_M / px_per_sq  # metres per rendered pixel; border shifts the board by 40 px
    src = np.array([[0, 0], [img.shape[1], 0], [img.shape[1], img.shape[0]], [0, img.shape[0]]], np.float32)
    obj = np.column_stack([(src[:, 0] - 40) * scale, (src[:, 1] - 40) * scale, np.zeros(4)])
    dst, _ = cv2.projectPoints(obj, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, np.zeros(5))
    view = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst.reshape(-1, 2).astype(np.float32)), (1280, 720), borderValue=200)
    found = BoardDetector(K, np.zeros(5), scale=1.0).detect(view)
    assert found is not None and found[2] >= 40
    assert np.linalg.norm(found[0][:3, 3] - T[:3, 3]) < 0.002
    assert rotation_angle(found[0][:3, :3].T @ T[:3, :3]) < 1.0


def _load_marker_check():
    import importlib.util

    root = Path(__file__).parents[1] / "camera"
    spec = importlib.util.spec_from_file_location("marker_check", root / "03_check_markers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_planar_fit_recovers_the_tower_offset():
    mc = _load_marker_check()
    rng = np.random.default_rng(3)
    expected = rng.uniform(-0.1, 0.1, (12, 2))
    yaw = math.radians(4.0)
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    measured = expected @ R.T + [0.012, -0.007]
    dx, dy, dyaw, rms = mc.fit_planar(expected, measured)
    assert (dx, dy, dyaw, rms) == pytest.approx((0.012, -0.007, 4.0, 0.0), abs=1e-6)


def test_marker_pose_from_a_rendered_sticker():
    mc = _load_marker_check()
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250), 7, 70)
    img = cv2.copyMakeBorder(marker, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
    K = np.array([[650.0, 0, 640], [0, 650, 360], [0, 0, 1]])
    T = pose(rot([1, 0, 0], 205) @ rot([0, 1, 0], 20), [0.01, -0.02, 0.25])  # marker z points back at the camera
    size, scale = 0.020, 0.020 / 70
    src = np.array([[0, 0], [90, 0], [90, 90], [0, 90]], np.float32)
    obj = np.column_stack([(src[:, 0] - 45) * scale, -(src[:, 1] - 45) * scale, np.zeros(4)])
    dst, _ = cv2.projectPoints(obj, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, np.zeros(5))
    view = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst.reshape(-1, 2).astype(np.float32)), (1280, 720), borderValue=200)
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250), cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(view)
    assert ids is not None and ids.ravel()[0] == 7
    found, _ = mc.marker_pose(corners[0], K, np.zeros(5), size)
    assert np.linalg.norm(found[:3, 3] - T[:3, 3]) < 0.004  # ~1 % depth error for a 52 px marker (no sub-pixel refinement here)
    assert rotation_angle(found[:3, :3].T @ T[:3, :3]) < 5.0
