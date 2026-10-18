"""The calibration board shared by every camera script: a 10 x 7 ChArUco on A4 landscape.

Why ChArUco and not a plain checkerboard: every inner corner is identified by its neighbouring ArUco
marker, so the pose is still found when the board is partly out of the D405's narrow close-range view,
cut by the image edge or tilted a lot, which is exactly what happens while the arm moves around it.
25 mm squares fill the 87 x 58 deg D405 view well at 20-40 cm (sharpest range of the camera is 7-50 cm).
The board frame has its origin at the top-left corner of the printed board, x to the right, y down the
page, z pointing into the table (OpenCV convention, right-handed).
"""

import json
from pathlib import Path

import cv2
import numpy as np

SQUARES_X, SQUARES_Y = 10, 7
SQUARE_M = 0.025
MARKER_M = 0.018  # 6 x 6 cells (4 x 4 bits + border) of exactly 3 mm
DICTIONARY = cv2.aruco.DICT_4X4_50
MIN_CORNERS = 8


SCALE_FILE = Path(__file__).parent / "calibration" / "board_scale.json"


def printed_scale() -> float:
    """Measured size of the printed board relative to the design (1.0 = printed at 100 %).

    A printer set to "fit to page" shrinks the board; every distance from the board pose would then be wrong by the
    same factor. Measure the 100 mm bar or a square with a ruler and run ``set_board_scale.py``.
    """
    try:
        return float(json.loads(SCALE_FILE.read_text())["scale"])
    except (OSError, KeyError, ValueError):
        return 1.0


def make_board(scale: float | None = None) -> "cv2.aruco.CharucoBoard":
    """The ChArUco board; ``scale=None`` uses the measured print scale, ``scale=1.0`` the design sizes."""
    k = printed_scale() if scale is None else scale
    return cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), SQUARE_M * k, MARKER_M * k,
                                  cv2.aruco.getPredefinedDictionary(DICTIONARY))


class BoardDetector:
    """Detects the board in a grayscale image and returns its pose in the camera frame."""

    def __init__(self, camera_matrix, dist_coeffs, scale: float | None = None):
        self.scale = printed_scale() if scale is None else scale
        self.board = make_board(self.scale)
        self.detector = cv2.aruco.CharucoDetector(self.board)
        self.aruco = cv2.aruco.ArucoDetector(self.board.getDictionary(), self.detector.getDetectorParameters())
        self.K, self.dist = np.asarray(camera_matrix, float), np.asarray(dist_coeffs, float)

    def _board_markers(self, gray):
        """Markers that can belong to the board: stray patterns in view (other boards, tower stickers) often decode
        as a board ID too, and one duplicate ID makes OpenCV return no corners at all. Keep markers of about the
        median size and, for a repeated ID, the one nearest the other markers."""
        corners, ids, _ = self.aruco.detectMarkers(gray)
        if ids is None or len(ids) < 4:
            return None, None
        ids = ids.ravel()
        side = np.array([np.mean(np.linalg.norm(c.reshape(4, 2) - np.roll(c.reshape(4, 2), 1, axis=0), axis=1)) for c in corners])
        keep = np.flatnonzero((side > 0.6 * np.median(side)) & (side < 1.6 * np.median(side)) & (ids < SQUARES_X * SQUARES_Y // 2))
        centers = np.array([corners[i].reshape(4, 2).mean(axis=0) for i in keep])
        chosen = {}
        for rank, i in enumerate(keep):
            other = np.delete(centers, rank, axis=0)
            nearest = np.min(np.linalg.norm(other - centers[rank], axis=1)) if len(other) else 0.0
            if ids[i] not in chosen or nearest < chosen[ids[i]][1]:
                chosen[ids[i]] = (i, nearest)
        if len(chosen) < 4:
            return None, None
        picked = [i for i, _ in chosen.values()]
        return tuple(corners[i] for i in picked), np.array([[ids[i]] for i in picked], dtype=np.int32)

    def detect(self, gray):
        """Return ``(T_cam_board 4x4, rms_px, n_corners, corners, ids)`` or None."""
        marker_corners, marker_ids = self._board_markers(gray)
        if marker_ids is None:
            return None
        corners, ids, _, _ = self.detector.detectBoard(gray, markerCorners=marker_corners, markerIds=marker_ids)
        if corners is None or len(corners) < MIN_CORNERS:
            return None
        obj, img = self.board.matchImagePoints(corners, ids)
        if len(obj) < MIN_CORNERS:
            return None
        ok, rvec, tvec = cv2.solvePnP(obj, img, self.K, self.dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        proj, _ = cv2.projectPoints(obj, rvec, tvec, self.K, self.dist)
        rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, axis=1))))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
        if T[2, 3] <= 0:
            return None
        return T, rms, len(obj), corners, ids
