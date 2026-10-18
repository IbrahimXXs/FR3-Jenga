"""Pure geometry for the camera scripts (no hardware): transforms, hand-eye solve, tower footprint, projection."""

import math

import cv2
import numpy as np

# Footprint of the tower is the longer block side squared (layers alternate 152 x 150 mm and 150 x 152 mm).
TOWER_SIDE_M = 0.152


def inv(T):
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R.T, -R.T @ t
    return out


def pose(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


def rotation_angle(R) -> float:
    return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def rpy_deg(R):
    """Roll, pitch, yaw (x, y, z fixed-axis, degrees) of a rotation matrix."""
    pitch = -math.asin(np.clip(R[2, 0], -1, 1))
    if abs(R[2, 0]) > 0.999999:
        return 0.0, math.degrees(pitch), math.degrees(math.atan2(-R[0, 1], R[1, 1]))
    return tuple(math.degrees(v) for v in (math.atan2(R[2, 1], R[2, 2]), pitch, math.atan2(R[1, 0], R[0, 0])))


def average_poses(Ts):
    """Mean pose: translations averaged, rotations averaged on SO(3) via the chordal (SVD) mean."""
    R_mean = np.mean([T[:3, :3] for T in Ts], axis=0)
    U, _, Vt = np.linalg.svd(R_mean)
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    return pose(R, np.mean([T[:3, 3] for T in Ts], axis=0))


METHODS = {"park": cv2.CALIB_HAND_EYE_PARK, "tsai": cv2.CALIB_HAND_EYE_TSAI, "horaud": cv2.CALIB_HAND_EYE_HORAUD,
           "andreff": cv2.CALIB_HAND_EYE_ANDREFF, "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS}


def solve_hand_eye(T_base_flange, T_cam_board):
    """Eye-in-hand calibration. Returns a list of results sorted by consistency (best first).

    Each result: dict(method, T_flange_cam, T_base_board, trans_std_mm, rot_std_deg). The board is fixed in
    the world, so T_base_board = T_base_flange @ T_flange_cam @ T_cam_board must be the same for every sample;
    its spread over the samples is the quality measure.
    """
    results = []
    for name, method in METHODS.items():
        # OpenCV's "gripper2base" is T_base_flange and its "target2cam" is T_cam_board; it returns cam2gripper.
        R, t = cv2.calibrateHandEye([T[:3, :3] for T in T_base_flange], [T[:3, 3] for T in T_base_flange],
                                    [T[:3, :3] for T in T_cam_board], [T[:3, 3] for T in T_cam_board], method=method)
        T_fc = pose(R, t)
        boards = [Tb @ T_fc @ Tc for Tb, Tc in zip(T_base_flange, T_cam_board)]
        mean = average_poses(boards)
        trans = np.linalg.norm([b[:3, 3] - mean[:3, 3] for b in boards], axis=1)
        rots = [rotation_angle(mean[:3, :3].T @ b[:3, :3]) for b in boards]
        results.append(dict(method=name, T_flange_cam=T_fc, T_base_board=mean, trans_std_mm=1000 * float(np.sqrt(np.mean(trans ** 2))),
                            rot_std_deg=float(np.sqrt(np.mean(np.square(rots)))), trans_max_mm=1000 * float(trans.max())))
    return sorted(results, key=lambda r: r["trans_std_mm"] + 5 * r["rot_std_deg"])


def tower_footprint_base(distance, lateral, yaw_deg, side=TOWER_SIDE_M):
    """Corners (4 x 2, metres, in the robot base frame) of the tower footprint.

    Same convention as ``fr_jenga.pushability.with_tower``: the tower centre is ``distance`` in front of the
    base (+x), ``lateral`` to the left (+y), and the tower frame is rotated ``yaw_deg`` counter-clockwise.
    """
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    R = np.array([[c, -s], [s, c]])
    local = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * side / 2
    return np.array([distance, lateral]) + local @ R.T


def lift_to_plane(xy, T_base_plane):
    """Give base-frame (x, y) points the height of the plane z = 0 of ``T_base_plane`` (the table / board plane)."""
    xy = np.atleast_2d(xy)
    n, o = T_base_plane[:3, 2], T_base_plane[:3, 3]
    z = o[2] - (n[0] * (xy[:, 0] - o[0]) + n[1] * (xy[:, 1] - o[1])) / n[2]
    return np.column_stack([xy, z])


def project(points_base, T_cam_base, K, dist):
    """Project base-frame 3D points; returns (N x 2 pixels, N bool 'in front of the camera')."""
    pts = np.asarray(points_base, float)
    cam = pts @ T_cam_base[:3, :3].T + T_cam_base[:3, 3]
    front = cam[:, 2] > 0.02
    px = np.full((len(pts), 2), np.nan)
    if front.any():
        px[front] = cv2.projectPoints(pts[front], cv2.Rodrigues(T_cam_base[:3, :3])[0], T_cam_base[:3, 3], K, dist)[0].reshape(-1, 2)
    return px, front


def densify(polygon, per_edge=24):
    """Subdivide a closed polygon so lens distortion bends its edges correctly on screen."""
    out = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        out.extend(a + (b - a) * k / per_edge for k in range(per_edge))
    return np.array(out)
