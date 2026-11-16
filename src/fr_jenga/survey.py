"""Wrist-camera survey of the ArUco-marked tower: reachability and viewpoint planning.

A camera (RealSense D405 by default) is rigidly mounted on the FR3 flange.  This module
builds one kinematic MuJoCo model holding the 54-block tower, the textured marker stickers
and the FR3 with its camera, then answers three questions for a fixed robot base:

* which camera poses can the arm reach without hitting the table, the tower or itself,
* from which of them is each marker actually readable (range, incidence angle, pixel
  size, field of view, occlusion by other blocks), and
* which small set of viewpoints reads every marker, preferably more than once.

Everything is geometry plus inverse kinematics; no physics is stepped.  Joint solutions
use the robot's own joint limits (minus a margin) so they can be replayed on the real FR3.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
import math
import multiprocessing
import os
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np

from .config import ActionConfig, SceneConfig, _positive
from .fr3 import HOME, _numbers, _rotation_error, merge_fr3_assets, mount_fr3
from .hand import FINGER_JOINTS, HAND_END_Z, HAND_TOP_X, MAX_OPENING, attach_franka_hand
from .markers import Marker, MarkerConfig, add_stickers, markers_for_blocks
from .scene import build_scene

CAMERA_BODY = "wrist_camera"
IK_STARTS = (
    HOME,
    np.array([0.0, 0.3, 0.0, -2.4, 0.0, 2.5, -0.7853]),
    np.array([0.5, -0.3, 0.3, -2.0, 0.0, 1.8, -0.7853]),
    np.array([-0.5, -0.3, -0.3, -2.0, 0.0, 1.8, -0.7853]),
    np.array([0.0, 0.6, 0.0, -1.2, 0.0, 1.8, -0.7853]),
)


def real_tower_scene(**overrides: Any) -> SceneConfig:
    """The physical tower: 54 blocks of 152 x 50 x 30 mm (about 0.12 kg of pine each)."""
    values: dict[str, Any] = dict(scene="tower", block_dimensions=(0.152, 0.050, 0.030), block_mass=0.12)
    values.update(overrides)
    return SceneConfig(**values)


@dataclass(frozen=True)
class CameraConfig:
    """Pinhole camera on the flange.  Optical frame is OpenCV (x right, y down, z forward).

    ``mount_position`` is the optical centre in the flange frame (z out of the flange);
    ``mount_rpy_deg`` rotates the optical frame relative to the flange frame.
    The default is the D405 at 1280 x 720 (58 degrees vertical field of view), centred on
    the flange axis and looking along it.  The real bracket is not known to this repo.
    """
    width: int = 1280
    height: int = 720
    fovy_deg: float = 58.0
    mount_position: tuple[float, float, float] = (0.0, 0.0, 0.05)
    mount_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    housing: tuple[float, float, float] = (0.042, 0.042, 0.023)  # D405 body (W x H x D), collision proxy
    # Centre of the housing in the optical frame; None keeps the old placement (back of the box at the optical
    # centre). The D405 colour frame sits at the left imager, 4.2 mm behind the front glass and 9 mm to the
    # left of the housing centre: (+0.009, 0, -(0.023 / 2 - 0.0042)).
    housing_offset: tuple[float, float, float] | None = None
    min_range: float = 0.10  # m, depth along the optical axis
    max_range: float = 0.45
    max_incidence_deg: float = 60.0  # between marker normal and the direction to the camera
    min_marker_px: float = 24.0  # shortest projected side (about 3.5 px per ArUco cell)
    border_px: float = 12.0  # all corners must lie this far inside the image

    @property
    def focal(self) -> float:
        return (self.height / 2) / math.tan(math.radians(self.fovy_deg) / 2)

    @property
    def matrix(self) -> np.ndarray:
        return np.array([[self.focal, 0, self.width / 2], [0, self.focal, self.height / 2], [0, 0, 1.0]])

    def validate(self) -> None:
        for name in ("width", "height", "fovy_deg", "min_range", "max_range", "max_incidence_deg", "min_marker_px"):
            _positive(name, getattr(self, name))
        _positive("border_px", self.border_px, allow_zero=True)
        if len(self.mount_position) != 3 or len(self.mount_rpy_deg) != 3 or len(self.housing) != 3:
            raise ValueError("mount_position, mount_rpy_deg and housing need three values each")
        if self.housing_offset is not None and len(self.housing_offset) != 3:
            raise ValueError("housing_offset needs three values")
        if self.min_range >= self.max_range or not 0 < self.max_incidence_deg < 90:
            raise ValueError("need min_range < max_range and 0 < max_incidence_deg < 90")

    def mount_rotation(self) -> np.ndarray:
        roll, pitch, yaw = np.radians(self.mount_rpy_deg)
        return _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)


@dataclass(frozen=True)
class HandConfig:
    """The real Franka Hand (``hand.py``) on the flange, with its two fingers.

    ``gripper_width`` is the total finger opening [m] used for collision checks and display (0.08 = fully
    open, the worst case for sweeping the fingers through the scene; 0 = closed).
    """
    enabled: bool = False  # opt in with "hand": {"enabled": true}; configs/survey-real.json does
    gripper_width: float = MAX_OPENING
    # The pushing tool held by the fingers: a cube handle clamped at the TCP and a rod along the hand's z axis (the finger
    # direction) starting at the cube's far face. Off by default.
    tool: bool = False
    tool_cube: tuple[float, float, float] = (0.032, 0.032, 0.040)  # handle: across the fingers, other horizontal, along the tool
    tool_rod_radius: float = 0.0075
    tool_rod_length: float = 0.200
    # direction of the rod in the hand frame: (0, 0, 1) = along the fingers (the grasp in use); (+-1, 0, 0) = the handle gripped from its
    # side, the rod sticking out sideways (operator's idea, 2026-11-13: "the gripper can be 90 degrees rotated"; study only so far)
    tool_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def validate(self) -> None:
        if not 0.0 <= self.gripper_width <= MAX_OPENING:
            raise ValueError(f"gripper_width must be within [0, {MAX_OPENING}] m")


@dataclass(frozen=True)
class ToolStandConfig:
    """The pushing tool standing upright in its 3D-printed socket on the table (digital twin of the real pick-up place).

    ``x``, ``y`` are the tool axis in the robot base frame (z = 0 at the table); ``cube_top`` the height of the marker plane.
    Sizes follow the real tool: 240 mm long, a cube handle (across x along the closing axis) and a 15 mm rod. The socket
    size is an estimate (the camera never sees it from above). ``marker_yaw_deg`` is the marker's x axis direction.
    """
    enabled: bool = False
    x: float = 0.294
    y: float = 0.3757
    cube_top: float = 0.2382  # stereo reading of the marker plane from the pre-grasp pose
    cube: tuple[float, float, float] = (0.032, 0.032, 0.040)
    rod_radius: float = 0.0075
    total_length: float = 0.240
    socket_radius: float = 0.017  # assumed
    socket_height: float = 0.030  # assumed
    marker_mm: float = 28.59
    marker_id: int = 200
    marker_yaw_deg: float = 100.8  # marker x axis (-0.188, 0.982) in the base frame

    def validate(self) -> None:
        _positive("cube_top", self.cube_top)


@dataclass(frozen=True)
class PlanningConfig:
    distances: tuple[float, ...] = (0.22, 0.32)  # camera-to-marker candidates, m
    azimuths_deg: tuple[float, ...] = (-45.0, -25.0, 0.0, 25.0, 45.0)  # about world z, from the face normal
    elevations_deg: tuple[float, ...] = (-10.0, 15.0, 35.0)
    rolls_deg: tuple[float, ...] = (0.0, -90.0, 90.0, 180.0)  # tried in order about the optical axis
    clearance: float = 0.02  # m kept between the robot/camera and table, tower, pedestal
    joint_margin: float = 0.25  # rad kept from every joint limit (franka/franka_common.py uses 0.10 for tiny moves)
    max_home_deviation: float = 1.8  # rad; rejects contorted arm branches far from the HOME posture
    views_per_marker: int = 2
    max_viewpoints: int = 40
    ik_random_starts: int = 4
    ik_iterations: int = 120
    workers: int = 0  # 0 = all cores
    seed: int = 0
    # Extra static obstacles as (x, y, z, half_x, half_y, half_z) in the ROBOT BASE frame (x ahead, y left, z up,
    # z = 0 at the table). The real lab has things the model does not know; list them here.
    keep_out: tuple[tuple[float, float, float, float, float, float], ...] = ()
    # Walls of the room, same box format and frame. Kept apart from keep_out because some planning worlds replace keep_out with their own
    # boxes (plan_tool_pick); a wall must be in every world (2026-11-14: the move to marker 23's waypoint swung the wrist ~57 cm behind the
    # base and hit the wall behind the robot: cartesian reflex).
    walls: tuple[tuple[float, float, float, float, float, float], ...] = ()

    def validate(self) -> None:
        for name in ("distances", "azimuths_deg", "elevations_deg", "rolls_deg"):
            if not getattr(self, name):
                raise ValueError(f"{name} must not be empty")
        _positive("clearance", self.clearance, allow_zero=True)
        _positive("joint_margin", self.joint_margin, allow_zero=True)
        _positive("max_home_deviation", self.max_home_deviation)
        for name in ("views_per_marker", "max_viewpoints", "ik_iterations"):
            _positive(name, getattr(self, name))


@dataclass(frozen=True)
class SurveyConfig:
    scene: SceneConfig = field(default_factory=real_tower_scene)
    camera: CameraConfig = field(default_factory=CameraConfig)
    marker: MarkerConfig = field(default_factory=MarkerConfig)
    planning: PlanningConfig = field(default_factory=PlanningConfig)
    hand: HandConfig = field(default_factory=HandConfig)
    tool_stand: ToolStandConfig = field(default_factory=ToolStandConfig)

    @classmethod
    def from_dict(cls, settings: dict[str, Any]) -> "SurveyConfig":
        unknown = set(settings) - {"scene", "camera", "marker", "planning", "hand", "tool_stand"}
        if unknown:
            raise ValueError(f"Unknown survey sections: {sorted(unknown)}")

        def build(kind, values):
            known = {f.name for f in fields(kind)}
            if set(values) - known:
                raise ValueError(f"Unknown {kind.__name__} settings: {sorted(set(values) - known)}")
            return kind(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})

        return cls(scene=build(SceneConfig, {**_scene_defaults(), **settings.get("scene", {})}),
                   camera=build(CameraConfig, settings.get("camera", {})),
                   marker=build(MarkerConfig, settings.get("marker", {})),
                   planning=build(PlanningConfig, {k: (tuple(tuple(b) for b in v) if k in ("keep_out", "walls") else v)
                                                   for k, v in settings.get("planning", {}).items()}),
                   hand=build(HandConfig, settings.get("hand", {})),
                   tool_stand=build(ToolStandConfig, settings.get("tool_stand", {})))

    def validate(self) -> None:
        self.scene.validate()
        self.camera.validate()
        self.marker.validate()
        self.planning.validate()
        self.hand.validate()
        self.tool_stand.validate()
        for box in (*self.planning.keep_out, *self.planning.walls):
            if len(box) != 6 or min(box[3:]) <= 0:
                raise ValueError("keep_out boxes are (x, y, z, half_x, half_y, half_z) with positive half sizes")
        if self.scene.scene != "tower":
            raise ValueError("the survey needs the 54-block tower scene")
        if self.marker.size > min(self.scene.block_dimensions[1:]):
            raise ValueError("marker does not fit on the block end face")


def _scene_defaults() -> dict[str, Any]:
    return dict(scene="tower", block_dimensions=(0.152, 0.050, 0.030), block_mass=0.12)


def _rot_x(a: float) -> np.ndarray:
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def _rot_y(a: float) -> np.ndarray:
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def _rot_z(a: float) -> np.ndarray:
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def _quat(matrix: np.ndarray) -> np.ndarray:
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(matrix).ravel())
    return quat


@dataclass
class Viewpoint:
    q: np.ndarray
    position: np.ndarray  # camera optical centre, world frame
    rotation: np.ndarray  # camera (OpenCV) axes, world frame
    visible: dict[int, tuple[float, float, float]]  # marker id -> (distance m, incidence deg, min side px)
    source: int = -1  # marker the candidate was aimed at


class SurveyWorld:
    """Kinematic scene: tower + stickers + FR3 with a wrist camera."""

    def __init__(self, config: SurveyConfig, texture_dir: Path,
                 marker_ids: dict[tuple[str, str], int] | None = None):
        """``marker_ids`` maps ``(block name, end)`` to the sticker ID on that end (default: the numbered order of
        the sticker sheet). A shuffled mapping models a tower whose blocks were stacked in arbitrary order."""
        config.validate()
        self.config = config
        scene = config.scene
        built = build_scene(scene, ActionConfig(target="block_00_1"))
        self.blocks = built.metadata["blocks"]
        self.markers = markers_for_blocks(self.blocks, config.marker, scene.tower_yaw)
        if marker_ids is not None:
            for m in self.markers:
                m.id = marker_ids[(m.block, m.end)]
            self.markers.sort(key=lambda m: m.id)
        world = ET.fromstring(built.xml)
        worldbody = world.find("worldbody")
        assert worldbody is not None
        pusher = worldbody.find("body[@name='pusher']")
        if pusher is not None:
            worldbody.remove(pusher)
        for section in ("actuator", "sensor"):
            node = world.find(section)
            if node is not None:
                world.remove(node)
        contact = world.find("contact")
        if contact is not None:  # block/block pairs are not needed for a static tower
            world.remove(contact)
        self._fit_table(worldbody)
        add_stickers(world, self.markers, self.blocks, config.marker, texture_dir)
        robot_path = Path(__file__).resolve().parents[2] / "vendor" / "mujoco_menagerie" / "franka_fr3" / "fr3.xml"
        if not robot_path.exists():
            raise FileNotFoundError(f"Menagerie FR3 not found: {robot_path}. Run scripts/setup.sh first.")
        robot = ET.parse(robot_path).getroot()
        merge_fr3_assets(world, robot, robot_path)
        robot_base, self.base_position, _ = mount_fr3(world, robot, scene)
        self._add_camera(robot_base)
        self._add_hand(world, robot_base)
        self._add_keep_out(worldbody)
        self._add_tool_stand(world, worldbody, texture_dir)
        self.xml = ET.tostring(world, encoding="unicode")
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.gripper_width = config.hand.gripper_width
        self._index()
        if config.tool_stand.enabled:
            self.set_tool_state("standing")

    def _fit_table(self, worldbody: ET.Element) -> None:
        """One table under both the tower and the robot base (the base sits at table height)."""
        scene = self.config.scene
        table = worldbody.find("geom[@name='table']")
        assert table is not None
        half = np.asarray(scene.table_half_size)
        xs = [scene.tower_xy[0] - 0.45, scene.tower_xy[0] + 0.45, scene.robot_base_position[0] - 0.30,
              scene.robot_base_position[0] + 0.30]
        ys = [scene.tower_xy[1] - 0.45, scene.tower_xy[1] + 0.45, scene.robot_base_position[1] - 0.30,
              scene.robot_base_position[1] + 0.30]
        center = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, scene.table_top - half[2]]
        table.set("pos", _numbers(center))
        table.set("size", _numbers([(max(xs) - min(xs)) / 2, (max(ys) - min(ys)) / 2, half[2]]))

    def _add_camera(self, robot_base: ET.Element) -> None:
        cam = self.config.camera
        link7 = robot_base.find(".//body[@name='fr3_link7']")
        assert link7 is not None
        position = np.array([0.0, 0.0, 0.107]) + np.asarray(cam.mount_position)  # attachment_site is at z = 0.107
        body = ET.SubElement(link7, "body", name=CAMERA_BODY, pos=_numbers(position),
                             quat=_numbers(_quat(cam.mount_rotation())))
        ET.SubElement(body, "site", name="camera_optical", size="0.002", rgba="1 0 0 1")
        # MuJoCo cameras look along -z with y up: the OpenCV frame turned 180 degrees about x.
        ET.SubElement(body, "camera", name="wrist_cam", quat="0 1 0 0", fovy=str(cam.fovy_deg),
                      resolution=f"{cam.width} {cam.height}")
        hx, hy, hz = np.asarray(cam.housing) / 2
        center = np.array([0.0, 0.0, -hz]) if cam.housing_offset is None else np.asarray(cam.housing_offset, float)
        self.camera_housing_center = center
        ET.SubElement(body, "geom", name="fr3_camera_housing", type="box", pos=_numbers(center),
                      size=_numbers([hx, hy, hz]), group="3", mass="0", rgba="0.15 0.15 0.18 1")
        # Visible D405: dark body plus the two imagers on the front glass (cosmetic, no collisions). The colour frame
        # origin is the left imager; the right imager is one 18 mm baseline further along +x.
        ET.SubElement(body, "geom", name="d405_visual_body", type="box", pos=_numbers(center), size=_numbers([hx, hy, hz]),
                      contype="0", conaffinity="0", group="2", mass="0", rgba="0.12 0.12 0.14 1")
        if cam.housing_offset is not None:
            for i, x in enumerate((0.0, 0.018)):
                ET.SubElement(body, "geom", name=f"d405_visual_imager{i}", type="cylinder", contype="0", conaffinity="0",
                              group="2", mass="0", pos=_numbers([x, 0.0, center[2] + hz - 0.0004]),
                              euler="0 0 0", size="0.0045 0.0006", rgba="0.02 0.03 0.08 1")
        # Bracket: a capsule from the flange to the back of the housing. With the hand model enabled it is replaced by
        # a spacer between the hand's top face and the housing base (see _add_hand).
        flange = cam.mount_rotation().T @ -np.asarray(cam.mount_position)
        if not self.config.hand.enabled:
            ET.SubElement(body, "geom", name="fr3_camera_bracket", type="capsule", group="3", mass="0",
                          fromto=_numbers([*flange, 0, 0, -2 * hz]), size=str(min(hx, hy) * 0.7), rgba="0.3 0.3 0.33 1")

    def _add_hand(self, world: ET.Element, robot_base: ET.Element) -> None:
        if not self.config.hand.enabled:
            return
        link7 = robot_base.find(".//body[@name='fr3_link7']")
        assert link7 is not None
        attach_franka_hand(world, link7)
        if self.config.hand.tool:
            self._add_held_tool(link7)
        # The camera bracket is modelled as a capsule from the flange, which passes through the hand body;
        # the real bracket clamps onto it. Camera and hand never collide with each other.
        contact = world.find("contact")
        assert contact is not None
        for body in ("fh_hand", "fh_left_finger", "fh_right_finger"):
            ET.SubElement(contact, "exclude", body1=CAMERA_BODY, body2=body)
        self._add_spacer(robot_base)

    def _add_held_tool(self, link7: ET.Element) -> None:
        """The tool in the fingers: a collision cube and rod (group 3) with visible copies (group 2), in the hand body."""
        hand = self.config.hand
        body = link7.find("body[@name='fh_hand']")
        assert body is not None
        z0 = 0.1034  # the TCP, at the centre of the cube
        cx, cy, cz = hand.tool_cube
        ax = np.asarray(hand.tool_axis, float)
        ax = ax / np.linalg.norm(ax)
        tcp = np.array([0.0, 0.0, z0])
        r0, r1 = tcp + ax * cz / 2, tcp + ax * (cz / 2 + hand.tool_rod_length)
        for name, kw in (("fh_tool_cube", dict(type="box", pos=_numbers(tcp), size=_numbers([cx / 2, cy / 2, cz / 2]), zaxis=_numbers(ax))),
                         ("fh_tool_rod", dict(type="cylinder", fromto=_numbers([*r0, *r1]), size=str(hand.tool_rod_radius)))):
            ET.SubElement(body, "geom", name=name, group="3", mass="0", rgba="0.9 0.9 0.9 1", **kw)
            ET.SubElement(body, "geom", name=name + "_visual", group="2", mass="0", contype="0", conaffinity="0", rgba="0.95 0.95 0.95 1", **kw)
        self.tool_tip_in_hand = r1
        # a Jenga block held in the fingers (two-step extraction: carried from the far side to the top); off until set_held_block() places it.
        # 1 mm narrower than the block so the pads touching it are not counted as a self-collision
        L, W, H = self.config.scene.block_dimensions
        ET.SubElement(body, "geom", name="fh_held_block", type="box", pos=_numbers([0, 0, z0]), size=_numbers([L / 2, W / 2 - 0.001, H / 2]),
                      group="3", mass="0", rgba="0.85 0.65 0.4 1")

    def _camera_in_hand(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Camera rotation, optical centre and housing centre in the hand frame (flange turned -45 deg about z)."""
        cam = self.config.camera
        to_hand = _rot_z(math.radians(45.0))
        rotation = to_hand @ cam.mount_rotation()
        position = to_hand @ np.asarray(cam.mount_position)
        return rotation, position, position + rotation @ self.camera_housing_center

    def _add_spacer(self, robot_base: ET.Element) -> None:
        """Plate between the hand's top face and the camera base (visual + collision), sized from the geometry."""
        cam = self.config.camera
        camera = robot_base.find(f".//body[@name='{CAMERA_BODY}']")
        assert camera is not None
        hx, hy, hz = np.asarray(cam.housing) / 2
        rotation, _, housing_hand = self._camera_in_hand()
        if rotation[0, 1] > -0.9:  # camera "down" must point at the hand's top face (the +x side of the hand frame)
            self.mount_gap = None
            return
        gap = float(housing_hand[0] - hy - HAND_TOP_X)  # housing base to hand top face
        self.mount_gap = gap
        if gap <= 0.0005:
            return
        center = self.camera_housing_center
        pos = _numbers([center[0], center[1] + hy + gap / 2, center[2]])
        size = _numbers([hx, gap / 2, hz])
        ET.SubElement(camera, "geom", name="fr3_camera_spacer", type="box", pos=pos, size=size, group="3", mass="0",
                      rgba="0.3 0.3 0.33 1")
        ET.SubElement(camera, "geom", name="d405_visual_spacer", type="box", pos=pos, size=size, contype="0", conaffinity="0",
                      group="2", mass="0", rgba="0.35 0.35 0.38 1")

    def mount_report(self) -> dict[str, float]:
        """Where the camera housing sits relative to the hand, in mm (compare with a ruler on the real robot)."""
        hy, hz = self.config.camera.housing[1] / 2, self.config.camera.housing[2] / 2
        rotation, _, housing_hand = self._camera_in_hand()
        front_z = float((housing_hand + rotation @ np.array([0.0, 0.0, hz]))[2])
        return dict(gap_hand_top_to_camera_base_mm=1000 * float(housing_hand[0] - hy - HAND_TOP_X),
                    camera_front_to_plastic_end_mm=1000 * (HAND_END_Z - front_z),
                    housing_offset_along_finger_axis_mm=1000 * float(housing_hand[1]))

    def _add_tool_stand(self, world: ET.Element, worldbody: ET.Element, texture_dir: Path) -> None:
        """Static tool + socket at the pick-up place: collision geoms (group 3) and visible copies (group 2)."""
        t = self.config.tool_stand
        self.tool_stand_geoms = []
        if not t.enabled:
            return
        base = np.asarray(self.config.scene.robot_base_position)
        top_z = base[2] + t.cube_top
        cx, cy, cz = t.cube
        centre = np.array([base[0] + t.x, base[1] + t.y])
        yaw = math.radians(t.marker_yaw_deg)
        quat = _numbers(_quat(_rot_z(yaw)))
        # texture for the marker on the cube top: white cube face with the black marker centred
        side = round(t.marker_mm * 10)
        size_px = round(cx * 1000 * 10)
        code = cv2.aruco.generateImageMarker(self.config.marker.aruco_dictionary(), t.marker_id, side, borderBits=1)
        image = np.full((size_px, size_px), 255, np.uint8)
        o = (size_px - side) // 2
        image[o:o + side, o:o + side] = code
        texture_dir.mkdir(parents=True, exist_ok=True)
        path = texture_dir / f"tool_marker_{t.marker_id}.png"
        cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
        asset = world.find("asset")
        if asset is None:
            asset = ET.SubElement(world, "asset")
        ET.SubElement(asset, "texture", name="tex_tool_marker", type="2d", file=str(path.resolve()))
        ET.SubElement(asset, "material", name="mat_tool_marker", texture="tex_tool_marker", texuniform="false", specular="0", shininess="0", reflectance="0")
        body = ET.SubElement(worldbody, "body", name="tool_stand", pos=_numbers([centre[0], centre[1], 0.0]), quat=quat)
        z_cube_centre = top_z - cz / 2
        z_rod_top, z_rod_bottom = top_z - cz, top_z - t.total_length
        specs = [
            ("tool_cube", dict(type="box", pos=_numbers([0, 0, z_cube_centre]), size=_numbers([cx / 2, cy / 2, cz / 2])), "0.93 0.93 0.93 1"),
            ("tool_rod", dict(type="cylinder", fromto=_numbers([0, 0, z_rod_top, 0, 0, z_rod_bottom]), size=str(t.rod_radius)), "0.96 0.96 0.96 1"),
            ("tool_socket", dict(type="cylinder", fromto=_numbers([0, 0, base[2], 0, 0, base[2] + t.socket_height]), size=str(t.socket_radius)), "0.97 0.97 0.97 1"),
        ]
        # the body origin is on the table at the tool axis: heights above are absolute world z
        for name, kw, rgba in specs:
            ET.SubElement(body, "geom", name=f"{name}_col", group="3", contype="1", conaffinity="1", rgba=rgba, **kw)
            ET.SubElement(body, "geom", name=f"{name}_vis", group="2", contype="0", conaffinity="0", rgba=rgba, **kw)
        ET.SubElement(body, "geom", name="tool_marker_vis", type="box", group="2", contype="0", conaffinity="0",
                      pos=_numbers([0, 0, top_z + 5e-5]), size=_numbers([cx / 2, cy / 2, 5e-5]), material="mat_tool_marker")
        self.tool_stand_geoms = ["tool_cube_col", "tool_rod_col", "tool_socket_col", "tool_cube_vis", "tool_rod_vis", "tool_socket_vis", "tool_marker_vis"]

    def set_tool_state(self, state: str, collide_standing: bool = True) -> None:
        """Where the tool is: ``standing`` in the socket, ``held`` in the fingers, or ``none``.

        Visible copies appear/disappear; collision geoms follow. ``collide_standing=False`` keeps the standing tool visible
        but non-colliding (the fingers must straddle it while grasping).
        """
        model = self.model
        for name in self.tool_stand_geoms:
            gid = model.geom(name).id
            visible = state == "standing"
            if name == "tool_socket_col":
                # (2026-11-16, marker 17: the approach to a layer-2 face touched the socket) the socket stays where it is whether the tool is in it
                # or in the hand: always an obstacle (the lift out of it and the insertion are lines checked from 40 mm up or not at all)
                model.geom_contype[gid], model.geom_conaffinity[gid] = (2, 0)
            elif name.endswith("_col"):
                model.geom_contype[gid], model.geom_conaffinity[gid] = ((2, 0) if (visible and collide_standing) else (0, 0))
            elif name == "tool_socket_vis":
                model.geom_rgba[gid, 3] = 1.0
            else:
                model.geom_rgba[gid, 3] = 1.0 if visible else 0.0
        for name in ("fh_tool_cube", "fh_tool_rod", "fh_tool_cube_visual", "fh_tool_rod_visual"):
            try:
                gid = model.geom(name).id
            except KeyError:
                continue
            held = state == "held"
            if name.endswith("_visual"):
                model.geom_rgba[gid, 3] = 1.0 if held else 0.0
            else:
                model.geom_contype[gid], model.geom_conaffinity[gid] = (1, 3) if held else (0, 0)

    def _add_keep_out(self, worldbody: ET.Element) -> None:
        base = np.asarray(self.config.scene.robot_base_position)
        for i, (x, y, z, hx, hy, hz) in enumerate(self.config.planning.keep_out):
            ET.SubElement(worldbody, "geom", name=f"keep_out_{i}", type="box", contype="1", conaffinity="1", group="3",  # group 3: planning only, never occludes a marker's line of sight
                          pos=_numbers([base[0] + x, base[1] + y, base[2] + z]), size=_numbers([hx, hy, hz]),
                          rgba="1 0.3 0.3 0.4")
        for i, (x, y, z, hx, hy, hz) in enumerate(self.config.planning.walls):
            ET.SubElement(worldbody, "geom", name=f"keep_out_wall_{i}", type="box", contype="1", conaffinity="1", group="3",
                          pos=_numbers([base[0] + x, base[1] + y, base[2] + z]), size=_numbers([hx, hy, hz]), rgba="0.6 0.6 0.6 0.3")

    def _index(self) -> None:
        model = self.model
        self.joints = np.array([model.joint(f"fr3_joint{i}").id for i in range(1, 8)])
        self.qadr = model.jnt_qposadr[self.joints]
        self.dadr = model.jnt_dofadr[self.joints]
        self.lo, self.hi = model.jnt_range[self.joints].T
        self.finger_qadr = [int(model.jnt_qposadr[model.joint(n).id]) for n in FINGER_JOINTS] if self.config.hand.enabled else []
        self.site = model.site("camera_optical").id
        self.camera_id = model.camera("wrist_cam").id
        base = model.body("fr3_link0").id
        robot_bodies = {base}
        for body in range(model.nbody):
            parent = body
            while parent != 0:
                if parent == base:
                    robot_bodies.add(body)
                parent = int(model.body_parentid[parent])
        robot, link0 = [], []
        for gid in range(model.ngeom):
            if int(model.geom_bodyid[gid]) in robot_bodies and model.geom_contype[gid] + model.geom_conaffinity[gid] > 0:
                robot.append(gid)
                if int(model.geom_bodyid[gid]) == base:
                    link0.append(gid)
        self.robot_geoms = set(robot)
        self.link0_geoms = set(link0)
        self.env_geoms = {g for g in range(model.ngeom) if g not in self.robot_geoms and model.geom_contype[g] + model.geom_conaffinity[g] > 0}
        # Static environment collides only with the robot; blocks never test against each other.
        for gid in self.env_geoms:
            model.geom_contype[gid], model.geom_conaffinity[gid] = 2, 0
        self.tower_geoms = [int(model.geom(m.block + "_geom").id) for m in self.markers]
        for gid in self.robot_geoms:
            model.geom_conaffinity[gid] = 3
            model.geom_margin[gid] = self.config.planning.clearance
        self.block_geom = {m.id: model.geom(m.block + "_geom").id for m in self.markers}
        self.centers = np.array([m.center for m in self.markers])
        self.normals = np.array([m.normal for m in self.markers])
        self.corners = np.array([m.corners for m in self.markers])
        pulled = self.centers[:, None, :] + 0.85 * (self.corners - self.centers[:, None, :])
        self.ray_points = np.concatenate((self.centers[:, None, :], pulled), axis=1)  # (M, 5, 3)
        self.ids = [m.id for m in self.markers]
        self.group_mask = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)  # blocks, table, pedestal only
        self._rng = np.random.default_rng(self.config.planning.seed)
        self._geomid = np.zeros(1, dtype=np.int32)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        self.set_held_block(None)  # counted among the robot's geoms above, off until a block is held

    def set_held_block(self, pos=None, rot=None, margin: float = 0.0) -> None:
        """A block in the hand for collision checks: its centre ``pos`` and rotation ``rot`` (3x3) in the hand frame; None = no block.
        ``margin`` grows the box on every side (a free-space planner then keeps the held block that far from everything)."""
        try:
            gid = self.model.geom("fh_held_block").id
        except KeyError:
            return
        if not hasattr(self, "_held_size0"):
            self._held_size0 = self.model.geom_size[gid].copy()
        size = self._held_size0 + margin
        self.model.geom_size[gid] = size
        self.model.geom_rbound[gid] = float(np.linalg.norm(size))  # the broad phase uses these: they must grow with the box
        if hasattr(self.model, "geom_aabb"):
            self.model.geom_aabb[gid] = np.concatenate([np.zeros(3), size])
        if pos is None:
            self.model.geom_contype[gid], self.model.geom_conaffinity[gid] = 0, 0
            return
        from scipy.spatial.transform import Rotation

        x, y, z, w = Rotation.from_matrix(np.asarray(rot, float)).as_quat()
        self.model.geom_pos[gid], self.model.geom_quat[gid] = pos, (w, x, y, z)
        if hasattr(self.model, "geom_sameframe"):  # compiled with the body's rotation, MuJoCo would ignore the new geom_quat
            self.model.geom_sameframe[gid] = 0
        self.model.geom_contype[gid], self.model.geom_conaffinity[gid] = 1, 3

    def set_tower_collidable(self, collidable: bool) -> None:
        """Include or ignore the 54 blocks in robot collision checks (the table etc. always count).

        Used while the physical tower is not on the table: motions are planned against the virtual tower,
        except a first leg out of a pose that overlaps it.
        """
        for gid in self.tower_geoms:
            self.model.geom_contype[gid] = 2 if collidable else 0

    # -- kinematics ---------------------------------------------------------------------
    def set_q(self, q: np.ndarray) -> None:
        self.data.qpos[self.qadr] = q
        if self.finger_qadr:
            self.data.qpos[self.finger_qadr] = self.gripper_width / 2
        mujoco.mj_kinematics(self.model, self.data)

    def set_gripper(self, width: float) -> None:
        """Total finger opening [m]; applies to the next ``set_q`` and to all collision checks."""
        self.gripper_width = float(np.clip(width, 0.0, MAX_OPENING))

    def camera_pose(self, q: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if q is not None:
            self.set_q(q)
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def flange_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Flange (libfranka O_T_F) pose in the world frame."""
        self.set_q(q)
        link7 = self.model.body("fr3_link7").id
        rotation = self.data.xmat[link7].reshape(3, 3)
        return self.data.xpos[link7] + rotation @ np.array([0, 0, 0.107]), rotation.copy()

    def collisions(self, q: np.ndarray) -> list[str]:
        """Robot-environment contacts closer than the clearance, and self-penetration."""
        self.set_q(q)
        mujoco.mj_collision(self.model, self.data)
        found = set()
        for contact in self.data.contact[:self.data.ncon]:
            pair = {int(contact.geom1), int(contact.geom2)}
            robot, env = pair & self.robot_geoms, pair & self.env_geoms
            if len(robot) == 2:
                bad = contact.dist < -1e-4
            elif robot and env:
                bad = contact.dist < self.config.planning.clearance and not robot <= self.link0_geoms
            else:
                continue
            if bad:
                found.add(" / ".join(self.model.geom(g).name or f"body:{self.model.body(self.model.geom_bodyid[g]).name}" for g in sorted(pair)))
        found.update(self.self_clearance_violations())
        return sorted(found)

    # (2026-11-13) The FR3 firmware stops any motion whose links come near each other ("self_collision_avoidance_violation"), with a margin
    # of its own; this model only knew actual self-penetration. Marker 51's 40 % push (hand roll 0, shoulder raised) was stopped with the rod
    # in the tower. Measured over all 47 logged pushes: the refused pose had link2-link5 33.6 mm (accepted >= 46.1), hand-link2 56.2 mm
    # (accepted >= 78.6), link2-link7 73.8 mm (accepted >= 114.7). Every plan (OMPL, straight lines, reach, carry, scan tour) now keeps:
    # 17:10: a scan leg (view 7 -> 8) was stopped the same way with the hand near the BASE: hand-link0 26.6 mm (all 2082 accepted poses,
    # scan views and push ends, >= 60), fingers-link1 53 (>= 100), link7-link0 44.5 (>= 66.7)
    _DISTAL = ("fr3_link7", "fh_hand", "wrist_camera", "fh_left_finger", "fh_right_finger")
    SELF_CLEARANCE = (("fr3_link2", ("fr3_link5",), 0.040),
                      ("fr3_link2", _DISTAL, 0.065),
                      ("fr3_link0", _DISTAL, 0.045),
                      ("fr3_link1", _DISTAL, 0.045))

    def relax_self_clearance(self, q) -> list:
        """For a path that STARTS in a pose below the self-clearance (the robot was stopped there): each pair's limit becomes at most its
        distance at ``q`` minus 3 mm, so the way out never brings links closer than they are now. Returns the previous limits for
        ``restore_self_clearance``."""
        self.set_q(q)
        self.self_clearance_violations()  # builds the pair list
        saved = list(self._self_pairs)
        self._self_pairs = [(a, b, min(limit, mujoco.mj_geomDistance(self.model, self.data, a, b, limit + 0.01, None) - 0.003), na, nb)
                            for a, b, limit, na, nb in saved]
        return saved

    def restore_self_clearance(self, saved) -> None:
        self._self_pairs = saved

    def self_clearance_violations(self) -> list[str]:
        """Robot link pairs nearer than SELF_CLEARANCE at the current pose (set_q first), as 'self-clearance A / B NN mm'."""
        if not hasattr(self, "_self_pairs"):
            self._self_pairs = []
            by_body = {}
            for g in self.robot_geoms:
                by_body.setdefault(self.model.body(self.model.geom_bodyid[g]).name, []).append(g)
            for near, others, limit in self.SELF_CLEARANCE:
                for other in others:
                    for a in by_body.get(near, []):
                        for b in by_body.get(other, []):
                            self._self_pairs.append((a, b, limit, near, other))
        out = []
        for a, b, limit, na, nb in self._self_pairs:
            if self.model.geom_contype[b] == 0 and self.model.geom_conaffinity[b] == 0:
                continue  # switched off (e.g. no block held)
            if np.linalg.norm(self.data.geom_xpos[a] - self.data.geom_xpos[b]) - self.model.geom_rbound[a] - self.model.geom_rbound[b] > limit:
                continue  # bounding spheres already far enough apart
            dist = mujoco.mj_geomDistance(self.model, self.data, a, b, limit + 0.01, None)
            if dist < limit:
                out.append(f"self-clearance {na} / {nb} {1000 * dist:.0f} mm (min {1000 * limit:.0f})")
        return out

    def solve_ik(self, position: np.ndarray, rotation: np.ndarray, starts: list[np.ndarray]) -> np.ndarray | None:
        """First collision-free joint solution for the camera frame, trying each start."""
        margin = self.config.planning.joint_margin
        lo, hi = self.lo + margin, self.hi - margin
        for start in starts:
            q = np.clip(start, lo, hi)
            for _ in range(self.config.planning.ik_iterations):
                self.data.qpos[self.qadr] = q
                mujoco.mj_kinematics(self.model, self.data)
                mujoco.mj_comPos(self.model, self.data)
                ep = position - self.data.site_xpos[self.site]
                er = _rotation_error(rotation, self.data.site_xmat[self.site].reshape(3, 3))
                if np.linalg.norm(ep) < 1e-3 and np.linalg.norm(er) < 0.01:
                    break
                mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site)
                jac = np.vstack((self._jacp[:, self.dadr], 0.3 * self._jacr[:, self.dadr]))
                dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), np.r_[ep, 0.3 * er])
                q = np.clip(q + np.clip(dq, -0.15, 0.15), lo, hi)
            else:
                continue
            if np.max(np.abs(q - HOME)) <= self.config.planning.max_home_deviation and not self.collisions(q):
                return q
        return None

    # -- visibility ---------------------------------------------------------------------
    def visible_markers(self, position: np.ndarray, rotation: np.ndarray) -> dict[int, tuple[float, float, float]]:
        """Markers a detector can read from this camera pose (kinematics must be current)."""
        cam = self.config.camera
        rel = self.centers - position
        dist = np.linalg.norm(rel, axis=1)
        cos_incidence = -np.einsum("ij,ij->i", self.normals, rel) / dist
        depth = (rel @ rotation)[:, 2]
        keep = (depth > cam.min_range) & (depth < cam.max_range) & (cos_incidence > math.cos(math.radians(cam.max_incidence_deg)))
        found: dict[int, tuple[float, float, float]] = {}
        focal, cx, cy = cam.focal, cam.width / 2, cam.height / 2
        for i in np.flatnonzero(keep):
            corner = (self.corners[i] - position) @ rotation
            if np.any(corner[:, 2] < 0.02):
                continue
            uv = np.column_stack((focal * corner[:, 0] / corner[:, 2] + cx, focal * corner[:, 1] / corner[:, 2] + cy))
            if (uv[:, 0].min() < cam.border_px or uv[:, 0].max() > cam.width - cam.border_px
                    or uv[:, 1].min() < cam.border_px or uv[:, 1].max() > cam.height - cam.border_px):
                continue
            side = float(np.min(np.linalg.norm(uv - np.roll(uv, 1, axis=0), axis=1)))
            if side < cam.min_marker_px or not self._unoccluded(position, i):
                continue
            found[self.ids[i]] = (float(dist[i]), math.degrees(math.acos(min(1.0, cos_incidence[i]))), side)
        return found

    def _unoccluded(self, position: np.ndarray, index: int) -> bool:
        for point in self.ray_points[index]:
            vec = point - position
            length = float(np.linalg.norm(vec))
            hit = mujoco.mj_ray(self.model, self.data, position, vec / length, self.group_mask, 1, -1, self._geomid)
            if 0 <= hit < length - 2e-3:
                return False
        return True

    # -- candidate generation -----------------------------------------------------------
    def candidates(self) -> list[tuple[int, np.ndarray, np.ndarray]]:
        """Aimed camera poses ``(marker index, position, rotation)`` around every marker."""
        plan, up = self.config.planning, np.array([0.0, 0.0, 1.0])
        poses = []
        for index, marker in enumerate(self.markers):
            for distance in plan.distances:
                for azimuth in plan.azimuths_deg:
                    for elevation in plan.elevations_deg:
                        away = _rot_z(math.radians(azimuth)) @ marker.normal
                        el = math.radians(elevation)
                        direction = math.cos(el) * away + math.sin(el) * up  # from marker to camera
                        forward = -direction
                        right = np.cross(forward, up)
                        right /= np.linalg.norm(right)
                        down = np.cross(forward, right)
                        poses.append((index, marker.center + distance * direction, np.column_stack((right, down, forward))))
        return poses

    def evaluate(self, candidate: int, pose: tuple[int, np.ndarray, np.ndarray]) -> Viewpoint | None:
        """Solve IK for one aimed pose, trying camera rolls and joint seeds; None if unreachable."""
        index, position, rotation = pose
        plan = self.config.planning
        rng = np.random.default_rng(plan.seed * 1_000_003 + candidate)
        span = self.hi - self.lo
        starts = [*IK_STARTS, *(self.lo + 0.15 * span + rng.random(7) * 0.7 * span for _ in range(plan.ik_random_starts))]
        for roll in plan.rolls_deg:
            q = self.solve_ik(position, rotation @ _rot_z(math.radians(roll)), starts)
            if q is not None:
                actual_position, actual_rotation = self.camera_pose(q)
                return Viewpoint(q, actual_position, actual_rotation,
                                 self.visible_markers(actual_position, actual_rotation), source=self.markers[index].id)
        return None

    # -- inter-viewpoint motion ---------------------------------------------------------
    def segment_free(self, start: np.ndarray, end: np.ndarray, step: float = 0.02) -> bool:
        """Straight joint-space interpolation tested every ``step`` rad of the largest joint."""
        count = max(2, int(math.ceil(np.max(np.abs(end - start)) / step)) + 1)
        return all(not self.collisions(start + (end - start) * s) for s in np.linspace(0.0, 1.0, count))


_WORLD: SurveyWorld | None = None
_POSES: list = []


def _evaluate_index(i: int) -> Viewpoint | None:
    assert _WORLD is not None
    return _WORLD.evaluate(i, _POSES[i])


def evaluate_candidates(world: SurveyWorld, poses: list, workers: int = 0) -> list[Viewpoint | None]:
    """Evaluate all aimed poses, in parallel forked workers that inherit the compiled model."""
    global _WORLD, _POSES
    _WORLD, _POSES = world, poses
    workers = workers or os.cpu_count() or 1
    try:
        if workers == 1:
            return [_evaluate_index(i) for i in range(len(poses))]
        with multiprocessing.get_context("fork").Pool(min(workers, len(poses))) as pool:
            return pool.map(_evaluate_index, range(len(poses)), chunksize=max(1, len(poses) // (workers * 8)))
    finally:
        _WORLD, _POSES = None, []


def select_viewpoints(world: SurveyWorld, views: list[Viewpoint]) -> list[int]:
    """Greedy cover: pick viewpoints until every marker is seen ``views_per_marker`` times."""
    plan = world.config.planning
    ids = world.ids
    seen = np.zeros((len(views), len(ids)))
    for row, view in enumerate(views):
        for column, marker_id in enumerate(ids):
            if marker_id in view.visible:
                distance, incidence, side = view.visible[marker_id]
                seen[row, column] = 0.5 + 0.5 * min(1.0, side / 60.0) * math.cos(math.radians(incidence))
    need = np.full(len(ids), plan.views_per_marker, dtype=float)
    chosen: list[int] = []
    while len(chosen) < plan.max_viewpoints:
        gain = ((seen > 0) * (need > 0)) @ np.ones(len(ids)) + 0.01 * (seen * (need > 0)).sum(axis=1)
        gain[chosen] = -1
        best = int(np.argmax(gain))
        if gain[best] < 0.5:
            break
        chosen.append(best)
        need -= seen[best] > 0
    return chosen


def plan_path(world: SurveyWorld, start: np.ndarray, goal: np.ndarray, *, iterations: int = 4000,
              step: float = 0.2, seed: int = 0) -> list[np.ndarray] | None:
    """RRT-connect between two collision-free configurations; returns waypoints incl. both ends."""
    rng = np.random.default_rng(seed)
    margin = world.config.planning.joint_margin
    lo, hi = world.lo + margin, world.hi - margin
    trees = [[start], [goal]]
    parents = [[-1], [-1]]

    def extend(t: int, target: np.ndarray) -> int | None:
        near = min(range(len(trees[t])), key=lambda i: float(np.linalg.norm(trees[t][i] - target)))
        delta = target - trees[t][near]
        new = trees[t][near] + delta * min(1.0, step / max(float(np.linalg.norm(delta)), 1e-9))
        if not world.segment_free(trees[t][near], new, step=0.05):
            return None
        trees[t].append(new)
        parents[t].append(near)
        return len(trees[t]) - 1

    for i in range(iterations):
        a, b = i % 2, 1 - i % 2
        node = extend(a, rng.uniform(lo, hi))
        if node is None:
            continue
        while True:  # greedily connect the other tree toward the new node
            other = extend(b, trees[a][node])
            if other is None:
                break
            if float(np.linalg.norm(trees[b][other] - trees[a][node])) < 1e-9:
                chain = []
                for tree, parent, index in ((a, parents[a], node), (b, parents[b], other)):
                    branch = []
                    while index != -1:
                        branch.append(trees[tree][index])
                        index = parent[index]
                    chain.append(branch)
                forward, backward = (chain[0], chain[1]) if a == 0 else (chain[1], chain[0])
                return _shortcut(world, forward[::-1] + backward, rng)
    return None


def _shortcut(world: SurveyWorld, path: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    """Randomly replace sub-paths by straight, checked segments (fine 0.02 rad resolution)."""
    for _ in range(60):
        if len(path) < 3:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j - i > 1 and world.segment_free(path[i], path[j]):
            path = path[:i + 1] + path[j:]
    return path


def order_tour(world: SurveyWorld, views: list[Viewpoint], chosen: list[int], start: np.ndarray | None = None,
               planner=None) -> tuple[list[int], list[dict[str, Any]]]:
    """Nearest-neighbour tour from the HOME posture; each leg is collision-checked in joint space.

    A leg is ``direct`` when straight joint interpolation is free, otherwise ``planned`` with
    intermediate joint waypoints from RRT-connect, or ``blocked`` if none was found.
    """
    planner = plan_path if planner is None else planner
    first = HOME.copy() if start is None else np.asarray(start, float)
    remaining = list(chosen)
    order, here = [], first.copy()
    while remaining:
        nearest = min(remaining, key=lambda i: float(np.max(np.abs(views[i].q - here))))
        remaining.remove(nearest)
        order.append(nearest)
        here = views[nearest].q
    legs, here = [], first.copy()
    for i in order:
        target = views[i].q
        waypoints: list[np.ndarray] = []
        route = "direct"
        if not world.segment_free(here, target):
            path = planner(world, here, target, seed=world.config.planning.seed + i)
            route, waypoints = ("planned", path[1:-1]) if path else ("blocked", [])
        legs.append(dict(to=i, max_joint_delta_rad=float(np.max(np.abs(target - here))), route=route,
                         waypoints=[w.tolist() for w in waypoints]))
        here = target
    return order, legs


def summarize(world: SurveyWorld, views: list[Viewpoint], chosen: list[int]) -> dict[str, Any]:
    """Coverage numbers for all candidate viewpoints (reachable) and for the chosen ones."""
    ids = world.ids
    reachable = {m for view in views for m in view.visible}
    counts = {m: sum(m in views[i].visible for i in chosen) for m in ids}
    by_block: dict[str, list[int]] = {}
    for marker in world.markers:
        by_block.setdefault(marker.block, []).append(marker.id)
    k = world.config.planning.views_per_marker
    return dict(
        markers=len(ids), blocks=len(by_block),
        markers_readable_from_some_reachable_pose=len(reachable),
        blocks_with_a_readable_marker=sum(any(m in reachable for m in members) for members in by_block.values()),
        selected_viewpoints=len(chosen),
        markers_seen_by_selection=sum(c > 0 for c in counts.values()),
        markers_seen_at_least_k_times=sum(c >= k for c in counts.values()), k=k,
        blocks_seen_by_selection=sum(any(counts[m] > 0 for m in members) for members in by_block.values()),
        unreachable_markers=sorted(set(ids) - reachable),
        per_face={face: dict(total=sum(m.face == face for m in world.markers),
                             readable=sum(m.face == face and m.id in reachable for m in world.markers),
                             selected=sum(m.face == face and counts[m.id] > 0 for m in world.markers))
                  for face in ("-x", "+x", "-y", "+y")})


def rotation_to_quaternion_xyzw(matrix: np.ndarray) -> list[float]:
    w, x, y, z = _quat(matrix)
    return [float(x), float(y), float(z), float(w)]


def transform(rotation: np.ndarray, position: np.ndarray) -> list[list[float]]:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rotation, position
    return out.tolist()


def sweep_placements(config: SurveyConfig, distances: list[float], yaws_deg: list[float],
                     lateral: list[float], texture_dir: Path, progress=print) -> list[dict[str, Any]]:
    """Coverage of the same tower at several positions/rotations relative to the fixed robot base.

    ``distance`` is how far the tower centre is in front of the robot base (base frame +x),
    ``lateral`` its offset to the base's left (+y); ``yaw`` rotates the tower about its axis.
    """
    base = np.asarray(config.scene.robot_base_position)
    rows = []
    for distance in distances:
        for offset in lateral:
            for yaw in yaws_deg:
                scene = replace(config.scene, tower_xy=(0.0, 0.0), tower_yaw=math.radians(yaw),
                                robot_base_position=(-distance, -offset, float(base[2])))
                world = SurveyWorld(replace(config, scene=scene), texture_dir)
                found = [v for v in evaluate_candidates(world, world.candidates(), config.planning.workers) if v]
                chosen = select_viewpoints(world, found)
                row = dict(distance=distance, lateral=offset, yaw_deg=yaw, reachable_poses=len(found),
                           **{k: v for k, v in summarize(world, found, chosen).items() if k != "unreachable_markers"})
                rows.append(row)
                progress(f"d={distance:.2f} y={offset:+.2f} yaw={yaw:5.1f}: readable {row['markers_readable_from_some_reachable_pose']:3d}/108, "
                         f"selected {row['selected_viewpoints']:2d} views, seen>=k {row['markers_seen_at_least_k_times']:3d}")
    return rows
