"""ArUco stickers on the end faces of the Jenga blocks.

Every block carries two markers, one on each 50 x 30 mm end face, numbered like
``Markers/make_aruco_sheet.py``: block ``n`` (1-based, bottom layer first, slots in
the tower's transverse order) owns IDs ``2(n-1)`` ("A", the block's local -x end) and
``2(n-1)+1`` ("B", the local +x end).  Block-local x is the long axis; layers alternate
by 90 degrees.  The sticker is the white face-sized cell with the black marker centred.

Marker frame (matches ``Markers/Marker-check.py``): origin at the marker centre, x to
the viewer's right, y up (world +z), z out of the face.  Corners are listed
top-left, top-right, bottom-right, bottom-left, as ArUco detectors return them.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from .config import _positive

PIXELS_PER_MM = 10  # sticker texture resolution
STICKER_THICKNESS = 1e-4  # m


@dataclass(frozen=True)
class MarkerConfig:
    size: float = 0.020  # m, outer side of the black square
    dictionary: str = "DICT_5X5_250"
    first_id: int = 0

    def validate(self) -> None:
        _positive("marker size", self.size)
        if not hasattr(cv2.aruco, self.dictionary):
            raise ValueError(f"unknown ArUco dictionary {self.dictionary!r}")
        if isinstance(self.first_id, bool) or not isinstance(self.first_id, int) or self.first_id < 0:
            raise ValueError("first_id must be a nonnegative integer")

    def aruco_dictionary(self):
        return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))


@dataclass
class Marker:
    id: int
    block: str
    end: str  # "A" (local -x end) or "B" (local +x end)
    layer: int
    face: str  # nominal tower-local face it looks out of: -x, +x, -y or +y
    center: np.ndarray
    normal: np.ndarray  # outward face normal = marker z
    right: np.ndarray  # marker x
    up: np.ndarray  # marker y
    half: float

    @property
    def corners(self) -> np.ndarray:
        """(4, 3) world corners: top-left, top-right, bottom-right, bottom-left."""
        r, u = self.right * self.half, self.up * self.half
        return np.array([self.center - r + u, self.center + r + u, self.center + r - u, self.center - r - u])

    @property
    def rotation(self) -> np.ndarray:
        """World rotation of the marker frame (columns x, y, z)."""
        return np.column_stack((self.right, self.up, self.normal))


def block_number(layer: int, slot: int) -> int:
    """1-based physical block number: bottom layer first, slots in layer order."""
    return layer * 3 + slot + 1


def _face_name(local_normal: np.ndarray) -> str:
    axis = int(np.argmax(np.abs(local_normal[:2])))
    return ("-" if local_normal[axis] < 0 else "+") + "xy"[axis]


def markers_for_blocks(blocks: dict[str, dict[str, Any]], config: MarkerConfig,
                       tower_yaw: float = 0.0) -> list[Marker]:
    """Two markers per block, in ID order, from the scene's block poses."""
    config.validate()
    up = np.array([0.0, 0.0, 1.0])
    markers = []
    for name, block in blocks.items():
        yaw = block["yaw"]
        rotation = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        length = block["dimensions"][0]
        base = config.first_id + 2 * (block_number(block["layer"], block["slot"]) - 1)
        for index, (end, sign) in enumerate((("A", -1.0), ("B", 1.0))):
            normal = rotation @ np.array([sign, 0.0, 0.0])
            local = np.array([[math.cos(tower_yaw), math.sin(tower_yaw), 0],
                              [-math.sin(tower_yaw), math.cos(tower_yaw), 0], [0, 0, 1]]) @ normal
            markers.append(Marker(
                id=base + index, block=name, end=end, layer=block["layer"], face=_face_name(local),
                center=np.asarray(block["position"]) + normal * length / 2,
                normal=normal, right=np.cross(up, normal), up=up, half=config.size / 2))
    return sorted(markers, key=lambda marker: marker.id)


def sticker_image(config: MarkerConfig, marker_id: int, face_w: float, face_h: float) -> np.ndarray:
    """White face-sized sticker (BGR, upright) with the black marker centred."""
    width, height = round(face_w * 1000 * PIXELS_PER_MM), round(face_h * 1000 * PIXELS_PER_MM)
    side = round(config.size * 1000 * PIXELS_PER_MM)
    # borderBits=1 makes the outer black cell part of the requested side, like the PDF.
    code = cv2.aruco.generateImageMarker(config.aruco_dictionary(), marker_id, side, borderBits=1)
    image = np.full((height, width), 255, np.uint8)
    top, left = (height - side) // 2, (width - side) // 2
    image[top:top + side, left:left + side] = code
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def add_stickers(world: ET.Element, markers: list[Marker], blocks: dict[str, dict[str, Any]],
                 config: MarkerConfig, texture_dir: Path) -> None:
    """Add one textured, non-colliding sticker slab per marker to its block body."""
    texture_dir.mkdir(parents=True, exist_ok=True)
    asset = world.find("asset")
    if asset is None:
        asset = ET.SubElement(world, "asset")
    worldbody = world.find("worldbody")
    assert worldbody is not None
    for marker in markers:
        length, face_w, face_h = blocks[marker.block]["dimensions"]
        path = texture_dir / f"marker_{marker.id:03d}.png"
        image = sticker_image(config, marker.id, face_w, face_h)
        if marker.end == "A":  # a box maps its -x face mirrored relative to +x
            image = image[:, ::-1]
        cv2.imwrite(str(path), image)
        ET.SubElement(asset, "texture", name=f"tex_marker_{marker.id}", type="2d", file=str(path.resolve()))
        ET.SubElement(asset, "material", name=f"mat_marker_{marker.id}", texture=f"tex_marker_{marker.id}",
                      texuniform="false", specular="0", shininess="0", reflectance="0")
        body = worldbody.find(f"body[@name='{marker.block}']")
        assert body is not None
        sign = -1.0 if marker.end == "A" else 1.0
        # A 0.1 mm slab (MuJoCo planes must be static); its outward face carries the sticker.
        ET.SubElement(body, "geom", name=f"marker_{marker.id}", type="box", contype="0", conaffinity="0", group="1",
                      size=f"{STICKER_THICKNESS / 2:.6g} {face_w / 2:.6g} {face_h / 2:.6g}",
                      material=f"mat_marker_{marker.id}", pos=f"{sign * (length / 2 + STICKER_THICKNESS / 2):.9g} 0 0")
