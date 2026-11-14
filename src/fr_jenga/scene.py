"""Procedural independent-body Jenga scenes and a physical axial pusher."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
import math
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .config import ActionConfig, SceneConfig


@dataclass
class Scene:
    model: mujoco.MjModel
    xml: str
    block_names: tuple[str, ...]
    target_name: str
    direction: np.ndarray
    pusher_start: np.ndarray
    metadata: dict[str, Any]


def _fmt(values: Any) -> str:
    return " ".join(f"{float(value):.12g}" for value in values)


def _yaw_rotation(yaw: float) -> np.ndarray:
    return np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])


def projected_half_size(block: dict[str, Any], direction: np.ndarray) -> float:
    """Support radius of an oriented block along a world-space direction."""
    return float(np.abs(_yaw_rotation(block["yaw"]).T @ direction) @ np.asarray(block["half_size"]))


def _add_pair(contact: ET.Element, geom1: str, geom2: str, friction: tuple[float, float, float], config: SceneConfig) -> None:
    sliding, torsional, rolling = friction
    ET.SubElement(
        contact, "pair", name=f"{geom1}__{geom2}", geom1=geom1, geom2=geom2,
        friction=_fmt([sliding, sliding, torsional, rolling, rolling]),
        condim=str(config.contact_dimension), solref=_fmt(config.contact_solref),
        solimp=_fmt(config.contact_solimp), margin="0", gap="0",
    )


def add_block_tool_pairs(root: ET.Element, block_names: tuple[str, ...] | list[str], config: SceneConfig, tool_geom: str = "pusher_geom") -> None:
    """Give every block/tool contact the explicit calibrated pair parameters."""
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    for name in block_names:
        _add_pair(contact, f"{name}_geom", tool_geom, config.effective_friction["block_tool"], config)


def _blocks(config: SceneConfig) -> list[dict[str, Any]]:
    """Sample properties once, then assemble layers without thickness overlaps."""
    rng = np.random.default_rng(config.seed)
    blocks: list[dict[str, Any]] = []
    bottom = config.table_top + config.tower_base
    for layer in range(config.num_layers):
        slots = [1] if config.scene == "single" else [0, 1, 2]
        layer_blocks: list[dict[str, Any]] = []
        present: list[dict[str, Any]] = []
        for slot in slots:
            name = f"block_{layer:02d}_{slot}"
            measured = config.measured_blocks.get(name, {})
            dimensions = np.asarray(measured.get("dimensions", np.asarray(config.block_dimensions) + rng.normal(size=3) * config.dimension_std), dtype=float)
            mass = float(measured.get("mass", config.block_mass + rng.normal() * config.mass_std))
            offset = np.asarray(measured.get("position_offset", rng.normal(size=3) * config.position_std), dtype=float)
            yaw_offset = float(measured.get("yaw_offset", rng.normal() * config.yaw_std))
            if np.any(dimensions <= 0) or mass <= 0:
                raise ValueError(f"variation produced nonpositive dimensions or mass for {name}; reduce standard deviations")
            yaw = config.tower_yaw + (layer % 2) * math.pi / 2 + yaw_offset
            layer_blocks.append(dict(name=name, layer=layer, slot=slot, dimensions=dimensions.tolist(), mass=mass, position_offset=offset.tolist(), yaw=yaw))
        gaps = config.spacing + rng.normal(size=max(0, len(slots) - 1)) * config.spacing_std
        if np.any(gaps < 0):
            raise ValueError("spacing variation produced a negative gap; reduce spacing_std")
        widths = [block["dimensions"][1] for block in layer_blocks]
        cursor = -(sum(widths) + sum(gaps)) / 2
        for index, block in enumerate(layer_blocks):
            transverse = cursor + widths[index] / 2
            cursor += widths[index] + (gaps[index] if index < len(gaps) else 0)
            local_offset = np.asarray(block["position_offset"], dtype=float).copy()
            local_offset[1 if layer % 2 == 0 else 0] += transverse
            nominal = np.array([*config.tower_xy, bottom + block["dimensions"][2] / 2])
            position = nominal + _yaw_rotation(config.tower_yaw) @ local_offset
            yaw = block["yaw"]
            half_size = np.asarray(block["dimensions"]) / 2
            rotation_abs = np.array([[abs(math.cos(yaw)), abs(math.sin(yaw)), 0], [abs(math.sin(yaw)), abs(math.cos(yaw)), 0], [0, 0, 1]])
            block.update(position=position.tolist(), half_size=half_size.tolist(), world_half_size=(rotation_abs @ half_size).tolist(), quaternion=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
            if block["name"] not in config.absent_blocks:  # the nominal slot layout was used above, so an empty slot leaves its gap
                blocks.append(block)
                present.append(block)
        bottom += max((block["dimensions"][2] for block in present), default=config.block_dimensions[2]) + config.layer_gap
    unknown = set(config.measured_blocks) - {block["name"] for block in blocks} - set(config.absent_blocks)
    if unknown:
        raise ValueError(f"measured_blocks contains names absent from this scene: {sorted(unknown)}")
    return blocks


def build_scene(config: SceneConfig, action: ActionConfig) -> Scene:
    """Build a fresh deterministic model; no block is welded or scripted.

    ``side`` is the approached face in the fixed tower frame: ``-x`` means
    motion along tower +x, rotated into world coordinates by ``tower_yaw``.
    The pusher body origin and ``pusher_tip`` site are its leading surface.
    Its capsule and finite-mass slide are driven by a bounded force motor;
    the controller supplies compliance, rather than moving a mocap geom.
    """
    config.validate()
    action.validate()
    blocks = _blocks(config)
    by_name = {block["name"]: block for block in blocks}
    if action.target not in by_name:
        raise ValueError(f"target {action.target!r} does not exist in {config.scene} scene")
    target = by_name[action.target]
    long_axis = "x" if target["layer"] % 2 == 0 else "y"
    if action.side[-1] != long_axis:
        raise ValueError(f"{action.target} runs along {long_axis}; approach side must be -{long_axis} or +{long_axis}")
    axis = 0 if long_axis == "x" else 1
    direction = np.zeros(3)
    direction[axis] = 1 if action.side[0] == "-" else -1
    direction = _yaw_rotation(config.tower_yaw) @ direction
    target_center = np.asarray(target["position"])
    target_extent = projected_half_size(target, direction)
    pusher_start = target_center - direction * (target_extent + action.approach_gap)
    if min(target["dimensions"][1:]) <= 2 * config.pusher_radius:
        raise ValueError("pusher diameter does not fit the measured target end face")

    root = ET.Element("mujoco", model="fr_jenga_contact_experiment")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", timestep=str(config.timestep), gravity="0 0 -9.81", integrator="implicitfast", cone="elliptic", impratio=_fmt([config.contact_impratio]), solver="Newton", iterations=str(config.solver_iterations), tolerance=str(config.solver_tolerance))
    ET.SubElement(root, "size", memory="64M")
    ET.SubElement(root, "statistic", center=_fmt([*config.tower_xy, config.table_top + 0.09]), extent="0.55")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="960")
    ET.SubElement(visual, "headlight", diffuse="0.7 0.7 0.7", ambient="0.3 0.3 0.3")
    defaults = ET.SubElement(root, "default")
    ET.SubElement(defaults, "geom", condim=str(config.contact_dimension), solref=_fmt(config.contact_solref), solimp=_fmt(config.contact_solimp), margin="0", gap="0")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 -0.4 1.4", dir="0 0.3 -1", directional="true")
    friction = config.effective_friction
    ET.SubElement(world, "geom", name="floor", type="plane", size="2 2 0.1", rgba="0.17 0.19 0.22 1", friction=_fmt(friction["block_table"]))
    ET.SubElement(world, "geom", name="table", type="box", pos=_fmt([*config.tower_xy, config.table_top - config.table_half_size[2]]), size=_fmt(config.table_half_size), rgba="0.34 0.39 0.42 1", friction=_fmt(friction["block_table"]))
    if config.tower_base > 0:  # the plate the tower stands on
        half = config.block_dimensions[0] / 2 + 0.01
        ET.SubElement(world, "geom", name="plate", type="box", pos=_fmt([*config.tower_xy, config.table_top + config.tower_base / 2]),
                      size=_fmt([half, half, config.tower_base / 2]), quat=_fmt([math.cos(config.tower_yaw / 2), 0.0, 0.0, math.sin(config.tower_yaw / 2)]),
                      rgba="0.5 0.45 0.4 1", friction=_fmt(friction["block_table"]))
    for block in blocks:
        body = ET.SubElement(world, "body", name=block["name"], pos=_fmt(block["position"]), quat=_fmt(block["quaternion"]))
        ET.SubElement(body, "freejoint", name=f"{block['name']}_joint")
        shade = (block["layer"] % 3) * 0.035
        rgba = [0.74 + shade, 0.55 + shade, 0.32 + shade, 1]
        if block["name"] == action.target:
            rgba = [0.9, 0.46, 0.15, 1]
        ET.SubElement(body, "geom", name=f"{block['name']}_geom", type="box", size=_fmt(block["half_size"]), mass=str(block["mass"]), friction=_fmt(friction["block_block"]), rgba=_fmt(rgba))

    pusher = ET.SubElement(world, "body", name="pusher", pos=_fmt(pusher_start), gravcomp="1")
    ET.SubElement(pusher, "joint", name="pusher_slide", type="slide", axis=_fmt(direction), limited="true", range=_fmt([-action.approach_gap - 0.025, action.approach_gap + action.max_travel + 0.025]), damping=str(config.pusher_damping))
    capsule_back = -direction * (config.pusher_shaft_length + config.pusher_radius)
    capsule_front = -direction * config.pusher_radius
    ET.SubElement(pusher, "geom", name="pusher_geom", type="capsule", fromto=_fmt([*capsule_back, *capsule_front]), size=str(config.pusher_radius), mass=str(config.pusher_mass), friction=_fmt(friction["block_tool"]), rgba="0.16 0.55 0.8 1")
    ET.SubElement(pusher, "site", name="pusher_tip", pos="0 0 0", size="0.0008", rgba="1 0.2 0.1 1")
    contact = ET.SubElement(root, "contact")
    for first, second in combinations(by_name, 2):
        _add_pair(contact, f"{first}_geom", f"{second}_geom", friction["block_block"], config)
    for name in by_name:
        for surface in ("table", "floor", *(("plate",) if config.tower_base > 0 else ())):
            _add_pair(contact, f"{name}_geom", surface, friction["block_table"], config)
    add_block_tool_pairs(root, tuple(by_name), config)
    actuators = ET.SubElement(root, "actuator")
    ET.SubElement(actuators, "motor", name="pusher_motor", joint="pusher_slide", gear="1", ctrllimited="true", ctrlrange=_fmt([-action.force_limit, action.force_limit]), forcelimited="true", forcerange=_fmt([-action.force_limit, action.force_limit]))
    sensors = ET.SubElement(root, "sensor")
    ET.SubElement(sensors, "jointpos", name="pusher_position", joint="pusher_slide")
    ET.SubElement(sensors, "jointvel", name="pusher_velocity", joint="pusher_slide")
    ET.SubElement(sensors, "actuatorfrc", name="pusher_actuator_force", actuator="pusher_motor")
    xml = ET.tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml)
    bounds_min = np.min([np.asarray(block["position"]) - block["world_half_size"] for block in blocks], axis=0)
    bounds_max = np.max([np.asarray(block["position"]) + block["world_half_size"] for block in blocks], axis=0)
    exit_edge = max(float(np.asarray(block["position"]) @ direction) + projected_half_size(block, direction) for block in blocks)
    removal_distance = exit_edge - float(target_center @ direction) + target_extent
    metadata = dict(units={"length": "m", "mass": "kg", "time": "s", "force": "N", "angle": "rad"}, scene=config.scene, layers=config.num_layers, table_top=config.table_top, blocks=by_name, target=target, target_initial_position=target["position"], target_dimensions=target["dimensions"], target_world_half_size=target["world_half_size"], tower_bounds_min=bounds_min.tolist(), tower_bounds_max=bounds_max.tolist(), removal_distance=removal_distance, direction=direction.tolist(), pusher_start=pusher_start.tolist(), seed=config.seed, calibrated=False)
    metadata.update(scene_config=asdict(config), tower_pose={"position": [*config.tower_xy, config.table_top], "quaternion": [math.cos(config.tower_yaw / 2), 0.0, 0.0, math.sin(config.tower_yaw / 2)]}, contact_parameters={"mode": "explicit_pairs", "friction": {name: list(values) for name, values in friction.items()}, "coefficient_order": ["sliding", "torsional", "rolling"], "active_friction_components": {1: [], 3: ["sliding"], 4: ["sliding", "torsional"], 6: ["sliding", "torsional", "rolling"]}[config.contact_dimension], "condim": config.contact_dimension, "solref": list(config.contact_solref), "solimp": list(config.contact_solimp), "floor_uses": "block_table"})
    return Scene(model=model, xml=xml, block_names=tuple(by_name), target_name=action.target, direction=direction, pusher_start=pusher_start, metadata=metadata)
