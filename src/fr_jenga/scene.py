"""Procedural independent-body Jenga scenes and a physical axial pusher."""

from __future__ import annotations

from dataclasses import dataclass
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


def _blocks(config: SceneConfig) -> list[dict[str, Any]]:
    """Sample properties once, then assemble layers without thickness overlaps."""
    rng = np.random.default_rng(config.seed)
    blocks: list[dict[str, Any]] = []
    bottom = config.table_top
    for layer in range(config.num_layers):
        slots = [1] if config.scene == "single" else [0, 1, 2]
        layer_blocks: list[dict[str, Any]] = []
        for slot in slots:
            name = f"block_{layer:02d}_{slot}"
            measured = config.measured_blocks.get(name, {})
            dimensions = np.asarray(measured.get("dimensions", np.asarray(config.block_dimensions) + rng.normal(size=3) * config.dimension_std), dtype=float)
            mass = float(measured.get("mass", config.block_mass + rng.normal() * config.mass_std))
            offset = np.asarray(measured.get("position_offset", rng.normal(size=3) * config.position_std), dtype=float)
            yaw_offset = float(measured.get("yaw_offset", rng.normal() * config.yaw_std))
            if np.any(dimensions <= 0) or mass <= 0:
                raise ValueError(f"variation produced nonpositive dimensions or mass for {name}; reduce standard deviations")
            yaw = (layer % 2) * math.pi / 2 + yaw_offset
            layer_blocks.append(dict(name=name, layer=layer, slot=slot, dimensions=dimensions.tolist(), mass=mass, position_offset=offset.tolist(), yaw=yaw))
        gaps = config.spacing + rng.normal(size=max(0, len(slots) - 1)) * config.spacing_std
        if np.any(gaps < 0):
            raise ValueError("spacing variation produced a negative gap; reduce spacing_std")
        widths = [block["dimensions"][1] for block in layer_blocks]
        cursor = -(sum(widths) + sum(gaps)) / 2
        for index, block in enumerate(layer_blocks):
            transverse = cursor + widths[index] / 2
            cursor += widths[index] + (gaps[index] if index < len(gaps) else 0)
            nominal = np.array([*config.tower_xy, bottom + block["dimensions"][2] / 2])
            nominal[1 if layer % 2 == 0 else 0] += transverse
            position = nominal + block["position_offset"]
            yaw = block["yaw"]
            half_size = np.asarray(block["dimensions"]) / 2
            rotation_abs = np.array([[abs(math.cos(yaw)), abs(math.sin(yaw)), 0], [abs(math.sin(yaw)), abs(math.cos(yaw)), 0], [0, 0, 1]])
            block.update(position=position.tolist(), half_size=half_size.tolist(), world_half_size=(rotation_abs @ half_size).tolist(), quaternion=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
            blocks.append(block)
        bottom += max(block["dimensions"][2] for block in layer_blocks) + config.layer_gap
    unknown = set(config.measured_blocks) - {block["name"] for block in blocks}
    if unknown:
        raise ValueError(f"measured_blocks contains names absent from this scene: {sorted(unknown)}")
    return blocks


def build_scene(config: SceneConfig, action: ActionConfig) -> Scene:
    """Build a fresh deterministic model; no block is welded or scripted.

    ``side`` is the approached face: ``-x`` means motion along world +x.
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
    target_center = np.asarray(target["position"])
    pusher_start = target_center - direction * (target["world_half_size"][axis] + action.approach_gap)
    if min(target["dimensions"][1:]) <= 2 * config.pusher_radius:
        raise ValueError("pusher diameter does not fit the measured target end face")

    root = ET.Element("mujoco", model="fr_jenga_contact_experiment")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", timestep=str(config.timestep), gravity="0 0 -9.81", integrator="implicitfast", cone="elliptic", solver="Newton", iterations=str(config.solver_iterations), tolerance=str(config.solver_tolerance))
    ET.SubElement(root, "size", memory="64M")
    ET.SubElement(root, "statistic", center=_fmt([*config.tower_xy, config.table_top + 0.09]), extent="0.55")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="960")
    ET.SubElement(visual, "headlight", diffuse="0.7 0.7 0.7", ambient="0.3 0.3 0.3")
    defaults = ET.SubElement(root, "default")
    ET.SubElement(defaults, "geom", condim=str(config.contact_dimension), solref=_fmt(config.contact_solref), solimp=_fmt(config.contact_solimp), margin="0", gap="0")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 -0.4 1.4", dir="0 0.3 -1", directional="true")
    ET.SubElement(world, "geom", name="floor", type="plane", size="2 2 0.1", rgba="0.17 0.19 0.22 1", friction=_fmt(config.table_friction))
    ET.SubElement(world, "geom", name="table", type="box", pos=_fmt([*config.tower_xy, config.table_top - config.table_half_size[2]]), size=_fmt(config.table_half_size), rgba="0.34 0.39 0.42 1", friction=_fmt(config.table_friction))
    for block in blocks:
        body = ET.SubElement(world, "body", name=block["name"], pos=_fmt(block["position"]), quat=_fmt(block["quaternion"]))
        ET.SubElement(body, "freejoint", name=f"{block['name']}_joint")
        shade = (block["layer"] % 3) * 0.035
        rgba = [0.74 + shade, 0.55 + shade, 0.32 + shade, 1]
        if block["name"] == action.target:
            rgba = [0.9, 0.46, 0.15, 1]
        ET.SubElement(body, "geom", name=f"{block['name']}_geom", type="box", size=_fmt(block["half_size"]), mass=str(block["mass"]), friction=_fmt(config.block_friction), rgba=_fmt(rgba))

    pusher = ET.SubElement(world, "body", name="pusher", pos=_fmt(pusher_start), gravcomp="1")
    ET.SubElement(pusher, "joint", name="pusher_slide", type="slide", axis=_fmt(direction), limited="true", range=_fmt([-action.approach_gap - 0.025, action.approach_gap + action.max_travel + 0.025]), damping=str(config.pusher_damping))
    capsule_back = -direction * (config.pusher_shaft_length + config.pusher_radius)
    capsule_front = -direction * config.pusher_radius
    ET.SubElement(pusher, "geom", name="pusher_geom", type="capsule", fromto=_fmt([*capsule_back, *capsule_front]), size=str(config.pusher_radius), mass=str(config.pusher_mass), friction=_fmt(config.pusher_friction), rgba="0.16 0.55 0.8 1")
    ET.SubElement(pusher, "site", name="pusher_tip", pos="0 0 0", size="0.0008", rgba="1 0.2 0.1 1")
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
    exit_edge = bounds_max[axis] if direction[axis] > 0 else -bounds_min[axis]
    removal_distance = exit_edge - float(target_center @ direction) + target["world_half_size"][axis]
    metadata = dict(units={"length": "m", "mass": "kg", "time": "s", "force": "N", "angle": "rad"}, scene=config.scene, layers=config.num_layers, table_top=config.table_top, blocks=by_name, target=target, target_initial_position=target["position"], target_dimensions=target["dimensions"], target_world_half_size=target["world_half_size"], tower_bounds_min=bounds_min.tolist(), tower_bounds_max=bounds_max.tolist(), removal_distance=removal_distance, direction=direction.tolist(), pusher_start=pusher_start.tolist(), seed=config.seed, calibrated=False)
    return Scene(model=model, xml=xml, block_names=tuple(by_name), target_name=action.target, direction=direction, pusher_start=pusher_start, metadata=metadata)
