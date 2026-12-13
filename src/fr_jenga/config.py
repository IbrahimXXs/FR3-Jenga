"""Experiment settings. Lengths, masses, time and force use SI units.

The defaults are a reproducible *nominal* model, not a calibration of wood.
Nonzero standard deviations explicitly opt in to seeded geometry variation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any


def _positive(name: str, value: float, *, allow_zero: bool = False) -> None:
    if not math.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}")


def _vector(name: str, values: tuple[float, ...], size: int, *, positive: bool = False) -> None:
    if len(values) != size:
        raise ValueError(f"{name} must contain {size} values")
    for value in values:
        _positive(name, value, allow_zero=not positive)


@dataclass(frozen=True)
class SceneConfig:
    scene: str = "single"
    layers: int = 3
    timestep: float = 0.001
    seed: int = 0
    block_dimensions: tuple[float, float, float] = (0.075, 0.025, 0.015)
    block_mass: float = 0.015
    spacing: float = 0.0002
    layer_gap: float = 0.0
    table_top: float = 0.4
    table_half_size: tuple[float, float, float] = (0.45, 0.45, 0.025)
    tower_xy: tuple[float, float] = (0.0, 0.0)
    tower_yaw: float = 0.0
    robot_base_position: tuple[float, float, float] = (-0.7605, 0.0, 0.4)
    robot_base_quaternion: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    # Effective pair coefficients: sliding, torsional, rolling. Explicit MJCF
    # contact pairs prevent geom-wise max mixing from masking a parameter.
    block_block_friction: tuple[float, float, float] = (0.4, 0.005, 0.0001)
    block_table_friction: tuple[float, float, float] = (0.4, 0.005, 0.0001)
    block_tool_friction: tuple[float, float, float] = (0.3, 0.001, 0.0001)
    # Compatibility aliases for existing JSON/configs, with pair semantics.
    # Prefer the explicit names above; contradictory values are rejected.
    block_friction: tuple[float, float, float] | None = None
    table_friction: tuple[float, float, float] | None = None
    pusher_friction: tuple[float, float, float] | None = None
    contact_solref: tuple[float, float] = (0.005, 1.0)
    contact_solimp: tuple[float, float, float] = (0.95, 0.99, 0.001)
    contact_dimension: int = 4
    arm_axial_stiffness: float = 450.0  # N/m, FR3 Cartesian impedance along the push
    arm_transverse_stiffness: float = 1100.0  # N/m
    arm_translation_damping: float = 55.0  # N s/m
    contact_impratio: float = 1.0  # MuJoCo impratio: larger = stiffer friction (less elastic shear/creep)
    solver_iterations: int = 100
    solver_tolerance: float = 1e-10
    pusher_radius: float = 0.0025
    pusher_shaft_length: float = 0.12
    pusher_mass: float = 0.05
    pusher_damping: float = 0.05
    rail_stiffness: float = 400.0  # N/m, controller spring
    rail_damping: float = 8.0  # N s/m, controller damper
    initial_settle_min_time: float = 0.2
    initial_settle_max_time: float = 5.0
    initial_settle_window: float = 0.25
    initial_linear_speed: float = 0.001
    initial_angular_speed: float = 0.01
    initial_position_tolerance: float = 0.00005
    initial_rotation_tolerance: float = 0.001
    # Absolute standard deviations: meters, kg, meters, meters, radians.
    dimension_std: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mass_std: float = 0.0
    spacing_std: float = 0.0
    position_std: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_std: float = 0.0
    # Per-block measurements override sampled properties. Supported keys:
    # dimensions [L,W,H], mass, position_offset [x,y,z], yaw_offset [radians].
    measured_blocks: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Blocks that are no longer in the tower (extracted): their slot stays empty, the other blocks keep their nominal layout positions.
    absent_blocks: tuple[str, ...] = ()
    # layers of a "tower" scene: 18 for a fresh tower, more once extracted blocks are stacked on top
    tower_layers: int = 18
    # a plate under the tower (m thick, the tower's footprint plus 1 cm round it): raises every layer, e.g. so the rod can reach the low ones
    tower_base: float = 0.0

    @property
    def num_layers(self) -> int:
        return self.tower_layers if self.scene == "tower" else (1 if self.scene == "single" else self.layers)

    @property
    def effective_friction(self) -> dict[str, tuple[float, float, float]]:
        """Return pair settings, resolving legacy field names explicitly."""
        return {
            "block_block": tuple(self.block_friction if self.block_friction is not None else self.block_block_friction),
            "block_table": tuple(self.table_friction if self.table_friction is not None else self.block_table_friction),
            "block_tool": tuple(self.pusher_friction if self.pusher_friction is not None else self.block_tool_friction),
        }

    def validate(self) -> None:
        if self.scene not in {"single", "stack", "tower"}:
            raise ValueError("scene must be 'single', 'stack', or 'tower'")
        if isinstance(self.layers, bool) or not isinstance(self.layers, int) or self.layers < 1:
            raise ValueError("layers must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for name in ("timestep", "block_mass", "table_top", "pusher_radius", "pusher_shaft_length", "pusher_mass", "solver_tolerance", "rail_stiffness", "rail_damping"):
            _positive(name, getattr(self, name))
        for name in ("spacing", "layer_gap", "mass_std", "spacing_std", "yaw_std", "pusher_damping"):
            _positive(name, getattr(self, name), allow_zero=True)
        _positive("initial_settle_min_time", self.initial_settle_min_time, allow_zero=True)
        for name in ("initial_settle_max_time", "initial_settle_window", "initial_linear_speed", "initial_angular_speed", "initial_position_tolerance", "initial_rotation_tolerance"):
            _positive(name, getattr(self, name))
        if self.initial_settle_max_time < max(self.initial_settle_min_time, self.initial_settle_window):
            raise ValueError("initial_settle_max_time must cover both the minimum time and stability window")
        for name in ("block_dimensions", "table_half_size"):
            _vector(name, getattr(self, name), 3, positive=True)
        for name in ("dimension_std", "position_std", "block_block_friction", "block_table_friction", "block_tool_friction"):
            _vector(name, getattr(self, name), 3)
        for alias, canonical, default in (
            ("block_friction", "block_block_friction", (0.4, 0.005, 0.0001)),
            ("table_friction", "block_table_friction", (0.4, 0.005, 0.0001)),
            ("pusher_friction", "block_tool_friction", (0.3, 0.001, 0.0001)),
        ):
            value = getattr(self, alias)
            if value is not None:
                _vector(alias, value, 3)
                explicit = tuple(getattr(self, canonical))
                if explicit != default and explicit != tuple(value):
                    raise ValueError(f"{alias} conflicts with {canonical}; use the explicit pair setting")
        _vector("contact_solref", self.contact_solref, 2, positive=True)
        _vector("contact_solimp", self.contact_solimp, 3, positive=True)
        if not 0 < self.contact_solimp[0] <= self.contact_solimp[1] < 1:
            raise ValueError("contact_solimp must satisfy 0 < dmin <= dmax < 1")
        if self.contact_solref[0] < 2 * self.timestep:
            raise ValueError("contact_solref time constant must be at least twice timestep")
        if len(self.tower_xy) != 2 or not all(math.isfinite(x) for x in self.tower_xy):
            raise ValueError("tower_xy must contain two finite coordinates")
        if not math.isfinite(self.tower_yaw):
            raise ValueError("tower_yaw must be finite")
        if len(self.robot_base_position) != 3 or not all(math.isfinite(x) for x in self.robot_base_position):
            raise ValueError("robot_base_position must contain three finite coordinates")
        if len(self.robot_base_quaternion) != 4 or not all(math.isfinite(x) for x in self.robot_base_quaternion):
            raise ValueError("robot_base_quaternion must contain four finite values")
        if not math.isclose(sum(x * x for x in self.robot_base_quaternion), 1.0, abs_tol=1e-6):
            raise ValueError("robot_base_quaternion must be a unit quaternion in w,x,y,z order")
        for name in ("contact_impratio", "arm_axial_stiffness", "arm_transverse_stiffness", "arm_translation_damping"):
            _positive(name, getattr(self, name))
        if self.contact_dimension not in {1, 3, 4, 6}:
            raise ValueError("contact_dimension must be 1, 3, 4, or 6")
        if not isinstance(self.solver_iterations, int) or self.solver_iterations < 1:
            raise ValueError("solver_iterations must be a positive integer")
        if self.pusher_radius * 2 >= min(self.block_dimensions[1:]):
            raise ValueError("pusher diameter must be smaller than block width and height")
        if self.table_half_size[2] >= self.table_top:
            raise ValueError("table thickness must leave its center above the floor")
        if not isinstance(self.measured_blocks, dict):
            raise ValueError("measured_blocks must map block names to measurements")
        for name, measured in self.measured_blocks.items():
            if not re.fullmatch(r"block_\d{2,}_\d", name) or not isinstance(measured, dict):
                raise ValueError("measured_blocks entries must be block names mapped to dictionaries")
            unknown = set(measured) - {"dimensions", "mass", "position_offset", "yaw_offset"}
            if unknown:
                raise ValueError(f"unknown measurements for {name}: {sorted(unknown)}")
            if "dimensions" in measured:
                _vector(f"{name}.dimensions", measured["dimensions"], 3, positive=True)
            if "mass" in measured:
                _positive(f"{name}.mass", measured["mass"])
            if "position_offset" in measured and (len(measured["position_offset"]) != 3 or not all(math.isfinite(x) for x in measured["position_offset"])):
                raise ValueError(f"{name}.position_offset must contain three finite coordinates")
            if "yaw_offset" in measured and not math.isfinite(measured["yaw_offset"]):
                raise ValueError(f"{name}.yaw_offset must be finite")


@dataclass(frozen=True)
class ActionConfig:
    target: str = "block_00_1"
    side: str = "-x"
    speed: float = 0.01
    max_travel: float = 0.10
    force_limit: float = 2.0
    probe_travel: float = 0.001
    probe_only: bool = False
    timeout: float = 30.0
    settle_time: float = 2.0
    approach_gap: float = 0.003

    def validate(self) -> None:
        if not isinstance(self.target, str) or not re.fullmatch(r"block_\d{2,}_[012]", self.target):
            raise ValueError("target must be a block name such as block_00_1")
        if self.side not in {"-x", "+x", "-y", "+y"}:
            raise ValueError("side must be '-x', '+x', '-y', or '+y'")
        for name in ("speed", "max_travel", "force_limit", "timeout", "approach_gap"):
            _positive(name, getattr(self, name))
        for name in ("probe_travel", "settle_time"):
            _positive(name, getattr(self, name), allow_zero=True)
        if self.probe_travel > self.max_travel:
            raise ValueError("probe_travel must not exceed max_travel")
        if not isinstance(self.probe_only, bool):
            raise ValueError("probe_only must be a boolean")
