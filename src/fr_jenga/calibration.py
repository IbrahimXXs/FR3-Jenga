"""Digital-twin calibration: replay a real push in the twin and compare.

The twin is built from a reconstruction (``tower_state.json``: measured block poses) with the measured block masses. A
real push is replayed *kinematically*: the rod tip follows the tip path computed from the logged joint angles, so the
arm's tracking lag and compliance are in the input and cannot be mistaken for contact parameters. What the twin has
to predict is what the rod did not dictate: the contact force along the push and where every block ends up.
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np

from .config import ActionConfig, SceneConfig
from .reconstruct import wrap_pi
from .reconstruct_export import project_to_physical
from .scene import _blocks, _yaw_rotation, build_scene

# Franka FR3/Panda kinematics (Craig modified DH): a, d, alpha per joint, then the flange
_DH = [(0.0, 0.333, 0.0), (0.0, 0.0, -math.pi / 2), (0.0, 0.316, math.pi / 2), (0.0825, 0.0, math.pi / 2),
       (-0.0825, 0.384, -math.pi / 2), (0.0, 0.0, math.pi / 2), (0.088, 0.0, math.pi / 2)]
FLANGE_D = 0.107
ROD_TIP = 0.1034 + 0.020 + 0.200  # flange to the rod tip along the hand's z axis (franka/19_push_tool.py TIP)


def flange_pose(q) -> tuple[np.ndarray, np.ndarray]:
    """Flange position and rotation in the robot base frame."""
    T = np.eye(4)
    for (a, d, alpha), theta in zip(_DH, q):
        ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(theta), math.sin(theta)
        T = T @ np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])
    T = T @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, FLANGE_D], [0, 0, 0, 1]])
    return T[:3, 3], T[:3, :3]


R_FH = np.array([[math.cos(-math.pi / 4), -math.sin(-math.pi / 4), 0.0], [math.sin(-math.pi / 4), math.cos(-math.pi / 4), 0.0], [0.0, 0.0, 1.0]])


def rod_tip(q, length: float = ROD_TIP, tip_in_hand=None) -> np.ndarray:
    """The rod tip in the base frame. ``tip_in_hand``: the tip in the hand frame from the flange (survey world tool_tip_in_hand); None = the
    grasp along the fingers, ``length`` along the hand's z."""
    pos, rot = flange_pose(q)
    if tip_in_hand is None:
        return pos + rot[:, 2] * length  # the hand frame differs from the flange by a rotation about z only
    return pos + rot @ R_FH @ np.asarray(tip_in_hand, float)


def read_push_log(path: str | Path) -> dict[str, np.ndarray]:
    """``franka/19_push_tool.py`` push log: time [s], joints, force/torque estimate (robot on environment, base frame). The rod tip follows the
    grasp the run recorded in its meta.json (``tool_tip_in_hand``, 2026-11-14: the side grasp of the tool); without it, the grasp along the
    fingers."""
    rows = list(csv.DictReader(open(path)))
    t = np.array([float(r["t"]) for r in rows])
    q = np.array([[float(r[f"q{i}"]) for i in range(1, 8)] for r in rows])
    wrench = np.array([[float(r[k]) for k in ("Fx", "Fy", "Fz", "Mx", "My", "Mz")] for r in rows])
    tip_in_hand = None
    meta = Path(path).parent / "meta.json"
    if meta.exists():
        try:
            tip_in_hand = json.loads(meta.read_text()).get("tool_tip_in_hand")
        except ValueError:
            tip_in_hand = None
    return dict(t=t - t[0], q=q, wrench=wrench, tip=np.array([rod_tip(qi, tip_in_hand=tip_in_hand) for qi in q]))


def load_masses(path: str | Path) -> dict[int, float]:
    """CSV with a header, columns ``block`` (0-53, the sticker pair number: stickers 2n and 2n+1) and ``mass_g``."""
    out = {}
    for row in csv.DictReader(open(path)):
        out[int(row["block"])] = float(row["mass_g"]) / 1000.0
    return out


def scene_from_state(state: dict, base: SceneConfig, masses: dict[int, float] | None = None, default_mass: float | None = None,
                     skip: tuple[int, ...] = (), thickness: dict[int, float] | None = None) -> tuple[SceneConfig, dict[int, str], dict]:
    """Tower of the reconstruction as a ``SceneConfig`` (tower-centred world; add ``-centre`` to base-frame x, y).

    Returns the config, ``{block number: scene block name}`` and a report of how far the physical projection (no overlaps,
    layers on the lattice) moved the blocks. ``skip`` leaves out blocks that are no longer in the tower.
    """
    t = state["tower"]
    cx, cy = t["center_base_xy_m"]
    yaw = math.radians(t["yaw_deg"])
    pitch = t["layer_height_m"]
    length, width = base.block_dimensions[0], base.block_dimensions[1]
    bz = base.robot_base_position[2]
    blocks = {int(k): v for k, v in state["blocks"].items() if int(k) not in skip}
    rec = SimpleNamespace(z0_table=t["table_z_m"], layer_height=pitch, blocks={})
    for n, b in blocks.items():
        x, y, z = b["position_base_m"]
        rec.blocks[n] = SimpleNamespace(number=n, layer=b["layer"], slot=b["slot"], x=x, y=y, z=z, yaw=math.radians(b["yaw_deg"]), roll=0.0, pitch=0.0)
    projection = project_to_physical(rec, (length, width))
    n_layers = max(18, 1 + max((b.layer for b in rec.blocks.values()), default=17))  # blocks stacked on top add layers
    scene = replace(base, scene="tower", tower_layers=n_layers, block_dimensions=(length, width, pitch), tower_xy=(0.0, 0.0), tower_yaw=yaw,
                    robot_base_position=(-cx, -cy, bz), table_top=bz + t["table_z_m"], measured_blocks={}, spacing=0.001,
                    position_std=(0.0, 0.0, 0.0), yaw_std=0.0, mass_std=0.0, dimension_std=(0.0, 0.0, 0.0))
    nominal = {b["name"]: b for b in _blocks(scene)}
    R = _yaw_rotation(yaw)
    measured, names = {}, {}
    for layer in sorted({b.layer for b in rec.blocks.values()}):
        free = [0, 1, 2]
        for b in sorted((b for b in rec.blocks.values() if b.layer == layer), key=lambda b: b.slot):
            local = R.T @ np.array([b.x - cx, b.y - cy, 0.0])
            tcoord = local[1] if layer % 2 == 0 else local[0]
            slot = min(free, key=lambda s: abs(tcoord - (s - 1) * (width + scene.spacing)))
            free.remove(slot)
            name = f"block_{layer:02d}_{slot}"
            names[b.number] = name
            world = np.array([b.x - cx, b.y - cy, b.z + bz])
            delta = wrap_pi(b.yaw - (yaw + (layer % 2) * math.pi / 2))
            if abs(delta) > math.pi / 2:
                delta = wrap_pi(delta + math.pi)
            entry = dict(position_offset=(R.T @ (world - np.asarray(nominal[name]["position"]))).tolist(), yaw_offset=float(delta))
            if thickness and b.number in thickness:  # thickness[n] <= 0: this block is thinner than its layer's thickest by that much (m); its bottom stays on the layer below
                entry["dimensions"] = [length, width, pitch + float(thickness[b.number])]
            m = (masses or {}).get(b.number, default_mass)
            if m is not None:
                entry["mass"] = float(m)
            measured[name] = entry
    # a slot whose block is not in the state (extracted, or skipped) stays empty
    absent = tuple(sorted(n for n in nominal if n not in names.values()))
    return replace(scene, measured_blocks=measured, absent_blocks=absent), names, projection


@dataclass
class PushSpec:
    """One replayed push: the target, the rod, the path along the push axis and the real force trace to compare with."""
    target: str
    direction: np.ndarray            # unit vector in the tower-centred world (horizontal)
    tip_start: np.ndarray            # rod tip at the start in the tower-centred world (z includes the table offset)
    s: np.ndarray                    # tip travel along ``direction`` [m] at each sample
    t: np.ndarray                    # sample times [s]
    rod_radius: float = 0.0075
    flat_tip: bool = True

    def trimmed(self, skip: float) -> "PushSpec":
        """The same push starting once the rod has travelled ``skip`` metres (the free-air part is not simulated)."""
        i = int(np.searchsorted(self.s, skip))
        return replace(self, tip_start=self.tip_start + self.direction * skip, s=self.s[i:] - skip, t=self.t[i:] - self.t[i])


class PushSim:
    """Dynamic twin of the tower with a kinematically driven rod; ``run`` returns force trace and final block poses."""

    def __init__(self, scene: SceneConfig, spec: PushSpec, *, impratio: float | None = None, freeze_below: int = 0, keep_dynamic: frozenset = frozenset()):
        self.scene = replace(scene, pusher_radius=spec.rod_radius, **({} if impratio is None else dict(contact_impratio=impratio)))
        self.spec = spec
        self.freeze_below = freeze_below
        self.keep_dynamic = frozenset(keep_dynamic)  # layers below freeze_below that stay free (a block there sticks out and can be hit)
        self.names: list[str] = []
        self._build()

    def _build(self) -> None:
        sp = self.spec
        # the side whose motion direction matches the push (the pusher body is moved to the real tip start afterwards)
        yaw = self.scene.tower_yaw
        layer = int(re.fullmatch(r"block_(\d+)_\d", sp.target).group(1))
        axis = np.array([math.cos(yaw), math.sin(yaw)]) if layer % 2 == 0 else np.array([-math.sin(yaw), math.cos(yaw)])
        side_sign = "-" if float(axis @ sp.direction[:2]) > 0 else "+"
        side = side_sign + ("x" if layer % 2 == 0 else "y")
        built = build_scene(self.scene, ActionConfig(target=sp.target, side=side, approach_gap=0.01))
        xml = built.xml
        if sp.flat_tip:  # a cut rod: flat end instead of the capsule's hemisphere (end face at the body origin)
            m = re.search(r'<geom name="pusher_geom" type="capsule" fromto="([^"]+)"', xml)
            v = np.array([float(x) for x in m.group(1).split()])
            back, front = v[:3], v[3:]
            d = built.direction
            shift = d * sp.rod_radius  # the capsule's front end sits one radius behind the origin: move the flat end to it
            new = " ".join(f"{x:.12g}" for x in np.concatenate([back + shift, front + shift]))
            xml = xml.replace(m.group(0), f'<geom name="pusher_geom" type="cylinder" fromto="{new}"')
        for name in built.block_names:  # layers far below the push are welded to the world: they only carry the load
            if int(name.split("_")[1]) < self.freeze_below and int(name.split("_")[1]) not in self.keep_dynamic:
                xml = re.sub(rf'<freejoint name="{name}_joint"\s*/>', "", xml)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.names = list(built.block_names)
        self.block_ids = np.array([self.model.body(n).id for n in self.names])
        self.dynamic = np.array([self.model.body(n).dofnum[0] > 0 for n in self.names])
        self.pusher = self.model.body("pusher").id
        self.pusher_geom = self.model.geom("pusher_geom").id
        self.slide_dof = self.model.joint("pusher_slide").dofadr[0]
        self.slide_qadr = self.model.joint("pusher_slide").qposadr[0]
        self.model.dof_armature[self.slide_dof] = 1e6  # effectively infinite mass: the path is dictated
        self.model.dof_damping[self.slide_dof] = 0.0
        self.model.jnt_range[self.model.joint("pusher_slide").id] = (-1.0, 1.0)
        self.direction = built.direction.copy()
        self.model.body_pos[self.pusher] = sp.tip_start
        self.model.opt.timestep = self.scene.timestep
        self.model.actuator_gear[:, 0] = 0.0  # no motor

    def pusher_force(self) -> float:
        """Contact force of the rod on blocks along the push direction [N] (positive = the rod pushes forward)."""
        total = 0.0
        f6 = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if self.pusher_geom in (c.geom1, c.geom2):
                mujoco.mj_contactForce(self.model, self.data, i, f6)
                frame = c.frame.reshape(3, 3)
                fw = frame.T @ f6[:3]  # force that geom1 exerts on geom2, in the world frame
                total += float(fw @ self.direction) * (1.0 if c.geom1 == self.pusher_geom else -1.0)  # = rod on block
        return total

    def face_distance(self) -> float:
        """Rod travel at which the flat end first touches the target's end face (from the compiled poses)."""
        mujoco.mj_forward(self.model, self.data)
        sp = self.spec
        b = self.model.body(sp.target).id
        R = self.data.xmat[b].reshape(3, 3)
        half = self.model.geom_size[self.model.geom(f"{sp.target}_geom").id]
        extent = float(np.abs(R.T @ self.direction) @ half)
        return float((self.data.xpos[b] - sp.tip_start) @ self.direction) - extent

    def poses(self) -> np.ndarray:
        """Block positions (x, y, z) and yaw, one row per block in ``self.names`` order."""
        out = np.zeros((len(self.names), 4))
        for i, b in enumerate(self.block_ids):
            out[i, :3] = self.data.xpos[b]
            q = self.data.xquat[b]
            out[i, 3] = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        return out

    def run(self, settle: float = 0.6, after: float = 0.6, record_every: int = 5) -> dict[str, Any]:
        m, d, sp = self.model, self.data, self.spec
        dt = m.opt.timestep
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        start_poses = self.poses()
        for _ in range(int(settle / dt)):  # let the (projected) reconstruction come to rest with the rod parked behind the face
            d.qpos[self.slide_qadr], d.qvel[self.slide_dof] = 0.0, 0.0
            mujoco.mj_step(m, d)
        rest_poses = self.poses()
        times, forces, s_log = [], [], []
        T = sp.t[-1]
        steps = int(T / dt)
        for k in range(steps):
            tk = k * dt
            s = float(np.interp(tk, sp.t, sp.s))
            v = float((np.interp(tk + dt, sp.t, sp.s) - s) / dt)
            d.qpos[self.slide_qadr], d.qvel[self.slide_dof] = s, v
            mujoco.mj_step(m, d)
            if k % record_every == 0:
                times.append(tk)
                forces.append(self.pusher_force())
                s_log.append(s)
        for _ in range(int(after / dt)):
            d.qpos[self.slide_qadr], d.qvel[self.slide_dof] = sp.s[-1], 0.0
            mujoco.mj_step(m, d)
        return dict(t=np.array(times), force=np.array(forces), s=np.array(s_log), start=start_poses, rest=rest_poses, final=self.poses(),
                    settle_drift_mm=1000 * np.linalg.norm(rest_poses[:, :3] - start_poses[:, :3], axis=1).max())
