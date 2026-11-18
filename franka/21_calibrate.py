"""Calibration pushes: small straight pushes of chosen blocks with the held tool, each logged and imaged before and after.

    python franka/21_calibrate.py --state results/scan-data-3/reconstruction/tower_state.json --plan-only          # which faces can be pushed
    python franka/21_calibrate.py --state ... --dry-run --experiments 91:20:4                                       # twin as the robot
    python franka/21_calibrate.py --state ... --ip 172.16.0.2 --experiments 91:20:4,107:20:4                        # real

An experiment is ``marker:push_mm:speed_mm_s``. The sequence: look at every target face once (camera in front of it, the
hand empty) to take the block's live position, pick the tool up, then for each experiment carry the rod to 30 mm in front of
the face, take RGB-D frames (before), push the stroke straight at the given speed (30 mm of free air first: that part gives the
arm's moving-friction bias, then the push), retract to the same standoff pose and take the same frames (after); finally put the tool back
in its socket. Output ``results/calibration/runs/<time>-m<marker>/``: meta.json, push.csv (time, joints, tracking error,
force/torque estimate), before.npz and after.npz (colour, depth in mm, measured joints). The comparison with the twin is in
``scripts/calibration_*.py``. Pushes are 15-25 mm (the standing decision); the arm aborts on 15 N of force deviation.
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "franka"))

import importlib.util

_spec = importlib.util.spec_from_file_location("demo20", ROOT / "franka" / "20_demo.py")
demo20 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo20)
push19 = demo20.push19
from fr_jenga import extraction
from fr_jenga.dual import DT, Trajectory
from fr_jenga.planner import plan_path_ompl

FORCE_LIMIT = 17.0  # N deviation of the force estimate that aborts a push; the robot's own cartesian reflex trips at about 20 N and leaves the rod in the tower (layer 3 middle block, 2026-10-28)
STANDOFF = 0.030
LOOK_DIST = 0.28


REF_TIP_PX = np.array([663.0, 503.0])  # where the rod tip appears in the standoff image when the tool sits correctly in the hand (runs 69, 67)
TIP_PX_TOL = 10.0  # between the pick-up and the push: 10 px = 4 mm at 0.26 m
TIP_PX_LIMIT = 45.0  # from the nominal tip: 45 px = 18 mm


ROD_MAX_DEPTH = 0.272  # m: the rod tip is 0.256 m from the camera; the tower face at the standoff is 0.286 m away


def rod_tip_median(colors, depths_m):
    """The rod tip over several frames: the median of the per-frame tips (single frames can be off by 30-40 px on depth holes), or None."""
    tips = [t for t in (rod_tip_pixel(c, z, bridge=True) for c, z in zip(colors, depths_m)) if t is not None]
    if len(tips) < max(1, len(colors) // 3):
        return None
    return np.median(np.array(tips), axis=0)


def _rod_tip_from_depth(color, depth_m, bridge=False):
    """The rod as the component, entering from the bottom edge, of pixels nearer than ROD_MAX_DEPTH (or without depth and whitish: the rod's
    near end is inside the D405's minimum range); its end face's centre, or None."""
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
    near = (depth_m > 0) & (depth_m < ROD_MAX_DEPTH)
    whiteish = (hsv[:, :, 2] > 150) & (hsv[:, :, 1] < 50)
    m = (near | ((depth_m <= 0) & whiteish)).astype(np.uint8)
    if bridge:
        # (2026-11-13, marker 51 at hand roll 0) the brightly lit rod has depth holes across its middle: they cut the tip off the part that enters
        # from the bottom edge and the tip read 40 px low; a tall closing bridges such gaps along the rod, but only across pixels WITHOUT depth
        # (holes): at the pick-up pose a plain closing joined the rod to things just beyond its tip and the tip read 51 px high
        closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((41, 9), np.uint8))
        m = m | (closed & (depth_m <= 0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    best = None
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if y + h >= color.shape[0] - 3 and y > 100 and a > 3000 and h > 150 and w < 200 and (best is None or a > stats[best][4]):
            best = i
    if best is None:
        return None
    ys, xs = np.nonzero(lab == best)
    top = ys.min()
    end = ys <= top + 6
    return np.array([float(np.round(xs[end].mean())), float(top)])


def rod_tip_pixel(color, depth_m=None, bridge=False):
    """Tip of the white rod in an image of the held tool (the rod enters from the bottom edge); None if not found. With the aligned depth image
    (metres) only pixels nearer than ROD_MAX_DEPTH (or without depth: the rod's near end is inside the D405's minimum range) count: white things
    behind the rod (stickers, the tool stand, the wall) otherwise merge with it and move its tip (2026-11-10: 71 px at a hand roll of 270 deg).
    (2026-11-13) First from the depth alone: the rod is every pixel nearer than ROD_MAX_DEPTH (plus the whitish ones without depth near the
    camera). In the afternoon light the rod's end is not 'white' (V > 225): the colour mask found no rod all day, or stopped 37-60 px short
    of the tip, and marker 51 was refused as 'tool turned in the hand' with the tip exactly in place. The depth version found the tip at
    499-506 px in every real standoff image of November; the colour mask is the fallback."""
    if depth_m is not None:
        tip = _rod_tip_from_depth(color, depth_m, bridge)
        if tip is not None:
            return tip
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 2] > 225) & (hsv[:, :, 1] < 35)
    if depth_m is not None:
        white &= (depth_m <= 0) | (depth_m < ROD_MAX_DEPTH)
    m = white.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    best = None
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if y + h >= color.shape[0] - 3 and a > 3000 and h > 150 and w < 200 and (best is None or a > stats[best][4]):
            best = i
    if best is None:
        return None
    ys, xs = np.nonzero(lab == best)
    top = ys.min()
    end = ys <= top + 6  # the rod's end face is ~37 px wide: its centre, not one (arbitrary) topmost pixel (2026-11-10: 15 px off at a hand roll of 270 deg)
    return np.array([float(np.round(xs[end].mean())), float(top)])


class Calibrator(demo20.Demo):
    GRASP_FORCE = 40.0  # the 20 N of the demo let the tool turn in the pads under a loaded push (rod tip 15 mm out of place after run 67)

    def __init__(self, args):
        args.no_video, args.fps, args.no_window = True, 15, True
        super().__init__(args)
        self.faces: dict[int, dict] = {}
        self._open_gripper = self.arm.set_gripper
        self.arm.set_gripper = self._guarded_gripper  # never let go of the tool anywhere but in its socket
        self.tip_cam = np.zeros(3)
        self.tip_px0 = None
        self.runs_dir = ROOT / "results" / "calibration" / "runs"
        self.q_top = self.tool_viewpoint()
        # the keep-out box round the standing tool (tool_area_boxes): off while the tool is in the hand (its rod hangs where the box is)
        top = np.array(json.loads((ROOT / "results" / "tool-view" / "tool_scene.json").read_text())["top_center_base_m"])
        m = self.world.model
        self.tool_box_geoms = [g for g in range(m.ngeom) if m.geom(g).name.startswith("keep_out")
                               and np.linalg.norm(m.geom_pos[g][:2] - (top[:2] + self.base_pos[:2])) < 0.003]

    def tool_box(self, on: bool):
        for g in self.tool_box_geoms:
            self.world.model.geom_contype[g], self.world.model.geom_conaffinity[g] = (1, 1) if on else (0, 0)

    def in_tool_box_only(self, q) -> bool:
        """The arm stands inside the tool's keep-out margin box and touches nothing else (2026-11-13: the scan tour ended with link 5 in
        it; every plan from there was refused, start in collision)."""
        if not self.tool_box_geoms or self.world.model.geom_contype[self.tool_box_geoms[0]] == 0:
            return False
        names = {self.world.model.geom(g).name for g in self.tool_box_geoms}
        cols = self.world.collisions(np.asarray(q))
        return bool(cols) and all(c.split(" / ")[0] in names for c in cols)

    def tool_box_escape(self, q0, q1):
        """Straight joint-space steps from q0 toward q1 (else toward home) until the arm is 10 steps past the margin box, every step checked
        against everything but the box (the tool model itself, the tower and the table stay solid). Returns the end point or None."""
        home = np.array([0, -0.3, 0, -2.0, 0, 1.8, 0.785])
        for target in (np.asarray(q1, float), home):
            n = max(2, int(np.ceil(np.max(np.abs(target - q0)) / 0.004)))
            out, past = None, 0
            for s in np.linspace(0, 1, n + 1)[1:]:
                q = q0 + s * (target - q0)
                self.tool_box(False)
                hit = self.world.collisions(q)
                self.tool_box(True)
                if hit:
                    break
                if not self.world.collisions(q):
                    past += 1
                    out = q
                    if past >= 10:
                        return out
            if out is not None and np.allclose(out, target):
                return out
        return None

    def self_clearance_only(self, q) -> bool:
        """The arm stands where only the self-clearance rule is broken (2026-11-13: a scan leg stopped by the robot's self-collision reflex)."""
        cols = self.world.collisions(np.asarray(q))
        return bool(cols) and all(c.startswith("self-clearance") for c in cols)

    def plan(self, q0, q1, title, seed=1, timeout=30):
        if self.self_clearance_only(q0):
            # the way out may not bring any links closer than they are now; the full rule again from there on
            print(f"{title}: the arm stands below the self-clearance ({self.world.collisions(np.asarray(q0))[0]}): planning the way out "
                  "without coming any closer", flush=True)
            saved = self.world.relax_self_clearance(q0)
            try:
                return self._plan_ompl(q0, q1, title, seed, timeout)
            finally:
                self.world.restore_self_clearance(saved)
        if self.world.collisions(np.asarray(q0)) and self.only_margin(q0):
            # (2026-11-14) the arm stands inside this world's 25 mm clearance but touches nothing (a scan tour, planned with 20 mm, ended with
            # link 4 next to the wall): the way out is planned and checked with a 10 mm clearance
            print(f"{title}: the arm stands inside the clearance margin ({self.world.collisions(np.asarray(q0))[0]}): planning the way out with "
                  "10 mm", flush=True)
            return self.with_clearance(0.010, lambda: self._plan_ompl(q0, q1, title, seed, timeout))
        if self.in_tool_box_only(q0):
            esc = self.tool_box_escape(np.asarray(q0, float), q1)
            if esc is not None:
                print(f"{title}: the arm starts inside the tool's margin box: stepping out of it first", flush=True)
                return [np.asarray(q0, float), esc, *self._plan_ompl(esc, q1, title, seed, timeout)[1:]] if not np.allclose(esc, q1) else [np.asarray(q0, float), esc]
        return self._plan_ompl(q0, q1, title, seed, timeout)

    def with_clearance(self, clr, fn):
        """Run ``fn`` with the planning world's clearance (config and the robot geoms' margins) set to ``clr``, then restore it."""
        w = self.world
        old_c = w.config.planning.clearance
        old_m = {g: float(w.model.geom_margin[g]) for g in w.robot_geoms}
        object.__setattr__(w.config.planning, "clearance", clr)
        for g in w.robot_geoms:
            w.model.geom_margin[g] = clr
        try:
            return fn()
        finally:
            object.__setattr__(w.config.planning, "clearance", old_c)
            for g, mg in old_m.items():
                w.model.geom_margin[g] = mg

    def only_margin(self, q) -> bool:
        """In collision with this world's clearance, but clear with 5 mm: the arm only stands inside the margin."""
        return not self.with_clearance(0.005, lambda: self.world.collisions(np.asarray(q)))

    def run(self, path, label_text, tower=True, speed=None, **kw):
        if len(path) and self.world.collisions(np.asarray(path[0])) and self.only_margin(path[0]) and not self.self_clearance_only(path[0]):
            return self.with_clearance(0.010, lambda: super(Calibrator, self).run(path, label_text, tower, speed, **kw))
        if len(path) and self.self_clearance_only(path[0]):  # validated as it was planned: never closer than at the start
            saved = self.world.relax_self_clearance(path[0])
            try:
                return super().run(path, label_text, tower, speed, **kw)
            finally:
                self.world.restore_self_clearance(saved)
        if len(path) and self.in_tool_box_only(path[0]):  # an escape path: validated with the margin box off (everything else on)
            self.tool_box(False)
            try:
                return super().run(path, label_text, tower, speed, **kw)
            finally:
                self.tool_box(True)
        return super().run(path, label_text, tower, speed, **kw)

    def step2_tool(self):
        if self.fingers:  # no tool: close the empty fingers for the push
            self.arm_open()
            if self.live:
                self.arm.set_gripper(0.0)
            for w in (self.world, self.stroke_world):
                w.set_gripper(0.0)
            print("finger push: the fingers are closed (no tool)", flush=True)
            return
        if self.side:
            self.side_pickup()
        else:
            super().step2_tool()
        self.tool_box(False)

    def step4_return(self):
        if self.fingers:  # nothing to put back: open the fingers, above the socket as after a tool return
            self.holding = False
            if self.live:
                self._open_gripper(0.08)
            for w in (self.world, self.stroke_world):
                w.set_gripper(0.08)
            self.run(self.plan(self.arm.q, np.array(self.pick["q_pre"]), "above the socket (after the finger push)", seed=8), "above the socket")
            return
        self.tool_box(False)
        if self.side:
            self.side_return()
        else:
            super().step4_return()
        self.tool_box(True)

    # ---------------------------------------------------------------- the side grasp of the tool (operator's idea, 2026-11-13/14)
    # The handle gripped from its side: the rod (the tool axis, pointing down in the socket) lies along the hand's x axis, the fingers close
    # across one pair of the square handle's faces, the hand comes in horizontally. The push then has the hand pointing down (or anywhere
    # round the rod) and the rod level: the arm need not swing its wrist back (2026-11-14 study: push lines for 36 of 36 candidates, the grasp
    # along the fingers 25, with the wall 40 cm behind the base). Chosen per block only where the usual grasp has no push line.
    # N: the push loads the pads along their faces (friction only). 60 N until 2026-11-17: the hand holds the tool for ~7 min per block (pick-up,
    # probe, decision, push) and went 31 -> 58 C, then dropped off the controller (Desk: End Effector not connected). The motor heat goes with
    # the square of the force: 40 N is less than half; 2 pads x 40 N still hold far more than the pushes (peaks 2-7 N, at most ~13 N)
    SIDE_GRASP_FORCE = 30.0  # (2026-11-17 afternoon) 40 N still took the hand 40 -> 57 C in one tool cycle: 2 pads x 30 N hold ~24 N by friction
    SIDE_ROLLS = tuple(range(0, 360, 30))  # hand turned about the rod from "pointing down", degrees
    SIDE_APPROACH = (0.12, 0.15, 0.18)  # m: the horizontal approach line to the handle starts this far from it (outside the 7 cm keep-out box)
    SIDE_LIFT = 0.120  # m: straight up out of the socket (as the usual pick-up line)

    @property
    def side(self) -> bool:
        return getattr(self, "tool_grip", "axial") == "side"

    # ---------------------------------------------------------------- the push with the closed fingers (operator, 2026-11-16)
    # For a block in an outer slot (0 or 2) its outer long side is the tower's outside: the closed fingers can push its end face from that
    # open side, pointing in across the end face (finger width 21 mm upright: fits the 30 mm slot), the hand sliding along the outside of
    # the tower. No tool: no pick-up, no return. The pushing face is the outer face of one finger near its base (26.3 mm off the closing
    # plane, 58-94 mm from the flange; measured on the model); the fingertip stays 3 mm short of the middle block.
    FINGER_FACE = 0.0263  # m: the closed fingers' outer face from the closing plane (hand y)
    FINGER_CONTACT_Z = 0.075  # m from the flange along the fingers: the middle of the pushing patch
    FINGER_PLAN_Z = 0.105  # m: the point put on the block's centre line (larger = the hand further out): the hand body (its finger mounts reach
    #                        66 mm from the flange) stays ~10 mm outside the tower's side, the fingertip ~18 mm inside the target block, the
    #                        pushing patch on the outer ~14 mm of its end face (2026-11-16: at 0.090 the hand body was inside the side face)
    FINGER_MIN_LAT = 0.035  # m: only blocks whose end face centre is this far off the tower's centre line (outer slots)

    @property
    def fingers(self) -> bool:
        return getattr(self, "tool_grip", "axial") == "fingers"

    def pushing_tool_state(self):
        return "standing" if self.fingers else "held"

    def pushing_gripper(self):
        return 0.0 if self.fingers else 0.032

    def finger_out_dir(self, d, face):
        """(unit horizontal vector from the block's middle towards its open outer side, |lateral offset| of its end face) for a push along d."""
        c = np.array(self.state["tower"]["center_base_xy_m"])
        perp = np.array([-d[1], d[0], 0.0])
        perp /= np.linalg.norm(perp)
        lat = float((np.asarray(face, float)[:2] - c) @ perp[:2])
        return perp * (1.0 if lat >= 0 else -1.0), abs(lat)

    def hand_options(self, d):
        """Hand rotations for a push along ``d``: [(key, R_WH, hand roll in degrees)]. Usual grasp: the four turns about the rod (= hand z);
        side grasp: the rod along hand x = d, the hand's approach axis turned about the rod in SIDE_ROLLS steps from pointing down."""
        if self.fingers:
            d = np.asarray(d, float) / np.linalg.norm(d)
            out, lat = self.finger_out_dir(d, getattr(self, "_push_face", np.zeros(3)))
            if lat < self.FINGER_MIN_LAT:
                return []  # a middle block: no open side
            zh = -out
            opts = []
            for k, sg in enumerate((1.0, -1.0)):  # which finger's outer face pushes
                yh = -sg * d
                opts.append((k, np.column_stack([np.cross(yh, zh), yh, zh]), 0 if sg > 0 else 180))
            return opts
        if not self.side:
            return [(q, push19.hand_rotation(d, q), 90 * q) for q in range(4)]
        d = np.asarray(d, float) / np.linalg.norm(d)
        down = np.array([0.0, 0.0, -1.0])
        across = np.cross(d, down)
        across /= np.linalg.norm(across)
        out = []
        for k, roll in enumerate(self.SIDE_ROLLS):
            r = math.radians(roll)
            z = math.cos(r) * down + math.sin(r) * across
            out.append((k, np.column_stack([d, np.cross(z, d), z]), roll))
        return out

    def roll_of(self, key) -> int:
        if self.fingers:
            return 0 if key == 0 else 180
        return self.SIDE_ROLLS[key] if self.side else 90 * key

    def finger_point(self, R_WH, plan=True):
        """The finger point in the hand frame: the planning point (on the block's centre line) or the contact point (replay, analysis)."""
        d = getattr(self, "_push_dir", None)
        sg = 1.0 if d is None or float(R_WH[:, 1] @ d) < 0 else -1.0
        return np.array([0.0, -sg * self.FINGER_FACE, self.FINGER_PLAN_Z if plan else self.FINGER_CONTACT_Z])

    def cam_pose_for_tip(self, tip, R_WH):
        """Camera pose (for the IK) with the rod tip at ``tip`` and the hand at ``R_WH``; the grasp in use decides where the tip is in the hand."""
        if not self.side and not self.fingers:
            return push19.camera_pose_for_tip(self.world, tip, R_WH)
        cam = self.world.config.camera
        R_WF = R_WH @ push19.R_FH.T
        tip_h = self.finger_point(R_WH) if self.fingers else self.world.tool_tip_in_hand
        p_F = np.asarray(tip, float) - R_WH @ tip_h
        return p_F + R_WF @ np.asarray(cam.mount_position) + self.base_pos, R_WF @ cam.mount_rotation()

    def _tcp_ik_line(self, points, R_WH, q_seed, label):
        """Joints with the TCP (fingertip centre, 103.4 mm along the hand z) at each point, hand rotation R_WH; continuous or RuntimeError."""
        cam = self.world.config.camera
        R_WF = R_WH @ push19.R_FH.T
        out, q_prev = [], q_seed
        for p in points:
            p_F = np.asarray(p, float) - 0.1034 * R_WH[:, 2]
            q = push19.precise_ik(self.world, p_F + R_WF @ np.asarray(cam.mount_position) + self.base_pos, R_WF @ cam.mount_rotation(), q_prev)
            if q is None or (out and np.max(np.abs(q - out[-1])) > 0.02):
                raise RuntimeError(f"{label}: no clean straight line")
            out.append(q)
            q_prev = q
        return np.array(out)

    def side_grasp_options(self, closing_axes):
        """Hand rotations for the side grasp in the socket: x = down (the rod), y = a closing axis across a pair of the handle's faces."""
        out = []
        for ax in closing_axes:
            y = np.array([ax[0], ax[1], 0.0]) / np.linalg.norm(ax[:2])
            for sgn in (1.0, -1.0):
                x, yy = np.array([0.0, 0.0, -1.0]), sgn * y
                out.append(np.column_stack([x, yy, np.cross(x, yy)]))
        return out

    def side_lines(self, cube, R, q_seed):
        """(approach line joints, lift line joints) for the side grasp of the handle centred at ``cube`` with hand rotation R, or None. The
        approach comes in along the hand z; the lift goes straight up. Checked with the standing tool and its margin box out of the model (the
        fingers go round the handle), everything else in."""
        z = R[:, 2]
        rng = np.random.default_rng(7)
        anchors = [np.asarray(q_seed, float), np.array([0, -0.3, 0, -2.0, 0, 1.8, 0.785]), np.asarray(self.arm.q, float)]
        seeds = [*anchors, *[a_ + rng.normal(0, 0.6, 7) for a_ in anchors for _ in range(40)]]  # few arm poses fit here (3 of 82)
        for back in self.SIDE_APPROACH:
            # (2026-11-14) the grasp end first, from several seeds: one seed gave an elbow in the wall or no line at all
            tried = []
            for seed in seeds:
                if len(tried) >= 20:
                    break
                try:
                    end = self._tcp_ik_line([cube], R, seed, "side grasp pose")[0]
                except RuntimeError:
                    continue
                if any(np.max(np.abs(end - t)) < 0.05 for t in tried):
                    continue
                tried.append(end)
                try:
                    app = self._tcp_ik_line([cube - z * s for s in np.arange(0.0, back + 1e-9, push19.STEP)], R, end, "side approach")[::-1]
                    lift = self._tcp_ik_line([cube + np.array([0, 0, h]) for h in np.arange(0.0, self.SIDE_LIFT + 1e-9, push19.STEP)], R, app[-1],
                                             "side lift")
                except RuntimeError:
                    continue
                self.tool_box(False)
                self.world.set_tool_state("standing", collide_standing=False)
                self.world.set_gripper(self.pick["opening"])
                try:
                    if any(self.world.collisions(app[i]) for i in range(0, len(app), 4)):
                        continue
                finally:
                    self.world.set_tool_state("standing")
                    self.tool_box(True)
                if self.world.collisions(app[0]):  # the start: clear of everything, the margin box included (the free path ends there)
                    continue
                # the lift with the tool in the hand (the socket model goes with the standing tool; the margin box round it is off)
                self.world.set_tool_state("held")
                self.world.set_gripper(0.032)
                self.tool_box(False)
                try:
                    # while the rod is still in the socket hole (the socket is 60 mm tall, 2026-11-16) the line is not checked (the usual
                    # pick-up does not check its lift at all)
                    skip = int(round(1000 * (self.world.config.tool_stand.socket_height + 0.010)))
                    if any(self.world.collisions(lift[i]) for i in range(skip, len(lift), 4)):
                        continue
                finally:
                    self.tool_box(True)
                    self.world.set_tool_state("standing")
                    self.world.set_gripper(self.pick["opening"])
                return app, lift
        return None

    SIDE_SEAT_EXTRA = 0.006  # m the insertion goes on below the pick-up height (the usual return: 5 mm), to stop on the socket floor
    SIDE_TCP_UP = 0.006  # m above the handle's nominal centre (2026-11-14, first real try: the fingers closed low on the handle, 40.7 mm wide)

    def side_cube(self):
        """Where the side grasp puts the TCP (base frame): the saved socket position, SIDE_TCP_UP above the handle's nominal centre (20 mm
        below the marker plane)."""
        c = np.array(self.pick["cube_center_m"], float)
        return np.array([c[0], c[1], c[2] + self.SIDE_TCP_UP])

    def side_pickup(self):
        """Pick the tool up gripping its handle from the side (see SIDE_GRASP_FORCE). Same socket check as the usual pick-up."""
        path = self.plan(self.arm.q, self.q_top, "to a viewpoint above the tool", seed=4)
        self.run(path, "above the tool")
        time.sleep(0.8)
        ref = np.array(json.loads((ROOT / "results" / "tool-view" / "socket_marker_reference.json").read_text())["marker_center_m"])
        axes = None
        if self.live:
            found = self.locate(200, demo20.TOOL_MARKER_MM, self.T_fc_raw)
            if found is None:
                raise RuntimeError("marker 200 was not seen above the tool")
            off = 1000 * (found[0] - ref)
            if np.linalg.norm(off[:2]) > self.SOCKET_XY_TOL or abs(off[2]) > self.SOCKET_Z_TOL:
                raise RuntimeError(f"the tool is not standing in its socket (marker {np.round(off, 1).tolist()} mm off the saved placement)")
            axes = [np.asarray(a, float)[:2] for a in self.last_axes]
            print(f"marker 200 {np.round(off, 1).tolist()} mm from the saved placement: the tool is in its socket", flush=True)
        if not axes:  # dry run: the handle as at the first pick-up
            y0 = np.array(self.pick["hand_R"])[:2, 1]
            axes = [y0, np.array([-y0[1], y0[0]])]
        cube = self.side_cube()
        found = None
        for R in self.side_grasp_options(axes):
            lines = self.side_lines(cube, R, np.array(self.pick["q_pre"]))
            if lines is not None:
                found = (R, *lines)
                break
        if found is None:
            raise RuntimeError("no side grasp of the handle plans (approach and lift)")
        R, app, lift = found
        self.side_R = R
        print(f"side grasp: hand coming in along {np.round(R[:, 2], 2).tolist()}, fingers closing along {np.round(R[:, 1], 2).tolist()}", flush=True)
        if self.live:
            self.arm.set_gripper(self.pick["opening"])
        self.world.set_gripper(self.pick["opening"])
        self.run(self.plan(self.arm.q, app[0], "to the side of the handle", seed=5), "beside the handle")
        self.tool_box(False)
        self.world.set_tool_state("standing", collide_standing=False)
        spl = CubicSpline(np.arange(len(app)) * push19.STEP, app, axis=0)
        self.run_line(spl, 0.0, (len(app) - 1) * push19.STEP, 0.02, 0.03, "in round the handle")
        if self.live:
            res = self.arm.grasp(0.032, speed=0.03, force=self.SIDE_GRASP_FORCE, eps_inner=0.010, eps_outer=0.010)
            if not res["success"] or not self.HANDLE_WIDTH[0] < res["width"] < self.HANDLE_WIDTH[1]:
                print(f"side grasp closed at {1000 * res['width']:.1f} mm (expected {1000 * self.HANDLE_WIDTH[0]:.0f}-{1000 * self.HANDLE_WIDTH[1]:.0f}): "
                      "holding still 8 s for a look, then opening", flush=True)
                time.sleep(8.0)
                self.arm.set_gripper(self.pick["opening"])  # still in the socket: opening is safe
                raise RuntimeError(f"side grasp of the handle failed ({res}): released, the tool stays in its socket")
            self.grasp_width = res["width"]
            print(f"handle gripped from the side at {1000 * res['width']:.1f} mm, {self.SIDE_GRASP_FORCE:.0f} N (TCP {1000 * cube[2]:.1f} mm high)", flush=True)
        self.world.set_gripper(0.032)
        self.world.set_tool_state("held")
        self.holding = True
        time.sleep(0.5)
        spl = CubicSpline(np.arange(len(lift)) * push19.STEP, lift, axis=0)
        self.run_line(spl, 0.0, (len(lift) - 1) * push19.STEP, 0.02, 0.03, "lift the tool out of its socket")
        if self.live:
            width = self.arm.real_state()["gripper_width"]
            if width is None or abs(width - self.grasp_width) > 0.003:
                raise RuntimeError(f"the fingers moved from {1000 * self.grasp_width:.1f} to {1000 * (width or 0):.1f} mm during the lift: the tool slipped")

    def side_return(self):
        """Put the side-gripped tool back: above the socket, straight down until it sits (force stop), checked seated, open, back out along
        the hand z, then above the socket as after the usual return."""
        cube = self.side_cube()
        y0 = np.array(self.pick["hand_R"])[:2, 1]
        opts = self.side_grasp_options([y0, np.array([-y0[1], y0[0]])])
        if getattr(self, "side_R", None) is not None:
            opts = [self.side_R, *opts]
        else:  # another process (recovery): the hand as it really holds the tool now decides
            _, R_WF = self.world.flange_pose(np.asarray(self.arm.q, float))
            R_now = R_WF @ push19.R_FH
            opts.sort(key=lambda R: float(np.linalg.norm(R - R_now)))
            if float(R_now[:, 0] @ np.array([0.0, 0.0, -1.0])) > 0.9986:  # the rod within 3 deg of vertical: exactly the hand as it holds the tool
                opts.insert(0, R_now)
        # (2026-11-14) the same checked lines as the pick-up, reversed: down along the lift, out along the approach (a back-out built from
        # another arm pose ended with link 5 against the hand)
        found = None
        for R in opts:
            # seeded from where the arm is: the same arm configuration as the hand that holds the tool (seeded from above the socket, the
            # search found another configuration for the same hand pose, and the arm was not "on the line": dry run, 2026-11-14)
            lines = self.side_lines(cube, R, np.asarray(self.arm.q, float))
            if lines is not None:
                app, lift = lines
                found = (R, lift[::-1], app[::-1])
                break
        # side_lines leaves the world as for the empty hand: the tool is in the hand now (and the margin box off, as step4_return set it)
        self.world.set_tool_state("held")
        self.world.set_gripper(0.032)
        self.tool_box(False)
        if found is None:
            raise RuntimeError("no side-grasp line into the socket")
        R, down, back = found
        # (2026-11-14, first real return) the line ended at the pick-up height: no contact, no force stop, so "seated" could not be told and
        # the fingers rightly stayed shut. As the usual return: on to SIDE_SEAT_EXTRA below it, stopped by the socket floor (6 N)
        extra = self._tcp_ik_line([cube - np.array([0, 0, h]) for h in np.arange(push19.STEP, self.SIDE_SEAT_EXTRA + 1e-9, push19.STEP)], R, down[-1],
                                  "below the seat")
        down = np.vstack([down, extra])
        spl = CubicSpline(np.arange(len(down)) * push19.STEP, down, axis=0)
        n_fast = int(round((self.SIDE_LIFT - 0.040) / push19.STEP))
        ss = np.arange(len(down)) * push19.STEP
        err = np.max(np.abs(down - np.asarray(self.arm.q)), axis=1)
        k_here = int(np.argmin(err))
        if err[k_here] < 0.003:  # already on the line (a return that stopped there): on from here, no free path past the socket
            s_from = float(ss[k_here])
            print(f"the arm stands on the insertion line, {1000 * (ss[-1] - s_from):.0f} mm before its end: going on from here", flush=True)
        else:
            self.run(self.plan(self.arm.q, down[0], "to above the socket (side grasp)", seed=7), "above the socket")
            self.run_line(spl, 0.0, n_fast * push19.STEP, 0.02, 0.03, "down to 40 mm above the seat")
            s_from = n_fast * push19.STEP
        s_end = (len(down) - 1) * push19.STEP
        s_t = s_from + push19.speed_profile(s_end - s_from, 0.006, 0.01)
        seated = False
        for attempt in range(2):
            res = self.arm.run([], "insert", tower=True, force_limit=6.0, force_stop_ok=True, traj=Trajectory(spl(s_t), [0, len(s_t) - 1]),
                               validate=False)
            holding, self.holding = self.holding, False
            tcp = self.ee_point(self.arm.q) - self.base_pos
            self.holding = holding
            seated = bool(res.get("stopped_by_force")) and abs(tcp[2] - cube[2]) < 0.006 and np.linalg.norm(tcp[:2] - cube[:2]) < 0.004
            print(f"side insertion {attempt + 1}: {'seated' if seated else 'not seated'} (TCP {np.round(1000 * tcp, 1).tolist()} mm, handle centre "
                  f"{np.round(1000 * cube, 1).tolist()})", flush=True)
            if seated or not self.live or attempt == 1:  # (2026-11-14) no lift after the last attempt
                break
            self.run([self.arm.q, spl(n_fast * push19.STEP)], "lift to retry", speed=0.02, validate=False)
            s_t = n_fast * push19.STEP + push19.speed_profile(s_end - n_fast * push19.STEP, 0.006, 0.01)
        if self.live:
            if not seated:
                raise RuntimeError("the tool did not seat in the socket (side grasp): not letting go of it")
            self.arm.set_gripper(self.pick["opening"])
            width = self.arm.real_state()["gripper_width"]
            if width is None or width < self.pick["opening"] - 0.004:
                raise RuntimeError(f"the fingers opened only to {1000 * (width or 0):.1f} mm: not backing out")
        self.world.set_gripper(self.pick["opening"])
        self.world.set_tool_state("standing", collide_standing=False)
        self.holding = False
        q_seat = np.array(self.arm.q)
        back = back + (q_seat - back[0]) * np.clip(1.0 - np.arange(len(back)) * push19.STEP / 0.03, 0.0, 1.0)[:, None]  # from where it stopped
        spl = CubicSpline(np.arange(len(back)) * push19.STEP, back, axis=0)
        self.run_line(spl, 0.0, (len(back) - 1) * push19.STEP, 0.02, 0.03, "back out from the handle")
        self.world.set_tool_state("standing")
        self.run(self.plan(self.arm.q, np.array(self.pick["q_pre"]), "above the socket", seed=8), "above the socket")
        print("the tool is back in its socket (side grasp)", flush=True)

    def tool_viewpoint(self):
        """Joints for the look at marker 200: the camera above the tool looking down, as from the stored viewpoint (demo q_top), but turned about
        its optical axis and lowered so that the joints stay as close as possible to the pose above the socket. The stored viewpoint turns the
        wrist about 40 deg away from the grasp, and the camera dropped off the USB bus on the way there again and again (2026-11-10)."""
        if (ROOT / "results" / "tool-view" / "tool_view_pose.json").exists():  # chosen by the operator at the tool's current place
            print("marker-200 viewpoint: the operator's (results/tool-view/tool_view_pose.json)", flush=True)
            return self.q_top
        q_ref = np.array(self.pick["q_pre"])
        p_top, R_top = self.world.camera_pose(self.q_top)
        rng = np.random.default_rng(5)
        best = (float(np.max(np.abs(self.q_top - q_ref))), self.q_top)
        for dz in (0.0, -0.05, -0.10, -0.15):
            for roll in np.radians(np.arange(0, 360, 15)):
                Rz = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1.0]])
                q = self.world.solve_ik(p_top + np.array([0, 0, dz]), R_top @ Rz, [q_ref, *[q_ref + rng.normal(0, 0.3, 7) for _ in range(4)]])
                if q is not None and float(np.max(np.abs(q - q_ref))) < best[0]:
                    best = (float(np.max(np.abs(q - q_ref))), q)
        print(f"marker-200 viewpoint: largest joint change from the pose above the socket {best[0]:.2f} rad (stored viewpoint "
              f"{float(np.max(np.abs(self.q_top - q_ref))):.2f} rad); q {np.round(best[1], 3).tolist()}", flush=True)
        return best[1]

    TOWER_PAD = 0.10  # m of extra distance the free-space planner keeps from the tower (cable slack, protruding blocks), on top of the model's clearance

    def extra_keepout(self):
        """Boxes following the tower's turned footprint, padded by TOWER_PAD: the planner cannot enter them, so the arm, the tool and the
        cable stay clear. The last 150-300 mm in front of a face is a straight line planned with the stroke world."""
        import math

        from fr_jenga.padding import padded_tower_boxes

        from fr_jenga.toolgrasp import tool_area_boxes

        t = self.state["tower"]
        # as tall as the scanned tower, stacked levels included (2026-11-13: it was fixed at 18 levels; the stacking adds levels on top)
        n_layers = max(18, 1 + max((b["layer"] for b in self.state["blocks"].values()), default=17))
        return tool_area_boxes(ROOT, self.D, with_scene=False) + padded_tower_boxes(t["center_base_xy_m"][0], t["center_base_xy_m"][1], math.radians(t["yaw_deg"]), 0.076, self.TOWER_PAD,
                                  t["table_z_m"] + n_layers * t["layer_height_m"] + 0.06 + self.TOWER_PAD / 2)

    def marker_assignment(self, base):
        """Sticker numbers as in the reconstruction (block n owns 2n and 2n+1; yaw folded into (-90, 90] swaps the ends)."""
        import math

        from fr_jenga.reconstruct import wrap_pi

        yaw0 = math.radians(self.state["tower"]["yaw_deg"])
        ids = {}
        for n, b in self.state["blocks"].items():
            delta = wrap_pi(math.radians(b["yaw_deg"]) - (yaw0 + (b["layer"] % 2) * math.pi / 2))
            flipped = abs(delta) > math.pi / 2
            ids[(b["scene_block"], "A")], ids[(b["scene_block"], "B")] = (2 * int(n) + 1, 2 * int(n)) if flipped else (2 * int(n), 2 * int(n) + 1)
        return ids

    def _guarded_gripper(self, width, *a, **k):
        """Opening the fingers while the tool is in the hand is only allowed with the handle in its socket (hand within 6 mm of the
        socket axis and below 235 mm): anything else raises, so a failure or a bug cannot drop the tool onto the tower or the table."""
        if self.holding and width > 0.045:
            tcp = self.ee_point(self.arm.q) - self.base_pos
            socket = np.array(self.pick["cube_center_m"])
            if np.linalg.norm(tcp[:2] - socket[:2]) > 0.006 or tcp[2] > 0.235:
                raise RuntimeError(f"refusing to open the gripper with the tool in the hand away from its socket (TCP {np.round(1000 * tcp, 0).tolist()} mm)")
        return self._open_gripper(width, *a, **k)

    def _plan_ompl(self, q0, q1, title, seed=1, timeout=30):
        """OMPL plan with a fine collision check, validated exactly as the executor will (every 0.01 rad); other seeds on a rejection."""
        from fr_jenga.dual import build_trajectory, validate_trajectory

        for k in range(8):
            path = plan_path_ompl(self.world, q0, q1, timeout=timeout, seed=seed + 11 * k, check_resolution=0.003)
            if path is None:
                continue
            problems = validate_trajectory(self.world, build_trajectory(path, self.arm.speed, self.arm.accel))
            if not problems:
                return path
            print(f"{title}: plan {k + 1} rejected ({problems[0]}), trying another seed", flush=True)
        start, goal = self.world.collisions(q0), self.world.collisions(q1)
        raise RuntimeError(f"{title}: no collision-free path (start in collision with {start[:4]}, goal in collision with {goal[:4]}); start q {np.round(q0, 4).tolist()}")

    # ---------------------------------------------------------------- geometry
    def face_of(self, marker: int):
        face, n, block = push19.face_geometry(self.state, marker)
        return face, n, -n, block

    def look(self, marker: int) -> dict:
        """Camera 28 cm in front of the face, looking along the block axis; returns the live face position."""
        face, n, d, block = self.face_of(marker)
        centre = face + n * LOOK_DIST
        down = np.array([0.0, 0.0, -1.0])
        sols, rng = [], np.random.default_rng(3)
        for roll in (0.0, 90.0, 180.0, 270.0):
            right = np.cross(down, d)
            R0 = np.column_stack([right, down, d])
            c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
            R = R0 @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            for _ in range(20):
                q = self.world.solve_ik(centre + self.base_pos, R, [self.arm.q + rng.normal(0, 0.3, 7)])
                if q is not None:
                    sols.append(q)
        if not sols:
            raise RuntimeError(f"no collision-free pose looking at marker {marker}")
        q_look = min(sols, key=lambda q: float(np.max(np.abs(q - self.arm.q))))
        self.run(self.plan(self.arm.q, q_look, f"to a viewpoint in front of marker {marker}", seed=2), f"look at {marker}")
        time.sleep(0.8)
        found = self.locate(marker, demo20.TOWER_MARKER_MM, self.T_fc_cor)
        if found is None:
            raise RuntimeError(f"marker {marker} was not seen")
        c_obs, n_obs, side, nframes = found
        delta = float((c_obs - face) @ d)
        print(f"marker {marker}: layer {block['layer']} slot {block['slot']}, live face {np.round(1000 * c_obs, 1).tolist()} mm, {1000 * delta:+.1f} mm along the push axis from the reconstruction ({nframes} frames, {side:.0f} px)")
        if not -0.015 < delta < 0.060:
            raise RuntimeError(f"marker {marker}: live reading {1000 * delta:.0f} mm from the reconstruction along the axis, not plausible")
        info = dict(face=face + d * delta, n=n, d=d, block=block, delta=delta, live_centre=c_obs, q_look=q_look)
        self.faces[marker] = info
        return info

    def plan_stroke(self, face_now, n, d, stroke, back=0.0):
        """IK at every millimetre of the straight line (rod level, along the block axis), starting ``back`` metres before the standoff:
        returns (quarter, joint samples) or None."""
        s_values = np.arange(-back, stroke + 1e-9, push19.STEP)
        best = None
        rng = np.random.default_rng(1)
        self._push_face, self._push_dir = np.asarray(face_now, float), np.asarray(d, float) / np.linalg.norm(d)
        for quarter, R, _roll in self.hand_options(d):
            if quarter in getattr(self, "avoid_quarters", set()):  # this hand roll hit the robot's self-collision reflex on this face
                continue
            if self.side or self.fingers:
                qs = self._side_stroke(face_now, n, s_values, R, rng)
                if qs is not None:
                    dist = float(np.max(np.abs(qs[0] - self.arm.q)))
                    if best is None or dist < best[0]:
                        best = (dist, quarter, qs)
                continue
            qs, q_prev, ok = [], None, True
            for k, s in enumerate(s_values):
                tip = face_now + n * (STANDOFF - s)
                p, Rc = self.cam_pose_for_tip(tip, R)
                if np.any(self.tip_cam):  # the real tip is offset from the nominal one by the hand-eye frame's tip_cam: put it where it should be
                    R_WF = R @ push19.R_FH.T
                    p, Rc = self.cam_pose_for_tip(tip - R_WF @ self.T_fc_raw[:3, :3] @ self.tip_cam, R)
                q = None
                if k == 0:  # IK seeds around where the arm is and around the fixed pose above the tool socket (the pose after a pick-up depends on the handle's angle)
                    anchors = [self.arm.q, np.array(self.pick["q_pre"])]
                    for seed in [*anchors, *[a + rng.normal(0, 0.4, 7) for a in anchors for _ in range(40)]]:
                        q = push19.precise_ik(self.world, p, Rc, seed)
                        if q is not None:
                            break
                else:
                    q = push19.precise_ik(self.world, p, Rc, q_prev)
                if q is None or (qs and np.max(np.abs(q - qs[-1])) > 0.02):
                    ok = False
                    break
                qs.append(q)
                q_prev = q
            if not ok:
                continue
            qs = np.array(qs)
            bad = next((i for i in range(0, len(qs), 4) if self.stroke_world.collisions(qs[i])), None)
            if bad is not None:
                continue
            dist = float(np.max(np.abs(qs[0] - self.arm.q)))
            if best is None or dist < best[0]:
                best = (dist, quarter, qs)
        return None if best is None else (best[1], best[2])

    def _side_stroke(self, face_now, n, s_values, R, rng, starts=6):
        """(2026-11-14) The side grasp's push line for one hand rotation: the hand pointing down has many arm branches and the first one an IK
        seed finds is often folded into the tower or runs into a joint limit along the line; up to ``starts`` different collision-free start
        poses are followed along the whole line. Returns the joint samples or None."""
        tips = [face_now + n * (STANDOFF - s) for s in s_values]
        p0, Rc0 = self.cam_pose_for_tip(tips[0], R)
        anchors = [self.arm.q, np.array(self.pick["q_pre"]), np.array([0, -0.3, 0, -2.0, 0, 1.8, 0.785])]
        tried = []
        for seed in [*anchors, *[a + rng.normal(0, 0.5, 7) for a in anchors for _ in range(30)]]:
            q0 = push19.precise_ik(self.world, p0, Rc0, seed)
            if q0 is None or self.stroke_world.collisions(q0) or any(np.max(np.abs(q0 - t)) < 0.05 for t in tried):
                continue
            tried.append(q0)
            qs, q_prev, ok = [q0], q0, True
            for tip in tips[1:]:
                p, Rc = self.cam_pose_for_tip(tip, R)
                q = push19.precise_ik(self.world, p, Rc, q_prev)
                if q is None or np.max(np.abs(q - q_prev)) > 0.02:
                    ok = False
                    break
                qs.append(q)
                q_prev = q
            if ok:
                qs = np.array(qs)
                if not any(self.stroke_world.collisions(qs[i]) for i in range(0, len(qs), 4)):
                    return qs
            if len(tried) >= starts:
                break
        return None

    def retreat_line_from_here(self, face_now, n, d, back_values=(0.10, 0.15, 0.20, 0.25, 0.30)):
        """Straight retreat away from the face, built by IK from the REAL joint angles (not from a re-planned stroke, which can differ from the one
        that was executed by 0.02 rad: 2026-10-29, block 19 stopped by the force limit). The mismatch between the real pose and the first IK
        solution is faded out over 50 mm. Returns the joint samples (every push19.STEP of tip travel) or None. Collisions are checked with the
        stroke world (target block removed); the end must also be clear of the padded tower boxes, so the free-space planner can take over."""
        q_now = self.arm.q.copy()
        # (2026-11-13, marker 51) first: straight back along the face normal from the REAL camera pose, orientation kept. It needs no assumption
        # about the rod tip; the version below rebuilds the line from a tip offset, and with a different offset (the run had re-planned with the
        # tip seen at the standoff) it was 0.85 rad off and refused, leaving the tool 30 mm in front of the face.
        p0, R0 = self.world.camera_pose(q_now)
        for back in back_values:
            qs, q_prev, ok = [q_now], q_now, True
            for s in np.arange(push19.STEP, back + 1e-9, push19.STEP):
                q = push19.precise_ik(self.world, p0 + n * s, R0, q_prev)
                if q is None or np.max(np.abs(q - q_prev)) > 0.02:
                    ok = False
                    break
                qs.append(q)
                q_prev = q
            if not ok:
                break
            qs = np.array(qs)
            if any(self.stroke_world.collisions(qs[i]) for i in range(0, len(qs), 4)):
                break
            if not self.world.collisions(qs[-1]):
                return qs
        best = None
        self._push_face, self._push_dir = np.asarray(face_now, float), np.asarray(d, float) / np.linalg.norm(d)
        for quarter, R, _roll in self.hand_options(d):
            for back in back_values:
                qs, q_prev, ok = [], q_now, True
                for s in np.arange(0.0, back + 1e-9, push19.STEP):
                    tip = face_now + n * (STANDOFF + s)
                    p, Rc = self.cam_pose_for_tip(tip, R)
                    if np.any(self.tip_cam):
                        R_WF = R @ push19.R_FH.T
                        p, Rc = self.cam_pose_for_tip(tip - R_WF @ self.T_fc_raw[:3, :3] @ self.tip_cam, R)
                    q = push19.precise_ik(self.world, p, Rc, q_prev)
                    if q is None or np.max(np.abs(q - q_prev)) > 0.02:
                        ok = False
                        break
                    qs.append(q)
                    q_prev = q
                if not ok:
                    break  # a longer retreat in this quarter fails at the same place
                qs = np.array(qs)
                offset = q_now - qs[0]
                fade = np.clip(1.0 - np.arange(len(qs)) * push19.STEP / 0.05, 0.0, 1.0)
                qs = qs + fade[:, None] * offset
                if np.max(np.abs(offset)) > 0.05 or any(self.stroke_world.collisions(qs[i]) for i in range(0, len(qs), 4)):
                    break
                if not self.world.collisions(qs[-1]):  # clear of the padded boxes
                    if best is None or len(qs) < len(best):
                        best = qs
                    break
        return best

    def run_line(self, spl, s_from, s_to, v, a, label):
        """Move along the straight line ``spl(s)`` from ``s_from`` to ``s_to`` (no contact: approach, retract, withdraw). A timing reflex
        (late control packets on the loaded machine) only stops the arm: resume from where it stands, 30 % slower each time, up to 4 times
        (operator, 2026-11-12: never fail a step and carry the tool back for that)."""
        for attempt in range(5):
            length = abs(s_to - s_from)
            if length < 2e-4:
                return
            sgn = 1.0 if s_to > s_from else -1.0
            s_t = s_from + sgn * push19.speed_profile(length, v, a)
            try:
                self.arm.run([], label, tower=True, force_limit=None, traj=Trajectory(spl(s_t), [0, len(s_t) - 1]), validate=False)
                return
            except RuntimeError as exc:
                transient = "reflex" in str(exc) and any(k in str(exc) for k in ("discontinuity", "communication_constraints"))
                if not (self.live and transient and attempt < 4):
                    raise
                time.sleep(1.5)
                q = np.array(self.arm.real_state()["q"])
                ss = np.linspace(min(s_from, s_to), max(s_from, s_to), max(2, int(length / 2e-4)))
                err = np.max(np.abs(spl(ss) - q), axis=1)
                k = int(np.argmin(err))
                if err[k] > 0.01:
                    raise RuntimeError(f"{label}: stopped by a timing reflex {err[k]:.3f} rad off the line: {exc}")
                s_from, v, a = float(ss[k]), v * 0.7, a * 0.7
                self.arm.q = spl(s_from)
                print(f"{label}: stopped by a timing reflex; resuming from {1000 * abs(s_from - s_to):.0f} mm before the end at "
                      f"{1000 * v:.0f} mm/s (attempt {attempt + 2})", flush=True)

    def stroke_world_for(self, block_scene_name: str):
        model = self.stroke_world.model
        if hasattr(self, "_disabled_geom"):
            model.geom_contype[self._disabled_geom] = self._disabled_type
        gid = model.geom(block_scene_name + "_geom").id
        self._disabled_geom, self._disabled_type = gid, int(model.geom_contype[gid])
        model.geom_contype[gid] = 0

    def measure_tip(self):
        """Where the rod tip is in the hand, from the wrist camera (the rod is rigid with the camera, so any pose will do): the tool
        stands in its socket with some play and is grasped as it leans, so the tip sits a few mm off its nominal place by different
        amounts each time. The stroke is planned with the tip where it really is."""
        self.tip_cam = np.zeros(3)
        self.tip_px0 = None
        if not self.live or self.side or self.fingers:  # side grasp / fingers: no rod where this reading looks
            return
        px = [rod_tip_pixel(*self.cam.read_rgbd()) for _ in range(8)]
        px = [p for p in px if p is not None]
        if len(px) < 4:
            print("rod tip not found in the image: planning with the nominal tip")
            return
        px = np.median(px, axis=0)
        # (operator, 2026-11-13) for information only: at the pick-up pose the reading is unreliable (it read 452 and 540 px for a rod at 503),
        # and it made three false refusals and a recovery that could not back out. The stroke is planned with the nominal tip; the only check
        # is the extreme-case one in front of the face (experiment()).
        print(f"rod tip pixel after the pick-up {px.tolist()} (information only; the stroke uses the nominal tip)", flush=True)

    def set_tip(self, px):
        """Plan with the rod tip seen at pixel ``px`` (compared with the nominal REF_TIP_PX)."""
        off = np.asarray(px, float) - REF_TIP_PX
        K = self.cam.K
        z = 0.256  # rod tip depth in the camera frame at the nominal grasp (m)
        self.tip_cam = np.array([off[0] * z / K[0, 0], off[1] * z / K[1, 1], 0.0])
        self.tip_px0 = np.asarray(px, float)

    # ---------------------------------------------------------------- measurement
    def capture(self, path: Path, frames: int = 12):
        """RGB-D frames from the current (standing) pose with the measured joints: the same-pose before/after measurement."""
        q = np.array(self.arm.real_state()["q"]) if self.live else self.arm.q.copy()
        colors, depths = [], []
        for _ in range(frames):
            c, dp = self.cam.read_rgbd()
            colors.append(c)
            depths.append(np.clip(np.nan_to_num(dp) * 1000, 0, 65535).astype(np.uint16))
        np.savez_compressed(path, color=np.array(colors), depth_mm=np.array(depths), q=q, K=self.cam.K, dist=self.cam.dist)

    # ---------------------------------------------------------------- one experiment
    def experiment(self, marker: int, push_mm: float, speed_mm_s: float, extract: bool = False, tip_retry: bool = True):
        """One straight stroke. ``extract``: the whole way out (the block is pushed out of the tower), first half of the block's travel at the
        slow speed, the second half three times faster (``fr_jenga.extraction.two_speed_profile``); no after-image, the block is gone."""
        info = self.faces[marker]
        face_now, n, d, block = info["face"], info["n"], info["d"], info["block"]
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out = self.runs_dir / f"{stamp}-m{marker}"
        out.mkdir(parents=True, exist_ok=True)
        self.stroke_world_for(block["scene_block"])
        # an extraction whose full overshoot does not plan (2026-11-11, marker 33: the probe had left the block 10 mm deeper, so the stroke ended
        # 10 mm further away) takes a shorter overshoot, 5 mm at a time, down to 5 mm past the far face; never back to the socket for it
        lv = extraction.SNAP_LEVELS[getattr(self, "snap_level", 0)]
        overshoots = [o for o in np.arange(lv["overshoot"], 0.0049, -0.005)] if extract else [None]
        planned, back = None, 0.0
        for ov in overshoots:
            stroke = (STANDOFF + extraction.BLOCK_LENGTH + ov) if extract else (STANDOFF + push_mm / 1000)
            for back in (0.10, 0.15, 0.20, 0.25, 0.30):  # the approach line: free-space planning ends this far in front of the standoff, outside the padded tower box
                planned = self.plan_stroke(face_now, n, d, stroke, back=back)
                if planned is not None and not self.world.collisions(planned[1][0]):  # the waypoint must be clear of the padded tower box
                    break
                planned = None
            if planned is not None:
                if extract and ov < lv["overshoot"] - 1e-6:
                    print(f"  the full overshoot ({1000 * lv['overshoot']:.0f} mm) does not plan: {1000 * ov:.0f} mm past the far face", flush=True)
                break
            if extract:
                print(f"  no straight stroke with {1000 * ov:.0f} mm of overshoot; trying a shorter one", flush=True)
        if planned is None:
            raise RuntimeError(f"marker {marker}: no collision-free straight stroke")
        quarter, qs_full = planned
        idx = int(round(back / push19.STEP))
        qs = qs_full[idx:]
        print(f"[{stamp}] marker {marker}: stroke {1000 * stroke:.0f} mm after a {1000 * back:.0f} mm approach line, hand roll {self.roll_of(quarter)} deg"
              + (" (side grasp)" if self.side else ""))
        self.run(self.plan(self.arm.q, qs_full[0], f"to the waypoint in front of marker {marker}", seed=6), "to the waypoint")
        spl_b = CubicSpline(np.arange(idx + 1) * push19.STEP, qs_full[:idx + 1], axis=0)
        self.run_line(spl_b, 0.0, idx * push19.STEP, 0.03, 0.1, "approach line")
        time.sleep(1.0)
        self.capture(out / "before.npz")
        before = np.load(out / "before.npz") if self.live else None
        tip_px = rod_tip_median(before["color"], before["depth_mm"] / 1000.0) if self.live and not self.side and not self.fingers else None  # side grasp / fingers: no rod in view  # all frames (2026-11-13: frame 6 alone read 40 px off)
        # (operator, 2026-11-13: "eliminate it or leave it only for extreme scenarios") the rod-tip check only catches a tool that really slipped
        # in the hand: more than TIP_PX_LIMIT (45 px, ~18 mm) from the nominal tip, median of the 12 standoff frames. No comparison with the
        # pick-up reading, no re-planning: the readings vary by ~10 px with the hand roll and the light, a few mm do not matter to a 10 mm probe
        # or a 60 mm push, and every refusal today (markers 51 x3) was a misreading of a correctly held rod.
        if tip_px is not None:
            print(f"  rod tip at pixel {tip_px.tolist()} (nominal {REF_TIP_PX.tolist()}, limit +-{TIP_PX_LIMIT:.0f})", flush=True)
        if tip_px is not None and np.max(np.abs(tip_px - REF_TIP_PX)) > TIP_PX_LIMIT:
            raise RuntimeError(f"the tool has turned in the hand: rod tip at pixel {tip_px.tolist()}, nominal {REF_TIP_PX.tolist()} +- {TIP_PX_LIMIT:.0f}; not pushing")
        s_nodes = np.arange(len(qs)) * push19.STEP
        spline = CubicSpline(s_nodes, qs, axis=0)
        v = speed_mm_s / 1000
        if extract:
            from fr_jenga.dual import FR3_QD_MAX

            # the snap as hard as the joints allow in this stroke's configuration: the acceleration first (that is the snap), then the top speed;
            # joint limits: 40 % of the speed limit, 6 rad/s^2 (FR3 hardware: 10 rad/s^2)
            found = None
            for sa in (1.0, 0.8, 0.65, 0.5, 0.4, 0.3, 0.25, 0.2):
                for sv in (1.0, 0.8, 0.65, 0.5, 0.4, 0.3):
                    s_t = extraction.two_speed_profile(s_nodes[-1], switch=STANDOFF + extraction.BLOCK_LENGTH / 2, v1=v, v2=sv * lv["v_fast"],
                                                       a2=sa * lv["a_fast"], a_brake=sa * lv["a_brake"])
                    q_t = spline(s_t)
                    ratio = float(np.max(np.abs(np.diff(q_t, axis=0)) / DT / FR3_QD_MAX))
                    accel = float(np.max(np.abs(np.diff(q_t, 2, axis=0)) / DT ** 2))
                    if ratio <= lv["qd_ratio"] and accel <= lv["qdd"]:
                        found = (sa, sv)
                        break
                if found:
                    break
            if not found:  # never stop here (the tool would go back for nothing): finish the stroke without the snap
                s_t = push19.speed_profile(s_nodes[-1], v, 0.01)
                q_t = spline(s_t)
                ratio = float(np.max(np.abs(np.diff(q_t, axis=0)) / DT / FR3_QD_MAX))
                accel = float(np.max(np.abs(np.diff(q_t, 2, axis=0)) / DT ** 2))
                print(f"  the snap is over the joint limits even at 20 % of its acceleration: the whole stroke at {v * 1000:.0f} mm/s", flush=True)
                found = (0.0, v / lv["v_fast"])
            sa, sv = found
            print(f"  extraction (snap level {getattr(self, 'snap_level', 0)}): {s_nodes[-1] * 1000:.0f} mm stroke, {v * 1000:.0f} mm/s until {1000 * (STANDOFF + extraction.BLOCK_LENGTH / 2):.0f} mm, then a snap at "
                  f"{sa * lv['a_fast']:.1f} m/s^2 up to {sv * lv['v_fast'] * 1000:.0f} mm/s, braking at {sa * lv['a_brake']:.1f} m/s^2; "
                  f"{len(s_t) * DT:.0f} s, peak joint speed {ratio:.2f} of the limit, peak joint acceleration {accel:.2f} rad/s^2", flush=True)
        else:  # probe: the same joint limits; over them, a step slower each time (never back to the socket for it: operator, 2026-11-11)
            from fr_jenga.dual import FR3_QD_MAX

            while True:
                s_t = push19.speed_profile(s_nodes[-1], v, 0.01)
                q_t = spline(s_t)
                ratio = float(np.max(np.abs(np.diff(q_t, axis=0)) / DT / FR3_QD_MAX))
                accel = float(np.max(np.abs(np.diff(q_t, 2, axis=0)) / DT ** 2))
                if (ratio <= 0.4 and accel <= 6.0) or v <= 0.001:
                    break
                v *= 0.7
                print(f"  stroke over the joint limits (speed {ratio:.2f} of the limit, acceleration {accel:.1f} rad/s^2): {1000 * v:.1f} mm/s", flush=True)
        traj = Trajectory(spline(s_t), [0, len(s_t) - 1])
        log = []
        t0 = time.perf_counter()

        def tick(q, err):
            if self.live:  # the worker publishes measured joints and the force estimate in shared memory (1 kHz); real_state() would block
                sh = self.arm.shared
                log.append([time.perf_counter() - t0, *[float(x) for x in sh[8:15]], err, *[float(x) for x in sh[15:21]], int(sh[21])])

        try:
            res = self.arm.run([], "push", tower=True, on_tick=tick, force_limit=FORCE_LIMIT, traj=traj, validate=False)
            status = "ok"
        except RuntimeError as exc:
            res, status = {}, f"aborted: {exc}"
            print("  ", status)
        with open(out / "push.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", *[f"q{i}" for i in range(1, 8)], "tracking_err", "Fx", "Fy", "Fz", "Mx", "My", "Mz", "F_src"])  # F_src 1: wrench from joint torques
            w.writerows(log)
        # (2026-11-16, marker 17) a live wrench is never exactly zero: all zeros is a dead sensor reading, not a probe that missed the block. The
        # rod still backs out as usual; the meta flag tells the loop to stop instead of updating the model from a zero reading.
        force_dead = bool(self.live and log and not any(any(r[9:15]) for r in log))
        if force_dead:
            print("   FORCE ESTIMATE DEAD: every wrench sample is exactly zero", flush=True)
        meta = dict(tip_px=None if tip_px is None else tip_px.tolist(), tip_cam_mm=(1000 * self.tip_cam).tolist(), marker=marker, block=block["scene_block"], layer=block["layer"], slot=block["slot"], push_mm=push_mm, speed_mm_s=speed_mm_s, extract=extract,
                    stroke_mm=1000 * stroke, face_now=face_now.tolist(), d=d.tolist(), hand_roll_deg=self.roll_of(quarter), status=status, force_dead=force_dead, force_source=("computed from joint torques" if log and log[-1][-1] else "robot") if log else None,
                    max_tracking_error_rad=res.get("max_tracking_error_rad"), max_force_deviation_N=res.get("max_force_deviation_N"),
                    state_file=str(self.args.state), time=stamp)
        if self.side:  # the replay and the analysis put the rod tip where this grasp holds it (fr_jenga.calibration.read_push_log)
            meta.update(tool_grip="side", tool_tip_in_hand=[float(x) for x in self.world.tool_tip_in_hand])
        elif self.fingers:  # the finger's pushing patch is the contact point
            R_used = dict((k, Rk) for k, Rk, _ in self.hand_options(d))[quarter]
            meta.update(tool_grip="fingers", tool_tip_in_hand=[float(x) for x in self.finger_point(R_used, plan=False)])
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        # back out along the same line
        if status == "ok":
            self.run_line(spline, s_nodes[-1], 0.0, 0.03, 0.1, "retract")
            time.sleep(1.0)
            if not extract:
                self.capture(out / "after.npz")  # back at the standoff pose of "before": the hand-eye error cancels in the difference
            self.run_line(spl_b, idx * push19.STEP, 0.0, 0.03, 0.1, "withdraw")
        elif self.live and "self_collision_avoidance_violation" in status:
            # (2026-11-13, marker 51, 40 % push at hand roll 0: the arm folded with the shoulder up, q2 -0.42) the robot's own self-collision
            # model stopped the push; our planner does not have that model. Not the block's fault: back the rod out along this very stroke and
            # the approach line, then push again with another hand roll (each roll at most once per face)
            time.sleep(1.0)
            q_real = np.array(self.arm.real_state()["q"])
            ss = np.arange(0.0, s_nodes[-1] + 1e-9, 0.0002)
            err = np.max(np.abs(spline(ss) - q_real), axis=1)
            k = int(np.argmin(err))
            if err[k] > 0.01:
                raise RuntimeError(status + f" (and the arm is {err[k]:.3f} rad off the stroke: not backing out here)")
            self.arm.q = spline(ss[k])
            print(f"  self-collision reflex at hand roll {self.roll_of(quarter)} deg, {1000 * ss[k]:.0f} mm along the stroke: backing out and pushing "
                  "again with another hand roll", flush=True)
            self.run_line(spline, float(ss[k]), 0.0, 0.03, 0.1, "back out after the self-collision reflex")
            self.run_line(spl_b, idx * push19.STEP, 0.0, 0.03, 0.1, "withdraw")
            self.avoid_quarters = getattr(self, "avoid_quarters", set()) | {quarter}
            return self.experiment(marker, push_mm, speed_mm_s, extract=extract)
        else:
            raise RuntimeError(status)
        print(f"  done: peak force deviation {res.get('max_force_deviation_N', 0):.1f} N, tracking {res.get('max_tracking_error_rad', 0):.4f} rad -> {out}")
        return out

    def sequence(self, experiments):
        if not getattr(self.args, "tool_in_hand", False):
            self.arm_open()
        for marker, _, _ in experiments:
            if marker not in self.faces:
                if self.args.look:
                    self.look(marker)
                else:  # the reconstruction is fresh (0.1 mm) and the before/after images measure what happens: skip the extra swing round the tower
                    face, n, d, block = self.face_of(marker)
                    self.faces[marker] = dict(face=face, n=n, d=d, block=block, delta=0.0)
        if getattr(self.args, "tool_in_hand", False):
            self.take_over_held_tool(experiments[0][0])
        else:
            self.step2_tool()
        self.measure_tip()
        for marker, push_mm, speed in experiments:
            self.experiment(marker, push_mm, speed, extract=getattr(self.args, "extract", None) == marker)
        self.step4_return()


    def take_over_held_tool(self, marker: int):
        """The tool is already in the hand (a run stopped with it, e.g. in front of a face): no pick-up. If the arm stands inside the padded tower
        zone, back the rod straight out from the real pose first (the free-space planner cannot start in there)."""
        width = self.arm.real_state()["gripper_width"] if self.live else 0.032
        if width is not None and width > 0.050:
            raise RuntimeError(f"--tool-in-hand, but the fingers are open ({1000 * width:.0f} mm)")
        self.holding = True
        self.world.set_gripper(0.032)
        self.world.set_tool_state("held")
        if self.world.collisions(self.arm.q):
            if self.args.tip_cam_mm:  # the tip offset the stopped run planned its stroke with: the retreat line then matches the pose exactly
                self.tip_cam = np.array([*[float(v) / 1000 for v in self.args.tip_cam_mm.split(",")], 0.0])
            face, n, d, block = self.face_of(marker)
            self.stroke_world_for(block["scene_block"])
            qs_back = self.retreat_line_from_here(face, n, d)
            if qs_back is None:
                raise RuntimeError("the arm is inside the padded tower zone and no straight retreat was found from the real pose")
            spl_b = CubicSpline(np.arange(len(qs_back)) * push19.STEP, qs_back, axis=0)
            length = (len(qs_back) - 1) * push19.STEP
            print(f"tool in the hand inside the padded zone: backing out {1000 * length:.0f} mm along a straight line from the real pose", flush=True)
            s_out = push19.speed_profile(length, 0.01, 0.05)
            self.arm.run([], "back out", tower=True, force_limit=None, traj=Trajectory(spl_b(s_out), [0, len(s_out) - 1]), validate=False)
        print("tool in the hand: no pick-up", flush=True)

    def probe_then_extract(self, marker: int, probe_mm: float, speed: float, decision_dir: Path, wait_s: float = 900.0):
        """Probe, then keep the tool while the driver decides: after the probe (the arm back at the start of the approach line, outside the
        padded tower box) write ``probe_done.json`` and wait for ``decision.json`` ({"go": true/false}); on go, extract the same block along the
        same line, otherwise (or without an answer within ``wait_s``) put the tool back. Saves a put-back and a pick-up per extraction."""
        decision_dir = Path(decision_dir)
        decision_dir.mkdir(parents=True, exist_ok=True)
        (decision_dir / "decision.json").unlink(missing_ok=True)
        self.arm_open()
        face, n, d, block = self.face_of(marker)
        self.faces[marker] = dict(face=face, n=n, d=d, block=block, delta=0.0)
        self.step2_tool()
        self.measure_tip()
        run = self.experiment(marker, probe_mm, speed)
        (decision_dir / "probe_done.json").write_text(json.dumps(dict(run=str(run), time=time.strftime("%H:%M:%S"))))
        print(f"probe done -> {run}; holding the tool and waiting for the decision", flush=True)
        t0 = time.time()
        go = False
        while time.time() - t0 < wait_s:
            f = decision_dir / "decision.json"
            if f.exists():
                go = bool(json.loads(f.read_text()).get("go"))
                break
            time.sleep(1.0)
        else:
            print("no decision arrived: putting the tool back", flush=True)
        print(f"decision: {'EXTRACT' if go else 'do not extract'}", flush=True)
        if (decision_dir / "level.json").exists():  # the driver found the block stuck after the probe update: a harder snap
            self.snap_level = int(json.loads((decision_dir / "level.json").read_text())["level"])
            print(f"snap level {self.snap_level}", flush=True)
        if go:  # the same face reading as the probe: the extraction stroke runs along the probe's line, to the full length
            self.experiment(marker, 0.0, speed, extract=True)
        self.step4_return()
        if go:
            print("EXTRACTION DONE", flush=True)


def parse_experiments(text):
    out = []
    for item in text.split(","):
        marker, push, speed = item.split(":")
        out.append((int(marker), float(push), float(speed)))
        if not 0 < float(push) <= 25:
            sys.exit("pushes are limited to 25 mm")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--state", default=str(ROOT / "results" / "scan-data-3" / "reconstruction" / "tower_state.json"))
    parser.add_argument("--experiments", help="marker:push_mm:speed_mm_s,...")
    parser.add_argument("--look", action="store_true", help="re-localise each target live before picking the tool up (extra arm motion)")
    parser.add_argument("--return-tool", action="store_true", help="the tool is in the hand (after an aborted run): put it back in its socket and stop")
    parser.add_argument("--check-tool", action="store_true", help="look at marker 200 from above the socket and exit 0 only if the tool stands in its socket where it was saved")
    parser.add_argument("--retreat-log", help="push.csv of an aborted push: the hand is at the last logged pose; back out along the logged joint path in reverse (exactly the motion that was just executed), then stop")
    parser.add_argument("--retreat", help="marker:push_mm of a push that was aborted with the rod in the tower: back the rod out along the same planned stroke, then put the tool back")
    parser.add_argument("--probe-extract", help="MARKER:PROBE_MM:SPEED: probe, hold the tool while the driver decides (files in --decision-dir), then extract or put the tool back")
    parser.add_argument("--decision-dir")
    parser.add_argument("--tip-cam-mm", help="with --retreat: the rod-tip offset the aborted run planned with ('x,y' mm, printed as 'rod tip pixel ...: X mm / Y mm off'), so the stroke is re-planned exactly as it was")
    parser.add_argument("--go-pre", action="store_true", help="carry the empty hand from where it is (e.g. a scan viewpoint inside the padded zone) to above the tool socket, planning without the padding, and stop")
    parser.add_argument("--plan-only", action="store_true", help="report which marker faces admit a straight stroke (twin only)")
    parser.add_argument("--stroke-mm", type=float, default=20.0, help="with --plan-only: the stroke past the face to plan (an extraction needs %.0f)" % (1000 * (extraction.BLOCK_LENGTH + extraction.OVERSHOOT)))
    parser.add_argument("--front-only", action="store_true", help="with --plan-only: only the faces the extraction loop can choose (front faces of layers 3-16)")
    parser.add_argument("--extract", type=int, help="marker: push that block all the way out of the tower (slow, then three times faster); the speed is the slow speed of --experiments MARKER:0:SPEED")
    parser.add_argument("--tool-in-hand", action="store_true", help="with --extract: the tool is already held (a run stopped with it): no pick-up; backs out of the padded tower zone first if needed")
    parser.add_argument("--snap-level", type=int, default=0, help="extraction snap level (fr_jenga.extraction.SNAP_LEVELS): more overshoot, speed, acceleration and joint caps for a block that would stay in the tower")
    parser.add_argument("--tower-pad", type=float, help="padding (m) of the tower keep-out box for this run (default %.2f); recovery after a "
                        "two-step run (franka/23_two_step.py, 0.05) must use the padding that run planned with, else its approach start lies "
                        "inside the box and nothing plans (2026-11-13, marker 51)" % Calibrator.TOWER_PAD)
    parser.add_argument("--grip-test", action="store_true", help="pick the tool up with --tool-grip and put it straight back (first test of a grasp)")
    parser.add_argument("--tool-grip", choices=["axial", "side", "fingers"], default="axial",
                        help="how the tool is (to be) held: axial = rod along the fingers (the usual grasp); side = handle gripped from its side, "
                             "rod along the hand's x axis (2026-11-14); fingers = no tool, the closed fingers push an outer-slot block from its open side "
                             "(2026-11-16). Recovery after such a run must say the same.")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.tower_pad is not None:
        Calibrator.TOWER_PAD = args.tower_pad
    if args.plan_only:
        args.dry_run = True
    if not args.ip and not args.dry_run:
        parser.error("give --ip or --dry-run")
    args.dry_run = args.dry_run or not args.ip
    if args.go_pre:
        Calibrator.TOWER_PAD = 0.0  # the arm may be standing inside the padded zone: plan this one move with the model's own clearance
    cal = Calibrator(args)
    cal.snap_level = args.snap_level
    try:
        if args.plan_only:
            ok = []
            for marker in range(108):
                if str(marker // 2) not in cal.state["blocks"]:
                    continue
                face, n, d, block = cal.face_of(marker)
                if args.front_only and (extraction.front_marker(cal.state["blocks"][str(marker // 2)]) != marker or not 3 <= block["layer"] <= 16):
                    continue
                cal.stroke_world_for(block["scene_block"])
                cal.arm.q = np.array(cal.pick["q_pre"])
                found = None
                for back in (0.10, 0.15, 0.20, 0.25, 0.30):  # exactly as experiment(): an approach line whose start is clear of the padded tower box
                    found = cal.plan_stroke(face, n, d, STANDOFF + args.stroke_mm / 1000, back=back)
                    if found is not None and not cal.world.collisions(found[1][0]):
                        break
                    found = None
                print(f"marker {marker:3d} layer {block['layer']:2d} slot {block['slot']} normal ({n[0]:+.2f},{n[1]:+.2f}): {'pushable' if found else 'no stroke'}", flush=True)
                if found:
                    ok.append(marker)
            print("pushable:", ok)
            return
        if args.go_pre:
            cal.arm_open()
            try:
                path = cal.plan(cal.arm.q, np.array(cal.pick["q_pre"]), "to above the tool socket", seed=8)
            except RuntimeError as exc:
                # A scan leg stopped by a reflex can leave the arm a fraction of a millimetre inside the clearance of the tool stand (2026-10-29: 24.7
                # against 25 mm): the start pose is then invalid for the planner. Retry this one empty-hand move with a smaller clearance.
                print(f"{exc}\nretrying with a clearance of 12 mm", flush=True)
                object.__setattr__(cal.world.config.planning, "clearance", 0.012)
                for gid in cal.world.robot_geoms:
                    cal.world.model.geom_margin[gid] = 0.012
                path = cal.plan(cal.arm.q, np.array(cal.pick["q_pre"]), "to above the tool socket (small clearance)", seed=8)
            cal.run(path, "go above the tool socket")
            return
        if args.grip_test:  # (2026-11-14) the first real test of a grasp: pick the tool up, hold it over the socket, put it back
            cal.arm_open()
            cal.step2_tool()
            print(f"GRIP TEST: the tool is in the hand ({cal.tool_grip} grasp); putting it back", flush=True)
            time.sleep(2.0)
            cal.step4_return()
            print("GRIP TEST DONE: the tool is back in its socket", flush=True)
            return
        if args.check_tool:
            cal.arm_open()
            cal.run(cal.plan(cal.arm.q, cal.q_top, "to a viewpoint above the tool", seed=4), "above the tool")
            cal.hold(0.8)
            found = cal.locate(200, demo20.TOOL_MARKER_MM, cal.T_fc_raw)
            ref = np.array(json.loads((ROOT / "results" / "tool-view" / "socket_marker_reference.json").read_text())["marker_center_m"])
            if found is None:
                print("TOOL NOT SEEN")
                sys.exit(3)
            off = 1000 * (found[0] - ref)
            ok = np.linalg.norm(off[:2]) <= cal.SOCKET_XY_TOL and abs(off[2]) <= cal.SOCKET_Z_TOL
            print(f"marker 200 is {np.round(off, 1).tolist()} mm from the saved placement: {'TOOL IN SOCKET' if ok else 'TOOL NOT IN SOCKET'}")
            sys.exit(0 if ok else 3)
        if args.retreat_log:
            rows = np.genfromtxt(args.retreat_log, delimiter=",", names=True)
            q = np.column_stack([rows[f"q{i}"] for i in range(1, 8)])
            q = q[np.r_[True, np.max(np.abs(np.diff(q, axis=0)), axis=1) > 1e-5]]  # drop the samples where the hand stood still
            off = float(np.max(np.abs(q[-1] - cal.arm.q)))
            if off > 0.01:
                print(f"the robot is {off:.4f} rad away from the last logged pose: not moving")
                sys.exit(4)
            pts = np.array([cal.ee_point(v) for v in q])
            s_path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
            spl = CubicSpline(s_path, q, axis=0)
            print(f"backing out along the logged path: {1000 * s_path[-1]:.1f} mm of hand travel, {len(q)} samples, robot {off:.4f} rad from the last one", flush=True)
            s_out = push19.speed_profile(s_path[-1], 0.01, 0.05)
            cal.arm.run([], "retreat along the log", tower=True, force_limit=None, traj=Trajectory(spl(s_path[-1] - s_out), [0, len(s_out) - 1]), validate=False)
            return
        if args.retreat:
            marker, push_mm = args.retreat.split(":")
            marker, push_mm = int(marker), float(push_mm)
            if args.tip_cam_mm:
                cal.tip_cam = np.array([*[float(v) / 1000 for v in args.tip_cam_mm.split(",")], 0.0])
            face, n, d, block = cal.face_of(marker)
            cal.stroke_world_for(block["scene_block"])
            q_now = cal.arm.q.copy()
            best = None
            for seed_q in (q_now, np.array(cal.pick["q_pre"])):  # the stroke is planned from an IK seed: try the seeds the original run could have had
                cal.arm.q = seed_q
                for back in (0.10, 0.15, 0.20, 0.25, 0.30):
                    planned = cal.plan_stroke(face, n, d, STANDOFF + push_mm / 1000, back=back)
                    if planned is None or cal.world.collisions(planned[1][0]):  # as in experiment(): the approach line must start clear of the padded tower box
                        continue
                    qs_full = planned[1]
                    spl = CubicSpline(np.arange(len(qs_full)) * push19.STEP, qs_full, axis=0)
                    ss = np.arange(0.0, (len(qs_full) - 1) * push19.STEP + 1e-9, 0.0002)
                    err = np.max(np.abs(spl(ss) - q_now), axis=1)
                    k = int(np.argmin(err))
                    if best is None or err[k] < best[0]:
                        best = (float(err[k]), ss[k], spl, back)
                    if err[k] < 0.01:
                        break
                if best is not None and best[0] < 0.01:
                    break
            cal.arm.q = q_now
            if best is None or best[0] > 0.01:
                print(f"the robot is not on the planned stroke line (closest {None if best is None else round(best[0], 4)} rad): retreating along a line built from the real pose")
                qs_back = cal.retreat_line_from_here(face, n, d)
                if qs_back is None:
                    print("no straight retreat found from the real pose: not moving")
                    sys.exit(4)
                spl_b = CubicSpline(np.arange(len(qs_back)) * push19.STEP, qs_back, axis=0)
                length = (len(qs_back) - 1) * push19.STEP
                print(f"backing out {1000 * length:.0f} mm along a straight line from the real pose", flush=True)
                s_out = push19.speed_profile(length, 0.01, 0.05)
                cal.arm.run([], "retreat", tower=True, force_limit=None, traj=Trajectory(spl_b(s_out), [0, len(s_out) - 1]), validate=False)
                cal.holding = not cal.fingers
                cal.world.set_gripper(cal.pushing_gripper())
                cal.world.set_tool_state(cal.pushing_tool_state())
                cal.step4_return()
                return
            err, s_here, spl, back = best
            print(f"on the stroke line at {1000 * s_here:.1f} mm from the approach start ({err:.4f} rad off): backing out")
            s_out = push19.speed_profile(s_here, 0.01, 0.05)
            cal.arm.run([], "retreat", tower=True, force_limit=None, traj=Trajectory(spl(s_here - s_out), [0, len(s_out) - 1]), validate=False)
            cal.holding = not cal.fingers
            cal.world.set_gripper(cal.pushing_gripper())
            cal.world.set_tool_state(cal.pushing_tool_state())
            cal.step4_return()
            return
        if args.return_tool:
            width = cal.arm.real_state()["gripper_width"] if cal.live else 0.032
            if width is not None and width > 0.050 and not cal.fingers:
                print(f"the fingers are open ({1000 * width:.0f} mm): the hand holds no tool, nothing to put back")
                return
            cal.holding = not cal.fingers
            cal.world.set_gripper(cal.pushing_gripper())
            cal.world.set_tool_state(cal.pushing_tool_state())
            cal.step4_return()
            return
        if args.probe_extract:
            marker, probe_mm, speed = args.probe_extract.split(":")
            cal.probe_then_extract(int(marker), float(probe_mm), float(speed), Path(args.decision_dir))
            return
        cal.sequence(parse_experiments(args.experiments) if args.experiments else [(args.extract, 0.0, 4.0)])
    finally:
        cal.finish()


if __name__ == "__main__":
    main()
