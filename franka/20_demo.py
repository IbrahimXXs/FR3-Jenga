"""One-take demo: find marker 91, find the tool, pick it up, push block 45 (ID 91) all the way out, put the tool back.

    python franka/20_demo.py --dry-run                 # the twin only (the "camera" is the simulated wrist camera)
    python franka/20_demo.py --ip 172.16.0.2           # the real robot and camera, the twin mirrors it

One video (results/demo-<time>/demo.mp4, 1920x1080): the simulation (third person, with the planner's search tree and chosen
path drawn), the real wrist-camera feed with live marker detection, the simulated wrist camera, and what the robot knows or
does at each step. Nothing is reconstructed here: the tower is the stored reconstruction, and the target block is re-localised
live from marker 91 (the block was pushed 25 mm earlier; the live reading says so).

Steps: (1) look at marker 91 and localise the block, (2) look at marker 200, plan, pick the tool up, (3) plan to the face and
push the block straight out, fast (the real push-out is irreversible: the block falls to the table), (4) carry the tool back and
seat it in its socket. Safety as in 11-19: paths are checked against the tower, table and obstacles, force-limited pushes,
tracking-error abort; keep the user stop in your hand.
"""

import argparse
import json
import math
import subprocess
import sys
import textwrap
import threading
import time
from dataclasses import replace
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "camera"))
sys.path.insert(0, str(ROOT / "scripts"))

import importlib.util

from fr_jenga.dual import DT, DualArm, Trajectory
from fr_jenga.planner import plan_path_ompl
from fr_jenga.reconstruct_sim import flange_T_base
from fr_jenga.survey import SurveyConfig, SurveyWorld
from fr_jenga.toolgrasp import camera_target_for_tcp, load_scene, obstacle_boxes
from plan_tool_pick import build_world

_spec = importlib.util.spec_from_file_location("push19", ROOT / "franka" / "19_push_tool.py")
push19 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(push19)

IP = "172.16.0.2"
W, H = 1920, 1080
WHITE, GREEN, CYAN, AMBER, RED, GREY = (240, 240, 240), (80, 220, 80), (255, 220, 60), (60, 180, 255), (70, 70, 255), (45, 45, 45)
TOWER_MARKER_MM = 19.04
TOOL_MARKER_MM = 28.59
SEAT_TCP_Z = 0.2189  # lower the tool to here at most (the pick-up pose is 0.2194); it may stop earlier on the socket floor (0.2245 on 2026-10-20)
PUSH_SPEED = 0.050  # m/s, fast: a slow push might drag the block above while the block comes out
PUSH_ACCEL = 0.20


def label(img, text, org, color=WHITE, scale=0.8, thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


class LiveCamera:
    """The D405 read continuously in its own thread: planning, rendering and encoding in the main thread can pause for seconds,
    and a camera nobody is reading goes stale, times out and gets restarted (which can drop the USB link to USB 2)."""

    # 2026-11-11 (operator): a camera that drops out must not end the run or send the tool back; wait for the operator to re-plug it and go on
    # from the same step. The stream is only reopened after the camera has gone off the bus and come back (a re-plug or a hub re-enumeration),
    # or after REOPEN_AFTER_S without frames: restarting a stream that merely stalls once crashed the USB controller (see camera/hardware.py).
    REOPEN_AFTER_S = 120.0

    def __init__(self):
        self.cam = self._open("at start-up")
        self.K, self.dist = self.cam.K, self.cam.dist
        self.lock = threading.Lock()
        self.color = self.depth = None
        self.seq = 0
        self.stamp = time.perf_counter()
        self.errors = 0
        self.reopens = 0
        self.stop = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        while self.color is None:  # the loop reopens the camera itself when it delivers nothing
            time.sleep(0.02)

    @staticmethod
    def _open(when):
        """A D405 stream, waiting as long as it takes (the operator re-plugs the camera); prints what to do every 30 s."""
        from hardware import D405

        t0, last = time.perf_counter(), -1e9
        while True:
            try:
                return D405(depth=True, fps=15)  # half the USB load of 30 fps; the views are static
            except BaseException as exc:  # D405 sys.exit()s when the camera is missing or offers no 1280x720 colour (USB 2)
                if isinstance(exc, KeyboardInterrupt):
                    raise
                if time.perf_counter() - last > 30:
                    print(f"CAMERA LOST ({when}): {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}; waiting for it "
                          f"({time.perf_counter() - t0:.0f} s so far): re-plug it, lsusb -t must show 5000M", flush=True)
                    last = time.perf_counter()
                time.sleep(3.0)

    @staticmethod
    def _on_bus():
        try:
            import pyrealsense2 as rs

            return len(rs.context().query_devices()) > 0
        except Exception:
            return False

    def _loop(self):
        lost_at, gone, told = None, False, False
        while not self.stop:
            try:
                color, depth = self.cam.read_rgbd()
                with self.lock:
                    self.color, self.depth, self.seq, self.stamp = color, depth, self.seq + 1, time.perf_counter()
                if lost_at is not None:
                    print(f"camera back after {time.perf_counter() - lost_at:.0f} s: carrying on", flush=True)
                lost_at, gone, told = None, False, False
            except Exception:
                self.errors += 1
                now = time.perf_counter()
                lost_at = lost_at or now
                if now - lost_at > 6 and not told:
                    print("CAMERA LOST: no frame for 6 s; holding still and waiting for it: re-plug it (lsusb -t must show 5000M)", flush=True)
                    told = True
                if now - lost_at > 6:
                    gone = gone or not self._on_bus()
                    if (gone and self._on_bus()) or now - lost_at > self.REOPEN_AFTER_S:  # re-plugged (or long dead): open it again
                        try:
                            self.cam.close()
                        except Exception:
                            pass
                        self.cam = self._open("reopening")
                        self.K, self.dist = self.cam.K, self.cam.dist
                        self.reopens += 1
                        lost_at, gone = time.perf_counter(), False
                        continue
                time.sleep(0.5)  # no stream restart or hardware reset on a stall: that crashed the USB controller (see camera/hardware.py)

    def age(self):
        return time.perf_counter() - self.stamp

    def read_latest(self):
        with self.lock:
            color = self.color.copy()
        if self.age() > 2.0:
            cv2.putText(color, "camera link lost", (400, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        return color

    def read_rgbd(self):
        """The next new colour+depth pair, so repeated calls are independent frames. Never hands back an old frame as a new one (positions are
        computed with the robot's current joints): when the camera drops out, waits until it is back (the arm holds still meanwhile)."""
        seq = self.seq
        while self.seq == seq:
            time.sleep(0.005)
        with self.lock:
            return self.color.copy(), self.depth.copy()

    def close(self):
        self.stop = True
        self.thread.join(2)
        try:
            self.cam.close()
        except Exception:
            pass


class SimRGBD:
    """Stand-in for the D405 in a dry run: the simulated wrist camera with its depth."""

    def __init__(self, demo):
        self.demo = demo
        self.K = demo.world.config.camera.matrix.copy()
        self.K[0, 0] *= 0.75  # the stand-in renders at 960 x 540, three quarters of the 1280 x 720 the intrinsics are for
        self.K[1, 1] *= 0.75
        self.K[0, 2], self.K[1, 2] = 480.0, 270.0
        self.dist = np.zeros(5)

    def read_rgbd(self):
        d = self.demo
        mujoco.mj_forward(d.world.model, d.world.data)
        d.r_sim_cam.update_scene(d.world.data, camera="wrist_cam")
        color = cv2.cvtColor(d.r_sim_cam.render(), cv2.COLOR_RGB2BGR)
        d.r_sim_depth.update_scene(d.world.data, camera="wrist_cam")
        d.r_sim_depth.enable_depth_rendering()
        depth = d.r_sim_depth.render().copy()
        d.r_sim_depth.disable_depth_rendering()
        return color, depth

    def read_latest(self):
        return self.read_rgbd()[0]


class Demo:
    SOCKET_XY_TOL, SOCKET_Z_TOL = 8.0, 8.0  # mm; marker 200 must read this close to the saved placement (results/tool-view/socket_marker_reference.json)
    GRASP_TCP_Z = 0.2241  # m; where the pads close on the handle (the live readings of 2026-10-27 gave 223.8-224.7); a seated tool stops the hand at ~224.5
    HANDLE_WIDTH = (0.027, 0.037)  # m; the closed fingers on the square handle (about 32 mm)
    GRASP_JOINT_TOL = 0.15
    GRASP_FORCE = 20.0  # N; the calibration pushes load the rod with up to 13 N at its tip (2.6 Nm on the handle), see Calibrator
    def __init__(self, args):
        self.args = args
        self.live = not args.dry_run
        self.out = Path(args.output or ROOT / "results" / f"demo-{time.strftime('%Y%m%d-%H%M%S')}")
        self.out.mkdir(parents=True, exist_ok=True)
        base = SurveyConfig.from_dict(json.loads((ROOT / "configs" / "survey-real.json").read_text()))
        self.state = json.loads(Path(getattr(args, "state", None) or ROOT / "results" / "scan-data-2" / "reconstruction" / "tower_state.json").read_text())
        meta = json.loads((ROOT / "results" / "tool-view" / "tool_scene.json").read_text())
        self.D = np.array(json.loads((ROOT / "camera" / "calibration" / "reconstruction_globals.json").read_text())["globals"]["hand_eye_matrix"])
        he = json.loads((ROOT / "camera" / "calibration" / "handeye.json").read_text())
        self.T_fc_raw = np.array(he["T_flange_cam"])
        self.T_fc_cor = self.T_fc_raw @ self.D
        scene = load_scene(ROOT / "results" / "tool-view" / "scene_top.npz", self.D, meta["marker_mm"])
        scene.top_center = np.array(meta["top_center_base_m"])
        boxes, _ = obstacle_boxes(scene, tower_xy=self.state["tower"]["center_base_xy_m"])
        hand = replace(base.hand, tool=True, gripper_width=0.080)  # the demo opens the fingers fully first; the executor needs the model at least as wide as the real hand
        # (2026-11-14) the tool gripped from its side (rod along the hand's x axis): every planning world carries the tool that way
        self.tool_grip = getattr(args, "tool_grip", None) or "axial"
        if self.tool_grip == "side":
            hand = replace(hand, tool_axis=(1.0, 0.0, 0.0))
        # the nominal tower with the stickers arranged so that ID 91 is on the block where the real one is
        self.marker_ids = self.marker_assignment(base)
        self.world, _ = build_world(base, self.state, [*boxes, *self.extra_keepout()], 0.025, hand=hand, marker_ids=self.marker_ids)
        model = self.world.model
        model.vis.global_.offwidth, model.vis.global_.offheight = 1920, 1080
        self.pick = json.loads((ROOT / "results" / "tool-view" / "pickup_pose_socket.json").read_text())
        self.q_top = np.array([0.232, -0.52, 0.522, -2.155, 0.254, 1.674, 0.676])  # camera 50 cm above the tool, looking down
        view = ROOT / "results" / "tool-view" / "tool_view_pose.json"
        if view.exists():  # the viewpoint the operator guided the camera to over the tool's current place (franka/22_tool_placement.py)
            self.q_top = np.array(json.loads(view.read_text())["q"])
        self.face, self.n, self.block = push19.face_geometry(self.state, 91)
        self.d = -self.n
        self.base_pos = np.asarray(self.world.config.scene.robot_base_position)
        # real or simulated robot
        self.arm = DualArm(self.world, ip=IP if self.live else None, viewer=False, speed=0.1)
        if not self.live:
            self.arm.q = np.array(self.pick["q_pre"])
            self.world.set_q(self.arm.q)
        self.world.set_tool_state("standing")
        for gid in range(model.ngeom):
            nm = model.geom(gid).name
            if nm in ("tool_rod_vis", "tool_cube_vis", "fh_tool_rod_visual", "fh_tool_cube_visual"):
                model.geom_rgba[gid, :3] = (0.2, 0.9, 1.0)
        self.fk_data = mujoco.MjData(model)
        for gid in range(model.ngeom):  # the obstacle boxes are collision geometry, not scenery
            if model.geom(gid).name.startswith("keep_out"):
                model.geom_rgba[gid, 3] = 0.0
        # a second model for validating the push stroke: 3 mm clearance, the target block removed, the tool in the hand
        fingers = self.tool_grip == "fingers"  # (2026-11-16) the push with the closed fingers: no tool in the hand
        self.stroke_world, _ = build_world(base, self.state, boxes, 0.003, hand=replace(hand, gripper_width=0.0 if fingers else 0.032),
                                           marker_ids=self.marker_ids)
        self.stroke_world.set_tool_state("standing" if fingers else "held")
        gid = self.stroke_world.model.geom(self.state["blocks"]["45"]["scene_block"] + "_geom").id
        self.stroke_world.model.geom_contype[gid] = 0
        # renderers (the main process owns all GL contexts)
        self.no_video = getattr(args, "no_video", False)  # used by the calibration runner: no renderers, no recording
        if not self.no_video:
            self.r3p = mujoco.Renderer(model, 720, 1280, max_geom=6000)
        if not self.no_video or args.dry_run:  # the simulated wrist camera is also the "real" camera of a dry run
            self.r_sim_cam = mujoco.Renderer(model, 540, 960)
            self.r_sim_depth = mujoco.Renderer(model, 540, 960)
        self.free = mujoco.MjvCamera()
        self.free.type = mujoco.mjtCamera.mjCAMERA_FREE
        # looking across the push axis: the block slides straight out to the left of the picture, the hand comes in from the right
        self.free.lookat = self.base_pos + np.array([0.45, 0.10, 0.33])
        self.free.distance, self.free.azimuth, self.free.elevation = 1.5, 217, -18
        if self.live:
            self.cam = LiveCamera()
        else:
            self.cam = SimRGBD(self)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250), params)
        self.writer = None if self.no_video else cv2.VideoWriter(str(self.out / "demo_raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
        self.t0 = time.perf_counter()
        self.last_write = None
        # what is drawn
        self.phase = "starting"
        self.facts: list[tuple[str, tuple]] = []
        self.tree: list[tuple[np.ndarray, np.ndarray]] = []
        self.tree_shown = 0
        self.direct_pts: list[np.ndarray] = []
        self.direct_hit = None
        self.path_pts: list[np.ndarray] = []
        self.path_done = 0
        self.target_marker = None  # (centre, normal) in the base frame, from the live detection
        self.block_delta = 0.0  # how far block 45 has been pushed along d from the reconstruction (m)
        self.block_fall_t = None
        self.force_trace: list[tuple[float, float]] = []
        self.holding = False
        self.tip_trace: list[np.ndarray] = []
        self.block_name = self.state["blocks"]["45"]["scene_block"]
        jid = model.joint(self.block_name + "_joint").id
        self.block_qadr = int(model.jnt_qposadr[jid])
        self.block_q0 = self.world.data.qpos[self.block_qadr:self.block_qadr + 7].copy()
        if args.dry_run:
            self.block_delta = 0.025  # the real block was pushed 25 mm earlier; the live reading should find that
        self.frames = 0
        self.last_real = None
        self.dets: dict[int, np.ndarray] = {}

    def extra_keepout(self):
        """Extra keep-out boxes (x, y, z, half x, half y, half z in the base frame) for the free-space planner only."""
        return []

    def marker_assignment(self, base):
        """Default sticker numbering with the stickers of block_14_2 swapped with those of the block that normally has 90/91."""
        probe = SurveyWorld(replace(base, hand=replace(base.hand, enabled=False), tool_stand=replace(base.tool_stand, enabled=False)), Path("/tmp/fr_jenga_probe"))
        ids = {(m.block, m.end): m.id for m in probe.markers}
        target = self.state["blocks"]["45"]["scene_block"]
        other = next(b for (b, e), i in ids.items() if i == 90)
        ids[(other, "A")], ids[(other, "B")], ids[(target, "A")], ids[(target, "B")] = ids[(target, "A")], ids[(target, "B")], 90, 91
        return ids

    # ------------------------------------------------------------------ geometry helpers
    def ee_point(self, q):
        """Where the planner's tree and path are drawn: the rod tip when the tool is held, else the fingertip centre."""
        w, d = self.world, self.fk_data  # private data: the rendered robot pose must not move while planning
        d.qpos[w.qadr] = q
        mujoco.mj_kinematics(w.model, d)
        link7 = w.model.body("fr3_link7").id
        rot = d.xmat[link7].reshape(3, 3)
        pos = d.xpos[link7] + rot @ np.array([0, 0, 0.107])
        R_h = rot @ push19.R_FH
        if self.holding:  # the rod tip where the grasp in use holds it (2026-11-14: the side grasp holds the rod along the hand's x axis)
            return pos + R_h @ np.asarray(getattr(self.world, "tool_tip_in_hand", (0.0, 0.0, push19.TIP)), float)
        return pos + R_h[:, 2] * 0.1034

    def set_block(self):
        """Block 45 follows the rod; once its pushed end clears the far face it falls to the table."""
        data = self.world.data
        pos = self.block_q0[:3] + np.array([self.d[0], self.d[1], 0.0]) * self.block_delta
        quat = self.block_q0[3:7].copy()
        if self.block_fall_t is not None:
            t = time.perf_counter() - self.block_fall_t
            drop = 0.5 * 9.81 * t * t
            floor_drop = self.block_q0[2] - (self.base_pos[2] + 0.0155)
            pos[2] -= min(drop, floor_drop)
            tilt = min(1.0, drop / max(floor_drop, 1e-6)) * math.radians(28)  # it tips over the edge as it goes
            axis = np.array([-self.d[1], self.d[0], 0.0])
            qt = np.array([math.cos(tilt / 2), *(math.sin(tilt / 2) * axis)])
            q0 = quat
            quat = np.array([qt[0] * q0[0] - qt[1:] @ q0[1:], *(qt[0] * q0[1:] + q0[0] * qt[1:] + np.cross(qt[1:], q0[1:]))])
        data.qpos[self.block_qadr:self.block_qadr + 3] = pos
        data.qpos[self.block_qadr + 3:self.block_qadr + 7] = quat

    # ------------------------------------------------------------------ perception
    def detect(self, image):
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        return {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.ravel())} if ids is not None else {}

    def locate(self, marker_id, size_mm, T_fc, frames=25):
        """Marker plane centre and normal in the base frame from the live camera: stereo depth inside the marker quad.

        Returns (centre, normal, pixel size, n frames used) or None."""
        q = np.array(self.arm.real_state()["q"]) if self.live else self.arm.q
        T_bc = flange_T_base(self.world, q) @ T_fc
        centres, normals, sides, xs, ys = [], [], [], [], []
        h = size_mm / 2000
        obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)
        for _ in range(frames):
            color, depth = self.cam.read_rgbd()
            self.tick(self.arm.q, 0.0, frame=color)
            corners = self.detect(color).get(marker_id)
            if corners is None:
                continue
            m = np.zeros(depth.shape, np.uint8)
            cv2.fillConvexPoly(m, corners.astype(np.int32), 1)
            m = cv2.erode(m, np.ones((5, 5), np.uint8))
            v, u = np.nonzero((m > 0) & (depth > 0.05))
            if len(v) < 40:
                continue
            z = depth[v, u]
            X = np.column_stack([(u - self.cam.K[0, 2]) / self.cam.K[0, 0] * z, (v - self.cam.K[1, 2]) / self.cam.K[1, 1] * z, z])
            C = X.mean(axis=0)
            nrm = np.linalg.svd(X - C)[2][2]
            if nrm[2] > 0:
                nrm = -nrm  # towards the camera
            centres.append(T_bc[:3, :3] @ C + T_bc[:3, 3])
            normals.append(T_bc[:3, :3] @ nrm)
            n_sol, rvecs, _, _ = cv2.solvePnPGeneric(obj, corners.astype(np.float32), self.cam.K, self.cam.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            best = max((cv2.Rodrigues(r)[0] for r in rvecs), key=lambda R_: R_[:, 2] @ nrm)  # the pose whose normal matches the stereo plane
            xs.append(T_bc[:3, :3] @ best[:, 0])
            ys.append(T_bc[:3, :3] @ best[:, 1])
            sides.append(np.mean([np.linalg.norm(corners[k] - corners[(k + 1) % 4]) for k in range(4)]))
        if len(centres) < 5:
            return None
        n = np.mean(normals, axis=0)
        self.last_axes = (np.mean(xs, axis=0), np.mean(ys, axis=0))
        return np.median(centres, axis=0), n / np.linalg.norm(n), float(np.median(sides)), len(centres)

    # ------------------------------------------------------------------ video
    def style_tower(self, see_through: bool):
        """Third-person view: tower translucent, target block opaque and highlighted. The wrist cameras use the true colours."""
        model = self.world.model
        if not hasattr(self, "_rgba0"):
            self._rgba0 = model.geom_rgba.copy()
            self._tower_geoms = [g for g in range(model.ngeom) if model.geom(g).name.startswith(("block_", "marker_")) and not model.geom(g).name.startswith("marker_200")]
            self._target_geoms = [g for g in self._tower_geoms if self.block_name in model.geom(g).name or model.body(model.geom_bodyid[g]).name == self.block_name]
        rgba = model.geom_rgba
        if see_through:
            for g in self._tower_geoms:
                rgba[g, 3] = 0.22 if model.geom(g).name.startswith("block_") else 0.35
            for g in self._target_geoms:
                rgba[g] = self._rgba0[g]
                if model.geom(g).name.startswith("block_"):
                    rgba[g] = (1.0, 0.45, 0.1, 1.0)
        else:
            for g in self._tower_geoms:
                rgba[g] = self._rgba0[g]

    def render_sim(self):
        self.set_block()
        self.style_tower(True)
        mujoco.mj_forward(self.world.model, self.world.data)
        self.r3p.update_scene(self.world.data, camera=self.free)
        scene = self.r3p.scene

        def add(kind, p0, p1, rgba, width):
            if scene.ngeom >= scene.maxgeom - 2:
                return
            scene.ngeom += 1
            g = scene.geoms[scene.ngeom - 1]
            if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                mujoco.mjv_initGeom(g, kind, np.array([width, 0.0, 0.0]), np.asarray(p0, float), np.eye(3).ravel(), np.array(rgba, np.float32))
                return
            mujoco.mjv_initGeom(g, kind, np.zeros(3), np.zeros(3), np.zeros(9), np.array(rgba, np.float32))
            mujoco.mjv_connector(g, kind, width, np.asarray(p0, float), np.asarray(p1, float))

        for a, b in self.tree[:self.tree_shown]:
            add(mujoco.mjtGeom.mjGEOM_CAPSULE, a, b, (0.2, 0.75, 1.0, 0.35), 0.0016)
        dp = self.direct_pts
        if dp:
            stop = len(dp) - 1 if self.direct_hit is None else self.direct_hit
            for i in range(stop):
                add(mujoco.mjtGeom.mjGEOM_CAPSULE, dp[i], dp[i + 1], (1.0, 0.2, 0.2, 0.9), 0.0025)
            if self.direct_hit is not None:
                add(mujoco.mjtGeom.mjGEOM_SPHERE, dp[self.direct_hit], dp[self.direct_hit], (1.0, 0.1, 0.1, 1.0), 0.02)
        pts = self.path_pts
        for i in range(len(pts) - 1):
            done = i < self.path_done
            add(mujoco.mjtGeom.mjGEOM_CAPSULE, pts[i], pts[i + 1], (0.2, 1.0, 0.2, 1.0) if done else (1.0, 0.85, 0.1, 1.0), 0.004)
        if self.target_marker is not None:
            c, n = self.target_marker
            pc = c + self.base_pos
            for r_, a in ((0.028, 0.9), (0.020, 0.6)):
                add(mujoco.mjtGeom.mjGEOM_CAPSULE, pc + n * 0.002, pc + n * 0.012, (1.0, 0.15, 0.15, a), r_)
        image = cv2.cvtColor(self.r3p.render(), cv2.COLOR_RGB2BGR)
        self.style_tower(False)
        return image

    def project_free(self, p):
        """Screen position of a world point in the third-person view (for labels)."""
        az, el = math.radians(self.free.azimuth), math.radians(self.free.elevation)
        f = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        cam = self.free.lookat - f * self.free.distance
        up0 = np.array([0, 0, 1.0])
        r = np.cross(f, up0)
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        v = np.asarray(p) - cam
        x, y, z = v @ r, v @ u, v @ f
        fovy = math.radians(45.0)
        fy = 360 / math.tan(fovy / 2)
        return int(640 + fy * x / z), int(360 - fy * y / z)

    def tick(self, q, err=0.0, frame=None):
        if self.no_video:
            return
        sim3 = self.render_sim()
        # wrist cameras: the real (or stand-in) feed and the simulated one
        if frame is None:
            try:
                frame = self.cam.read_latest()
                self.last_real = frame
            except RuntimeError:  # the camera stalled: keep the video going with the last good frame
                frame = self.last_real if self.last_real is not None else np.zeros((720, 1280, 3), np.uint8)
                cv2.putText(frame, "camera link lost", (400, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        real = frame.copy()
        mujoco.mj_forward(self.world.model, self.world.data)
        self.r_sim_cam.update_scene(self.world.data, camera="wrist_cam")
        sim_cam = cv2.cvtColor(self.r_sim_cam.render(), cv2.COLOR_RGB2BGR)
        panels = []
        for img, title, color in ((real, "REAL D405" if self.live else "SIMULATED FEED (dry run)", GREEN), (sim_cam, "SIM CAMERA", AMBER)):
            found = self.detect(img)
            for mid, c in found.items():
                if mid in (91, 200):
                    cv2.polylines(img, [c.astype(np.int32).reshape(-1, 1, 2)], True, (0, 0, 255) if mid == 91 else (255, 160, 0), 5, cv2.LINE_AA)
                    label(img, "TARGET ID 91" if mid == 91 else "TOOL ID 200", tuple(c[0].astype(int) + [0, -14]), (0, 0, 255) if mid == 91 else (255, 190, 0), 1.0, 3)
            if title.startswith(("REAL", "SIMULATED")):
                self.dets = found
            panels.append((cv2.resize(img, (640, 360)), title, color, len(found)))
        canvas = np.zeros((H, W, 3), np.uint8)
        canvas[0:720, 0:1280] = sim3
        label(canvas, "SIMULATION  (digital twin: robot, tower, tool and socket)", (14, 34))
        # planner legend
        if self.tree or self.path_pts:
            label(canvas, "red: direct route (collides)   blue: RRT-Connect search tree   yellow: planned path   green: executed", (14, 70), CYAN, 0.62)
        for k, (img, title, color, n_ids) in enumerate(panels):
            canvas[360 * k:360 * k + 360, 1280:1920] = img
            label(canvas, f"{title}: {n_ids} markers", (1294, 360 * k + 34), color, 0.75)
        info = np.full((360, 1280, 3), 24, np.uint8)
        label(info, self.phase[:82], (16, 44), AMBER, 0.95, 2)
        rows = []
        for text, color in self.facts:
            lines = textwrap.wrap(text, 96)
            rows += [(ln if k == 0 else "   " + ln, color) for k, ln in enumerate(lines)]
        for i, (text, color) in enumerate(rows[-7:]):
            label(info, text, (16, 92 + 38 * i), color, 0.72)
        canvas[720:1080, 0:1280] = info
        plot = np.full((360, 640, 3), 24, np.uint8)
        self.draw_force(plot)
        label(plot, f"t = {time.perf_counter() - self.t0:5.1f} s   tracking {err:.4f} rad", (14, 340), WHITE, 0.6)
        canvas[720:1080, 1280:1920] = plot
        self.write(canvas)
        if not self.args.no_window:
            cv2.imshow("demo (recording)", cv2.resize(canvas, (1280, 720)))
            cv2.waitKey(1)

    def draw_force(self, img):
        label(img, "contact force (deviation of the estimate, N)", (14, 34), WHITE, 0.62)
        x0, y0, w, h = 40, 60, 580, 250
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (90, 90, 90), 1)
        if len(self.force_trace) > 2:
            ts = np.array([t for t, _ in self.force_trace])
            fs = np.array([f for _, f in self.force_trace])
            span = max(ts[-1] - ts[0], 1.0)
            top = max(10.0, fs.max() * 1.1)
            pts = np.column_stack([x0 + (ts - ts[0]) / span * w, y0 + h - fs / top * h]).astype(np.int32)
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (60, 200, 255), 2, cv2.LINE_AA)
            label(img, f"{fs[-1]:.1f} N", (x0 + w - 90, y0 + 24), (60, 200, 255), 0.6)
            label(img, f"{top:.0f}", (4, y0 + 12), GREY if False else WHITE, 0.5)

    def write(self, canvas):
        now = time.perf_counter()
        copies = 1 if self.last_write is None else max(1, round((now - self.last_write) * self.args.fps))
        self.last_write = now
        for _ in range(min(copies, 12)):
            self.writer.write(canvas)
        self.frames += copies

    # ------------------------------------------------------------------ motion helpers
    def hold(self, seconds):
        if self.no_video:
            time.sleep(seconds)
            return
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            self.tick(self.arm.q, 0.0)

    def on_tick(self, q, err):
        if self.path_pts:
            tip = self.ee_point(q)
            dist = [np.linalg.norm(p - tip) for p in self.path_pts]
            self.path_done = max(self.path_done, int(np.argmin(dist)))
        self.tick(q, err)

    def run(self, path, label_text, tower=True, speed=None, **kw):
        if speed:
            self.arm.speed = speed
        nominal = self.arm.speed
        try:
            for attempt in range(6):
                try:
                    return self.arm.run(path, label_text, tower=tower, on_tick=self.on_tick, **kw)
                except RuntimeError as exc:
                    # A free-space move stopped by libfranka for late control packets (communication_constraints_violation, velocity/acceleration
                    # discontinuity; the machine is shared and loaded) or rejected for its speed: nothing touched anything, so plan again from
                    # where the arm stopped, a step slower each time (operator, 2026-11-11: lower the settings step by step, never give up and
                    # carry the tool back for it)
                    transient = ("reflex" in str(exc) and any(k in str(exc) for k in ("communication_constraints", "discontinuity"))) or \
                                "trajectory rejected: speed" in str(exc)
                    if not (self.live and transient and attempt < 5 and "traj" not in kw and len(path) >= 2):
                        raise
                    self.arm.speed = max(0.03, round(self.arm.speed * 0.7, 3))
                    print(f"{label_text}: stopped ({str(exc)[-120:]}); planning again from here at {self.arm.speed:.3f} of the joint speed "
                          f"(attempt {attempt + 2})", flush=True)
                    time.sleep(2.0)
                    self.arm.q = np.array(self.arm.real_state()["q"])
                    path = self.plan(self.arm.q, np.asarray(path[-1]), label_text + " (resumed)", seed=21 + attempt)
        finally:
            self.arm.speed = nominal

    def plan(self, q0, q1, title, seed=1, timeout=30):
        """OMPL RRT-Connect with the search tree drawn (it 'grows' on screen), then the path."""
        tree, stats = [], {}
        path = plan_path_ompl(self.world, q0, q1, timeout=timeout, seed=seed, tree=tree, stats=stats, check_resolution=0.01)
        if path is None:
            raise RuntimeError(f"{title}: no collision-free path")
        if self.no_video:
            return path
        # tree and path as 3D polylines of the end point
        cache = {}

        def pt(q):
            key = q.tobytes()
            if key not in cache:
                cache[key] = self.ee_point(q) - 0.0
            return cache[key]

        rng = np.random.default_rng(0)
        order = rng.permutation(len(tree))[:900]
        self.tree = [(pt(tree[i][0]) , pt(tree[i][1])) for i in order]
        dense = []
        for a, b in zip(path, path[1:]):
            for s in np.linspace(0, 1, max(2, int(np.max(np.abs(b - a)) / 0.05))):
                dense.append(pt(a + s * (b - a)))
        # the direct joint-space route, and where it would hit something (drawn red): why a detour is needed
        direct_pts, hit = [], None
        for sfrac in np.linspace(0, 1, max(8, int(np.max(np.abs(q1 - q0)) / 0.03))):
            q = q0 + sfrac * (q1 - q0)
            if hit is None and self.world.collisions(q):
                hit = len(direct_pts)
            direct_pts.append(pt(q))
        self.direct_pts, self.direct_hit = direct_pts, hit
        self.path_pts, self.path_done, self.tree_shown = dense, 0, 0
        self.phase = f"PLANNING: {title}"
        n_total = len(self.tree)
        for step in range(40):  # let the tree grow on screen, about two seconds
            self.tree_shown = int(n_total * (step + 1) / 40)
            self.tick(self.arm.q, 0.0)
        note = "the direct route would collide -> detour" if hit is not None else "the direct route is clear, checked anyway"
        self.facts.append((f"{title}: {stats['nodes']} nodes, {len(path) - 1} segment(s), {stats['path_rad']:.2f} rad; {note}", CYAN))
        self.hold(1.6)
        self.direct_pts, self.direct_hit = [], None
        self.tree_shown = int(n_total * 0.35)  # keep a faint part of the tree while moving
        return path

    # ------------------------------------------------------------------ the demo
    def finish(self, ok=True):
        if self.no_video:
            if self.live:
                self.cam.close()
            return
        self.writer.release()
        if self.live:
            self.cam.close()
        cv2.destroyAllWindows()
        raw, final = self.out / "demo_raw.mp4", self.out / "demo.mp4"
        code = subprocess.call(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(final)])
        if code == 0:
            raw.unlink()
        print("video:", final if code == 0 else raw)

    def step1_target(self):
        self.phase = "STEP 1 - find the target: marker ID 91"
        self.facts = [("goal: push the block that carries marker 91 all the way out of the tower", WHITE)]
        self.arm_open()
        # camera 28 cm in front of the face, looking along the block axis, image upright
        look_dist = 0.28
        centre = self.face + self.n * look_dist
        fwd, down = self.d, np.array([0.0, 0.0, -1.0])
        sols = []
        rng = np.random.default_rng(3)
        for roll in (0.0, 90.0, 180.0, 270.0):
            right = np.cross(down, fwd)
            R0 = np.column_stack([right, down, fwd])
            c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll))
            R = R0 @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            for _ in range(20):
                q = self.world.solve_ik(centre + self.base_pos, R, [self.arm.q + rng.normal(0, 0.3, 7)])
                if q is not None:
                    sols.append(q)
        if not sols:
            raise RuntimeError("no collision-free pose looking at marker 91")
        q_look = min(sols, key=lambda q: float(np.max(np.abs(q - self.arm.q))))
        path = self.plan(self.arm.q, q_look, "to a viewpoint in front of marker 91", seed=2)
        self.phase = "STEP 1 - looking for marker 91"
        self.run(path, "to the viewpoint")
        self.hold(1.0)
        found = self.locate(91, TOWER_MARKER_MM, self.T_fc_cor)
        if found is None:
            raise RuntimeError("marker 91 was not seen from the viewpoint")
        c_obs, n_obs, side, nframes = found
        # the block only moves along its axis: keep the reconstruction's lateral position and height, take the depth from the live reading
        delta = float((c_obs - self.face) @ self.d)
        if not -0.015 < delta < 0.060:
            raise RuntimeError(f"the live reading puts block 45 {1000 * delta:.0f} mm from the reconstruction along its axis: not plausible, aborting before moving the tool")
        self.block_delta = delta
        self.face_now = self.face + self.d * delta
        self.target_marker = (c_obs, n_obs)
        self.phase = "STEP 1 - target identified: marker 91 = block 45, layer 14"
        blk = self.block
        self.facts += [(f"marker 91 seen ({side:.0f} px wide, {nframes} frames): block 45, layer {blk['layer']}, slot {blk['slot']}", GREEN),
                       (f"live position of its face {np.round(1000 * c_obs, 0).astype(int).tolist()} mm (base frame)", WHITE),
                       (f"compared with the stored reconstruction: pushed {1000 * delta:+.0f} mm along the block axis since the scan -> twin updated", AMBER)]
        self.hold(3.5)

    def gripper_note(self, stage):
        """Append the real finger width to results/calibration/gripper_log.txt (what the hand held at each stage of a pick-up and return)."""
        if not self.live:
            return None
        width = self.arm.real_state()["gripper_width"]
        tcp = (self.ee_point(self.arm.q) - self.base_pos) * 1000
        with open(ROOT / "results" / "calibration" / "gripper_log.txt", "a") as f:
            f.write(f"{time.strftime('%Y%m%d-%H%M%S')} {stage}: width {None if width is None else round(1000 * width, 1)} mm, TCP {np.round(tcp, 0).tolist()} mm\n")
        return width

    def arm_open(self):
        if self.live:
            width = self.arm.real_state()["gripper_width"]
            if width is not None and 0.018 < width < 0.055:  # something the size of the tool handle is between the fingers: never open away from the socket
                raise RuntimeError(f"the fingers are closed on something ({1000 * width:.0f} mm): refusing to open them here")
            if width is not None and width < 0.07:
                self.arm.set_gripper(0.08)
        self.world.set_gripper(0.08)

    def step2_tool(self):
        self.phase = "STEP 2 - find the tool: marker ID 200"
        self.facts.append(("next: pick up the pushing tool from its socket", WHITE))
        self.target_marker = None
        path = self.plan(self.arm.q, self.q_top, "to a viewpoint above the tool", seed=4)
        self.run(path, "above the tool")
        self.hold(0.8)
        ref = np.array(json.loads((ROOT / "results" / "tool-view" / "socket_marker_reference.json").read_text())["marker_center_m"])
        for attempt in range(3):  # a camera dropout gives garbage depth: look again before believing a reading that is far off
            found = self.locate(200, TOOL_MARKER_MM, self.T_fc_raw)
            if found is None:
                raise RuntimeError("marker 200 was not seen above the tool")
            c, n, side, nframes = found
            off = 1000 * (c - ref)
            if np.linalg.norm(off[:2]) <= self.SOCKET_XY_TOL and abs(off[2]) <= self.SOCKET_Z_TOL:
                break
            self.facts.append((f"odd reading ({np.round(off, 0).tolist()} mm off), looking again", AMBER))
            self.hold(2.0)
        self.phase = "STEP 2 - tool identified: marker 200 on the handle"
        self.facts += [(f"marker 200 seen ({side:.0f} px wide): handle top at {np.round(1000 * c, 0).astype(int).tolist()} mm", GREEN),
                       (f"matches the saved marker placement to {np.linalg.norm(off[:2]):.1f} mm sideways, {off[2]:+.1f} mm in height", AMBER)]
        self.hold(2.5)
        if np.linalg.norm(off[:2]) > self.SOCKET_XY_TOL or abs(off[2]) > self.SOCKET_Z_TOL:
            raise RuntimeError(f"the tool is not standing in its socket (marker {np.round(off, 1).tolist()} mm off the saved placement)")
        q_pre_stored, q_grasp_stored = np.array(self.pick["q_pre"]), np.array(self.pick["q_grasp"])
        # The socket is fixed, so the hand always grasps at the saved socket position and returns to the same one: the pick-up and the
        # return are one and the same line, the tool hangs in the hand exactly as it stood in the socket and goes back in. (Aiming the grasp at
        # the live marker reading put it up to 6 mm off the place where the robot sets the tool down, so a tool grasped there missed the socket
        # on the return, 2026-10-27.) The marker only gives the handle's yaw (which pair of faces the fingers close on).
        cube = np.array([*np.array(self.pick["cube_center_m"])[:2], self.GRASP_TCP_Z])
        stored_close = np.array(self.pick["hand_R"])[:2, 1]
        # the handle is square: the closing axis may follow either pair of faces, whichever way the marker is turned (the tool may have been put
        # back rotated by 90 degrees); take the one closest to the stored, checked grasp so that the camera stays on the same side
        cands = [sgn * v[:2] / np.linalg.norm(v[:2]) for v in self.last_axes for sgn in (1.0, -1.0)]
        ax_y = max(cands, key=lambda a: float(a @ stored_close))
        R_WH = np.column_stack([np.cross(ax_y.tolist() + [0.0], [0, 0, -1.0]), ax_y.tolist() + [0.0], [0, 0, -1.0]])
        self.facts.append((f"handle yaw differs from the first pick-up by {math.degrees(math.acos(np.clip(ax_y @ stored_close, -1, 1))):.1f} deg", WHITE))
        cam = self.world.config.camera
        R_WF = R_WH @ push19.R_FH.T

        def ik_line(heights, q_seed):
            out, q_prev = [], q_seed
            for hh in heights:
                p_F = cube + np.array([0.0, 0.0, hh]) - 0.1034 * R_WH[:, 2]
                q = push19.precise_ik(self.world, p_F + R_WF @ np.asarray(cam.mount_position) + self.base_pos, R_WF @ cam.mount_rotation(), q_prev)
                if q is None or (out and np.max(np.abs(q - out[-1])) > 0.02):
                    raise RuntimeError(f"no clean vertical line to the live grasp pose at {1000 * hh:.0f} mm")
                out.append(q)
                q_prev = q
            return np.array(out)

        heights = np.arange(0.120, -1e-9, -push19.STEP)
        line_down = ik_line(heights, q_pre_stored)  # from the pre-grasp height down to the grasp pose
        q_pre, q_grasp = line_down[0], line_down[-1]
        print(f"live grasp: cube {np.round(1000 * cube, 1).tolist()} mm; stored plan differs by {np.max(np.abs(q_grasp - q_grasp_stored)):.3f} rad")
        yaw_diff = math.degrees(math.acos(float(np.clip(ax_y @ stored_close, -1, 1))))
        print(f"handle turned {yaw_diff:.1f} deg from the first pick-up (the hand follows it)")
        if np.max(np.abs(q_grasp - q_grasp_stored)) > self.GRASP_JOINT_TOL + math.radians(yaw_diff):  # a turned handle turns the hand: that is expected
            raise RuntimeError("the live grasp pose is far from the stored one; check the tool")
        self.facts.append((f"grasp aimed at the live handle position, {1000 * np.linalg.norm((cube - np.array(self.pick['cube_center_m']))[:2]):.1f} mm from the first pick-up", WHITE))
        self.world.set_gripper(0.08)
        path = self.plan(self.arm.q, q_pre, "to the grasp pose above the tool", seed=5)
        self.phase = "STEP 2 - moving above the tool"
        self.run(path, "pre-grasp")
        if self.live:
            self.arm.set_gripper(self.pick["opening"])
        self.world.set_gripper(self.pick["opening"])
        self.world.set_tool_state("standing", collide_standing=False)
        self.path_pts = []
        self.phase = "STEP 2 - lowering the open fingers around the handle (straight down)"
        self.run([self.arm.q, line_down[0]], "align above the handle", speed=0.05, validate=False)  # rest, exactly on the line (as for the socket insertion)
        spline_d = CubicSpline(np.arange(len(line_down)) * push19.STEP, line_down, axis=0)
        s_d = push19.speed_profile((len(line_down) - 1) * push19.STEP, 0.020, 0.03)
        self.arm.run([], "descend", tower=True, on_tick=self.on_tick, traj=Trajectory(spline_d(s_d), [0, len(s_d) - 1]), validate=False)
        self.phase = "STEP 2 - grasping the handle"
        if self.live:
            res = self.arm.grasp(0.040, speed=0.03, force=self.GRASP_FORCE, eps_inner=0.025, eps_outer=0.025)
            if not res["success"]:
                raise RuntimeError(f"grasp failed: {res}")
            if not self.HANDLE_WIDTH[0] < res["width"] < self.HANDLE_WIDTH[1] or not res.get("is_grasped", True):
                self.arm.set_gripper(self.pick["opening"])  # still in the socket here: opening is safe
                raise RuntimeError(f"the fingers closed to {1000 * res['width']:.1f} mm, not on the handle ({1000 * self.HANDLE_WIDTH[0]:.0f}-{1000 * self.HANDLE_WIDTH[1]:.0f} mm): released, tool stays in the socket")
            self.grasp_width = res["width"]
            self.gripper_note("grasped")
            self.facts.append((f"grasp closed on the handle at {1000 * res['width']:.1f} mm, holding", GREEN))
        self.world.set_gripper(0.032)
        self.world.set_tool_state("held")
        self.holding = True
        self.hold(0.5)
        self.phase = "STEP 2 - lifting the tool out of its socket (straight up)"
        s_u = push19.speed_profile((len(line_down) - 1) * push19.STEP, 0.020, 0.03)
        self.arm.run([], "lift", tower=True, on_tick=self.on_tick, traj=Trajectory(spline_d((len(line_down) - 1) * push19.STEP - s_u), [0, len(s_u) - 1]), validate=False)
        self.gripper_note("lifted out of the socket")
        if self.live:  # the tool must still be in the fingers after the lift (its weight pulls on the pads), otherwise stop right here, over the socket
            width = self.arm.real_state()["gripper_width"]
            if width is None or abs(width - self.grasp_width) > 0.003:
                raise RuntimeError(f"the fingers moved from {1000 * self.grasp_width:.1f} to {1000 * (width or 0):.1f} mm during the lift: the tool slipped")

    def step3_push(self):
        self.phase = "STEP 3 - plan the approach to marker 91 and the push"
        face_now, n, d = self.face_now, self.n, self.d
        # the straight stroke: from 30 mm in front of the (displaced) face to 6 mm beyond the tower's far face
        far = self.face + d * 0.152  # far face plane of the tower along the block axis (layer 14, reconstruction)
        stroke = 0.030 + float((far - face_now) @ d) + 0.006
        print(f"push stroke {1000 * stroke:.0f} mm")
        world_free = self.world
        s_values = np.arange(0.0, stroke + 1e-9, push19.STEP)
        best = None
        earlier = np.load(ROOT / "results" / "push" / "91_push_plan.npz")  # the standoff solution of the first push: a good IK seed
        seeds = [earlier["qs"][0], self.arm.q]
        for quarter in [int(earlier["quarter"]), *[k for k in range(4) if k != int(earlier["quarter"])]]:
            R = push19.hand_rotation(d, quarter)
            qs, q_prev, ok = [], seeds[0], True
            rng = np.random.default_rng(quarter)
            for k, s in enumerate(s_values):
                tip = face_now + n * (0.030 - s)
                p, Rc = push19.camera_pose_for_tip(self.world, tip, R)
                q = push19.precise_ik(self.world, p, Rc, q_prev)
                if q is None and k == 0:
                    for _ in range(40):
                        q = push19.precise_ik(self.world, p, Rc, seeds[k % 2] + rng.normal(0, 0.3, 7))
                        if q is not None:
                            break
                if q is None or (qs and np.max(np.abs(q - qs[-1])) > 0.02):
                    ok = False
                    break
                qs.append(q)
                q_prev = q
            if not ok:
                print(f"hand roll {90 * quarter}: no straight stroke")
                continue
            qs = np.array(qs)
            # validate the stroke with the target block out of the model and a small clearance (the rod threads a 31 mm slot)
            bad = next((i for i in range(0, len(qs), 4) if self.stroke_world.collisions(qs[i])), None)
            if bad is not None:
                print(f"hand roll {90 * quarter}: collision at {1000 * s_values[bad]:.0f} mm: {self.stroke_world.collisions(qs[bad])[0]}")
                continue
            dist = float(np.max(np.abs(qs[0] - self.arm.q)))
            if best is None or dist < best[0]:
                best = (dist, quarter, qs)
        if best is None:
            raise RuntimeError("no collision-free straight push stroke found")
        _, quarter, qs = best
        self.qs = qs
        path = self.plan(self.arm.q, qs[0], "to the push start, 30 mm in front of marker 91", seed=6)
        self.phase = "STEP 3 - carrying the tool to the tower"
        self.run(path, "approach")
        self.hold(0.8)
        # push: fast, straight, all the way
        samples = qs
        s_nodes = np.arange(len(samples)) * push19.STEP
        spline = CubicSpline(s_nodes, samples, axis=0)
        s_t = push19.speed_profile(s_nodes[-1], PUSH_SPEED, PUSH_ACCEL)
        traj = Trajectory(spline(s_t), [0, len(s_t) - 1])
        from fr_jenga.dual import FR3_QD_MAX

        ratio = float(np.max(np.abs(np.diff(traj.q, axis=0)) / DT / FR3_QD_MAX))
        accel = float(np.max(np.abs(np.diff(traj.q, 2, axis=0)) / DT ** 2))
        print(f"push trajectory: {len(s_t) * DT:.1f} s, peak joint speed {ratio:.2f} of the limit, peak joint acceleration {accel:.2f} rad/s^2")
        if ratio > 0.4 or accel > 4.0:
            raise RuntimeError("the push trajectory is too fast for the joints; lower PUSH_SPEED")
        self.path_pts = []
        self.tree_shown = 0
        self.force_trace = []
        self.phase = f"STEP 3 - pushing block 45 straight out at {1000 * PUSH_SPEED:.0f} mm/s"
        self.facts.append((f"push: {1000 * stroke:.0f} mm straight line along the block axis, {1000 * PUSH_SPEED:.0f} mm/s (fast, so the upper block is not dragged)", WHITE))
        t_push = time.perf_counter()

        def tick(q, err):
            tip_now = self.ee_point(q) - self.base_pos
            reach = float((tip_now - self.face) @ d)  # tip position along the push axis from the original face plane
            self.block_delta = max(self.block_delta, reach)
            if self.block_delta >= 0.152 and self.block_fall_t is None:
                self.block_fall_t = time.perf_counter()
            if self.live and self.arm.force_log:
                self.force_trace.append((time.perf_counter() - t_push, self.arm.force_log[-1][2]))
            self.tick(q, err)

        try:
            res = self.arm.run([], "push", tower=True, on_tick=tick, force_limit=25.0, traj=traj, validate=False)
        except RuntimeError as exc:
            self.facts.append((f"push stopped: {exc}", RED))
            raise
        self.facts.append((f"block out: tracking error {res['max_tracking_error_rad']:.4f} rad, peak force deviation {res.get('max_force_deviation_N', 0):.1f} N", GREEN))
        self.phase = "STEP 3 - block 45 pushed out of the tower"
        self.hold(2.5)
        # back out along the same line, quickly
        s_back = push19.speed_profile(s_nodes[-1], 0.06, 0.2)
        traj_back = Trajectory(spline(s_nodes[-1] - s_back), [0, len(s_back) - 1])
        self.phase = "STEP 3 - retracting the rod along the same line"
        self.arm.run([], "retract", tower=True, on_tick=self.on_tick, force_limit=25.0, traj=traj_back, validate=False)

    def step4_return(self):
        self.phase = "STEP 4 - putting the tool back in its socket"
        q_pre = np.array(self.pick["q_pre"])
        self.world.set_gripper(0.040)
        path = self.plan(self.arm.q, q_pre, "to above the socket", seed=7)
        self.run(path, "to above the socket")
        self.phase = "STEP 4 - seating the tool (straight vertical insertion)"
        self.path_pts = []
        centre = np.array(self.pick["cube_center_m"])
        centre = np.array([centre[0], centre[1], SEAT_TCP_Z])
        R_WH = np.array(self.pick["hand_R"])
        cam = self.world.config.camera
        R_WF = R_WH @ push19.R_FH.T
        heights = np.arange(0.040, -1e-9, -push19.STEP)
        qs, q_prev = [], self.arm.q
        for h in heights:
            tcp = centre + np.array([0.0, 0.0, h])
            p_F = tcp - 0.1034 * R_WH[:, 2]
            q = push19.precise_ik(self.world, p_F + R_WF @ np.asarray(cam.mount_position) + self.base_pos, R_WF @ cam.mount_rotation(), q_prev)
            if q is None:
                raise RuntimeError("no vertical line into the socket")
            qs.append(q)
            q_prev = q
        qs = np.array(qs)
        self.run([self.arm.q, qs[0]], "align above the socket", speed=0.05, validate=False)
        spline = CubicSpline(np.arange(len(qs)) * push19.STEP, qs, axis=0)
        s_t = push19.speed_profile((len(qs) - 1) * push19.STEP, 0.006, 0.01)
        for attempt in range(2):
            res = self.arm.run([], "insert", tower=True, on_tick=self.on_tick, force_limit=6.0, force_stop_ok=True,
                               traj=Trajectory(spline(s_t), [0, len(s_t) - 1]), validate=False)
            # let go only of a tool that is really seated: it must have stopped on the socket floor, with the TCP where a seated tool puts it
            # (224.5 mm measured) and on the socket axis; a tool that missed the socket and is released falls over (2026-10-27)
            holding, self.holding = self.holding, False
            tcp = self.ee_point(self.arm.q) - self.base_pos
            self.holding = holding
            seated = bool(res.get("stopped_by_force")) and 0.221 < tcp[2] < 0.229 and np.linalg.norm(tcp[:2] - centre[:2]) < 0.004
            self.facts.append(("tool touched the socket floor, seated" if seated else "tool did not seat", GREEN if seated else AMBER))
            if seated or not self.live:
                break
            print(f"insertion attempt {attempt + 1}: not seated (stopped on the floor {bool(res.get('stopped_by_force'))}, TCP {np.round(1000 * tcp, 1).tolist()} mm); lifting and trying once more", flush=True)
            self.run([self.arm.q, qs[0]], "lift to retry", speed=0.02, validate=False)
        if self.live:
            if not seated:
                raise RuntimeError(f"the tool did not seat in the socket (TCP {np.round(1000 * tcp, 1).tolist()} mm): not letting go of it")
            self.gripper_note("seated, about to open")
            self.arm.set_gripper(self.pick["opening"])
            width = self.gripper_note("opened in the socket")
            if width is None or width < self.pick["opening"] - 0.004:
                self.arm.set_gripper(self.pick["opening"])  # one more time; the lift-off below only starts with the fingers wide open
                width = self.arm.real_state()["gripper_width"]
                if width is None or width < self.pick["opening"] - 0.004:
                    raise RuntimeError(f"the fingers opened only to {1000 * (width or 0):.1f} mm: not lifting off")
        self.world.set_gripper(self.pick["opening"])
        self.world.set_tool_state("standing", collide_standing=False)
        self.holding = False
        self.phase = "STEP 4 - tool released in its socket"
        self.hold(1.0)
        self.run([self.arm.q, q_pre], "lift off", speed=0.05, validate=False)
        self.gripper_note("lifted off above the socket")
        self.facts.append(("the tool is back in its socket at the pick-up place", GREEN))
        self.hold(2.0)

    def run_all(self):
        try:
            self.hold(1.5)
            self.step1_target()
            self.step2_tool()
            self.step3_push()
            self.step4_return()
            self.phase = "DONE"
            self.hold(3.0)
        finally:
            self.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", help="run on the real robot (default: dry run)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    if not args.ip and not args.dry_run:
        parser.error("give --ip for the real robot or --dry-run")
    args.dry_run = args.dry_run or not args.ip
    Demo(args).run_all()


if __name__ == "__main__":
    main()
