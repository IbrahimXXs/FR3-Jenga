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


def rod_tip_pixel(color, depth_m=None):
    """Tip of the white rod in an image of the held tool (the rod enters from the bottom edge); None if not found. With the aligned depth image
    (metres) only pixels nearer than ROD_MAX_DEPTH (or without depth: the rod's near end is inside the D405's minimum range) count: white things
    behind the rod (stickers, the tool stand, the wall) otherwise merge with it and move its tip (2026-11-10: 71 px at a hand roll of 270 deg)."""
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

    def tool_viewpoint(self):
        """Joints for the look at marker 200: the camera above the tool looking down, as from the stored viewpoint (demo q_top), but turned about
        its optical axis and lowered so that the joints stay as close as possible to the pose above the socket. The stored viewpoint turns the
        wrist about 40 deg away from the grasp, and the camera dropped off the USB bus on the way there again and again (2026-11-10)."""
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

        t = self.state["tower"]
        return padded_tower_boxes(t["center_base_xy_m"][0], t["center_base_xy_m"][1], math.radians(t["yaw_deg"]), 0.076, self.TOWER_PAD,
                                  t["table_z_m"] + 18 * t["layer_height_m"] + 0.06 + self.TOWER_PAD / 2)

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

    def plan(self, q0, q1, title, seed=1, timeout=30):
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
        for quarter in range(4):
            R = push19.hand_rotation(d, quarter)
            qs, q_prev, ok = [], None, True
            for k, s in enumerate(s_values):
                tip = face_now + n * (STANDOFF - s)
                p, Rc = push19.camera_pose_for_tip(self.world, tip, R)
                if np.any(self.tip_cam):  # the real tip is offset from the nominal one by the hand-eye frame's tip_cam: put it where it should be
                    R_WF = R @ push19.R_FH.T
                    p, Rc = push19.camera_pose_for_tip(self.world, tip - R_WF @ self.T_fc_raw[:3, :3] @ self.tip_cam, R)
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

    def retreat_line_from_here(self, face_now, n, d, back_values=(0.10, 0.15, 0.20, 0.25, 0.30)):
        """Straight retreat away from the face, built by IK from the REAL joint angles (not from a re-planned stroke, which can differ from the one
        that was executed by 0.02 rad: 2026-10-29, block 19 stopped by the force limit). The mismatch between the real pose and the first IK
        solution is faded out over 50 mm. Returns the joint samples (every push19.STEP of tip travel) or None. Collisions are checked with the
        stroke world (target block removed); the end must also be clear of the padded tower boxes, so the free-space planner can take over."""
        q_now = self.arm.q.copy()
        best = None
        for quarter in range(4):
            R = push19.hand_rotation(d, quarter)
            for back in back_values:
                qs, q_prev, ok = [], q_now, True
                for s in np.arange(0.0, back + 1e-9, push19.STEP):
                    tip = face_now + n * (STANDOFF + s)
                    p, Rc = push19.camera_pose_for_tip(self.world, tip, R)
                    if np.any(self.tip_cam):
                        R_WF = R @ push19.R_FH.T
                        p, Rc = push19.camera_pose_for_tip(self.world, tip - R_WF @ self.T_fc_raw[:3, :3] @ self.tip_cam, R)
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
        if not self.live:
            return
        px = [rod_tip_pixel(*self.cam.read_rgbd()) for _ in range(8)]
        px = [p for p in px if p is not None]
        if len(px) < 4:
            print("rod tip not found in the image: planning with the nominal tip")
            return
        px = np.median(px, axis=0)
        off = px - REF_TIP_PX
        if np.max(np.abs(off)) > TIP_PX_LIMIT:
            raise RuntimeError(f"the rod sits too far off in the hand (tip pixel {px.tolist()}, nominal {REF_TIP_PX.tolist()}): put the tool back and grasp it again")
        K = self.cam.K
        z = 0.256  # rod tip depth in the camera frame at the nominal grasp (m)
        self.tip_cam = np.array([off[0] * z / K[0, 0], off[1] * z / K[1, 1], 0.0])
        self.tip_px0 = px
        print(f"rod tip pixel {px.tolist()}: {1000 * self.tip_cam[0]:+.1f} mm / {1000 * self.tip_cam[1]:+.1f} mm off the nominal tip in the camera's x / y; the stroke compensates")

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
    def experiment(self, marker: int, push_mm: float, speed_mm_s: float, extract: bool = False):
        """One straight stroke. ``extract``: the whole way out (the block is pushed out of the tower), first half of the block's travel at the
        slow speed, the second half three times faster (``fr_jenga.extraction.two_speed_profile``); no after-image, the block is gone."""
        info = self.faces[marker]
        face_now, n, d, block = info["face"], info["n"], info["d"], info["block"]
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out = self.runs_dir / f"{stamp}-m{marker}"
        out.mkdir(parents=True, exist_ok=True)
        stroke = (STANDOFF + extraction.BLOCK_LENGTH + extraction.OVERSHOOT) if extract else (STANDOFF + push_mm / 1000)
        self.stroke_world_for(block["scene_block"])
        planned, back = None, 0.0
        for back in (0.10, 0.15, 0.20, 0.25, 0.30):  # the approach line: free-space planning ends this far in front of the standoff, outside the padded tower box
            planned = self.plan_stroke(face_now, n, d, stroke, back=back)
            if planned is not None and not self.world.collisions(planned[1][0]):  # the waypoint must be clear of the padded tower box
                break
            planned = None
        if planned is None:
            raise RuntimeError(f"marker {marker}: no collision-free straight stroke")
        quarter, qs_full = planned
        idx = int(round(back / push19.STEP))
        qs = qs_full[idx:]
        print(f"[{stamp}] marker {marker}: stroke {1000 * stroke:.0f} mm after a {1000 * back:.0f} mm approach line, hand roll {90 * quarter} deg")
        self.run(self.plan(self.arm.q, qs_full[0], f"to the waypoint in front of marker {marker}", seed=6), "to the waypoint")
        spl_b = CubicSpline(np.arange(idx + 1) * push19.STEP, qs_full[:idx + 1], axis=0)
        s_in = push19.speed_profile(idx * push19.STEP, 0.03, 0.1)
        self.arm.run([], "approach line", tower=True, force_limit=None, traj=Trajectory(spl_b(s_in), [0, len(s_in) - 1]), validate=False)
        time.sleep(1.0)
        self.capture(out / "before.npz")
        before = np.load(out / "before.npz") if self.live else None
        tip_px = rod_tip_pixel(before["color"][6], before["depth_mm"][6] / 1000.0) if self.live else None
        measured = getattr(self, "tip_px0", None) is not None
        ref = self.tip_px0 if measured else REF_TIP_PX
        # against the tip measured after the pick-up: +-TIP_PX_TOL (the tool must not have moved in the hand since); without that measurement
        # only the nominal tip is known, and the pick-up limit applies (the rod hangs up to ~20 px off it depending on the hand roll)
        tol = TIP_PX_TOL if measured else TIP_PX_LIMIT
        if tip_px is not None and np.max(np.abs(tip_px - ref)) > tol:
            raise RuntimeError(f"the tool has turned in the hand: rod tip at pixel {tip_px.tolist()}, expected {np.round(ref, 0).tolist()} +- {tol:.0f}; not pushing")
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
                    s_t = extraction.two_speed_profile(s_nodes[-1], switch=STANDOFF + extraction.BLOCK_LENGTH / 2, v1=v, v2=sv * extraction.V_FAST,
                                                       a2=sa * extraction.ACCEL_FAST, a_brake=sa * extraction.ACCEL_BRAKE)
                    q_t = spline(s_t)
                    ratio = float(np.max(np.abs(np.diff(q_t, axis=0)) / DT / FR3_QD_MAX))
                    accel = float(np.max(np.abs(np.diff(q_t, 2, axis=0)) / DT ** 2))
                    if ratio <= 0.4 and accel <= 6.0:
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
                found = (0.0, v / extraction.V_FAST)
            sa, sv = found
            print(f"  extraction: {s_nodes[-1] * 1000:.0f} mm stroke, {v * 1000:.0f} mm/s until {1000 * (STANDOFF + extraction.BLOCK_LENGTH / 2):.0f} mm, then a snap at "
                  f"{sa * extraction.ACCEL_FAST:.1f} m/s^2 up to {sv * extraction.V_FAST * 1000:.0f} mm/s, braking at {sa * extraction.ACCEL_BRAKE:.1f} m/s^2; "
                  f"{len(s_t) * DT:.0f} s, peak joint speed {ratio:.2f} of the limit, peak joint acceleration {accel:.2f} rad/s^2", flush=True)
        else:
            s_t = push19.speed_profile(s_nodes[-1], v, 0.01)
        traj = Trajectory(spline(s_t), [0, len(s_t) - 1])
        log = []
        t0 = time.perf_counter()

        def tick(q, err):
            if self.live:  # the worker publishes measured joints and the force estimate in shared memory (1 kHz); real_state() would block
                sh = self.arm.shared
                log.append([time.perf_counter() - t0, *[float(x) for x in sh[8:15]], err, *[float(x) for x in sh[15:21]]])

        try:
            res = self.arm.run([], "push", tower=True, on_tick=tick, force_limit=FORCE_LIMIT, traj=traj, validate=False)
            status = "ok"
        except RuntimeError as exc:
            res, status = {}, f"aborted: {exc}"
            print("  ", status)
        with open(out / "push.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", *[f"q{i}" for i in range(1, 8)], "tracking_err", "Fx", "Fy", "Fz", "Mx", "My", "Mz"])
            w.writerows(log)
        meta = dict(tip_px=None if tip_px is None else tip_px.tolist(), tip_cam_mm=(1000 * self.tip_cam).tolist(), marker=marker, block=block["scene_block"], layer=block["layer"], slot=block["slot"], push_mm=push_mm, speed_mm_s=speed_mm_s, extract=extract,
                    stroke_mm=1000 * stroke, face_now=face_now.tolist(), d=d.tolist(), hand_roll_deg=90 * quarter, status=status,
                    max_tracking_error_rad=res.get("max_tracking_error_rad"), max_force_deviation_N=res.get("max_force_deviation_N"),
                    state_file=str(self.args.state), time=stamp)
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        # back out along the same line
        if status == "ok":
            s_back = push19.speed_profile(s_nodes[-1], 0.03, 0.1)
            self.arm.run([], "retract", tower=True, force_limit=None, traj=Trajectory(spline(s_nodes[-1] - s_back), [0, len(s_back) - 1]), validate=False)
            time.sleep(1.0)
            if not extract:
                self.capture(out / "after.npz")  # back at the standoff pose of "before": the hand-eye error cancels in the difference
            s_out = push19.speed_profile(idx * push19.STEP, 0.03, 0.1)
            self.arm.run([], "withdraw", tower=True, force_limit=None, traj=Trajectory(spl_b(idx * push19.STEP - s_out), [0, len(s_out) - 1]), validate=False)
        else:
            raise RuntimeError(status)
        print(f"  done: peak force deviation {res.get('max_force_deviation_N', 0):.1f} N, tracking {res.get('max_tracking_error_rad', 0):.4f} rad -> {out}")
        return out

    def sequence(self, experiments):
        self.arm_open()
        for marker, _, _ in experiments:
            if marker not in self.faces:
                if self.args.look:
                    self.look(marker)
                else:  # the reconstruction is fresh (0.1 mm) and the before/after images measure what happens: skip the extra swing round the tower
                    face, n, d, block = self.face_of(marker)
                    self.faces[marker] = dict(face=face, n=n, d=d, block=block, delta=0.0)
        self.step2_tool()
        self.measure_tip()
        for marker, push_mm, speed in experiments:
            self.experiment(marker, push_mm, speed, extract=getattr(self.args, "extract", None) == marker)
        self.step4_return()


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
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.plan_only:
        args.dry_run = True
    if not args.ip and not args.dry_run:
        parser.error("give --ip or --dry-run")
    args.dry_run = args.dry_run or not args.ip
    if args.go_pre:
        Calibrator.TOWER_PAD = 0.0  # the arm may be standing inside the padded zone: plan this one move with the model's own clearance
    cal = Calibrator(args)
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
                cal.holding = True
                cal.world.set_gripper(0.032)
                cal.world.set_tool_state("held")
                cal.step4_return()
                return
            err, s_here, spl, back = best
            print(f"on the stroke line at {1000 * s_here:.1f} mm from the approach start ({err:.4f} rad off): backing out")
            s_out = push19.speed_profile(s_here, 0.01, 0.05)
            cal.arm.run([], "retreat", tower=True, force_limit=None, traj=Trajectory(spl(s_here - s_out), [0, len(s_out) - 1]), validate=False)
            cal.holding = True
            cal.world.set_gripper(0.032)
            cal.world.set_tool_state("held")
            cal.step4_return()
            return
        if args.return_tool:
            width = cal.arm.real_state()["gripper_width"] if cal.live else 0.032
            if width is not None and width > 0.050:
                print(f"the fingers are open ({1000 * width:.0f} mm): the hand holds no tool, nothing to put back")
                return
            cal.holding = True
            cal.world.set_gripper(0.032)
            cal.world.set_tool_state("held")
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
