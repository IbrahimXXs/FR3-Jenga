"""Two-step extraction on the real FR3 (operator's approach, 2026-11-12), one robot process per block:

    python franka/23_two_step.py --ip 172.16.0.2 --state STATE --marker M --decision-dir DIR   # probe, wait for the driver's go, then all of it
    python franka/23_two_step.py --dry-run --state STATE --marker M --go                        # the same motions in the twin

1. pick up the tool, probe the block 10 mm (the driver updates its belief and decides: <DIR>/decision.json {"go": true/false});
2. go: push it on along the same line until 40 % of its length is out of the far side, back the rod out, put the tool back;
3. look at the tower top from above (which top-layer slots are really taken: the scan often misses the top block) -> where the block goes;
4. look at the block's far end face (its marker, live) -> the grasp; open, come in above the protruding part, down, close (width check);
5. pull it straight out along its axis, lift, carry it above the tower, turn it to the new layer's direction, lower it until it touches
   (force), open, up; look down at it: confirmed if the top surface reads where it should.
No-go: the tool goes back, nothing else. The tool is only released in its socket; a block is released only on the tower.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "franka"))
import runpy  # noqa: E402

_cal = runpy.run_path(str(ROOT / "franka" / "21_calibrate.py"), run_name="lib")
Calibrator, push19, Trajectory, STANDOFF, demo20, LOOK_DIST = (_cal["Calibrator"], _cal["push19"], _cal["Trajectory"], _cal["STANDOFF"], _cal["demo20"],
                                                                 _cal["LOOK_DIST"])
from fr_jenga import extraction  # noqa: E402
from fr_jenga.reconstruct_sim import flange_T_base  # noqa: E402

TCP_OFF = 0.1034  # flange to the fingertip centre along the hand z
PUSH_FRACTION = 0.40
# (operator, 2026-11-13) 30 %, even 25 % out is fine when 40 % does not plan: the push aims for these protrusions in turn, and counts what
# the block already sticks out (marker 51 sat 26 mm out after an aborted push; a fresh 60 mm push would have left it 57 % out, past tipping).
# The grasp search then has to work for the protrusion chosen.
PUSH_FRACTIONS = (0.40, 0.375, 0.35, 0.325, 0.30, 0.275, 0.25)
# every push of 2026-11-13 left the block 5-7 mm short of the rod's travel (measured at the grasp: 54-56 mm out for 61 planned): the rod
# travels this much further, so the block ends where the grasp is planned
PUSH_SHORTFALL = 0.006
G_IN = 0.024  # m: pad centre this far in from the block's far end
Z_UP = 0.004  # m: pad centre above the block's mid-height (the fingertips stay clear of the block's bottom face)
SHORT_OUT = 0.010  # m: a grasp must also work for a block this much less far out than planned (pushes come out a few mm short)
BLOCK_W = 0.050
ALLOW_PINCH_DRAG = False  # see plan_drag (2026-11-14)
BLOCK_H = 0.0305  # thickness: the fingers on its top and bottom faces (2026-11-14)
GRASP_FORCE = 60.0  # N (operator, 2026-11-13: 40 N let the block sag in the fingers while carried; the hand allows 70 N)
import os as _os  # noqa: E402
GRASP_FORCE = float(_os.environ.get("FR_JENGA_GRASP_N", 50.0))  # 50 N by default since 2026-11-18 (60 N heated the hand; no sag seen at 50)  # (2026-11-17) 50 N while the hand runs hot: heat goes with force^2
PULL_V, PULL_A = 0.025, 0.05
PULL_CLEAR = 0.040  # m: the pulled block's near end this far clear of the tower face before it is moved (2026-11-13: at 20 mm, lifting
#                     first, the held block touched the tower twice)
CARRY_MARGIN = 0.012  # m: the held block keeps this far from every scanned block on the way to the top
INSERT_OUT = 0.25 * 0.150  # m: (operator, 2026-11-13) the block is set down 75 % onto its slot, the gripped end sticking out by this much so
#                           the fingers stay outside the tower; then let go and pushed in with the closed fingers
FINGER_HALF = 0.010  # m: half the closed fingers' extent along the block when pushing its end face
PUSH_IN_PROUD = 0.002  # m: pushed in to this much short of flush
PUSH_FINGERS = 0.004  # m: fingers "closed" for a push: 4 mm apart, not pressed on each other (2026-11-17: closed to 0 mm and left so, the hand
#                       reached 56 C and dropped off the controller)
PUSH_IN_FORCE = 10.0  # N: the push-in stops on this force deviation
GRASP_TILTS = (0, 10, 20, 30, 40, 50, 60, 70, 80, 90)  # deg from vertical; 90 = horizontal from the far side, the camera facing the end
#                     marker (operator, 2026-11-13: no clear view from above is needed when the marker and the end's depth are seen)
ALIGN_TOL = 0.005  # m: a stacked block is centred along its length to within this (operator, 2026-11-13; the depth reads the ends to ~3-4 mm: at 3 mm it pushed back and forth, marker 63)
MAX_OVERHANG = 0.010  # m: a block set down next to one neighbour may reach this far past the layer below's edge (2026-11-17)
MIN_SET_GAP = 0.008  # m: never set down nearer its neighbour than this (2026-11-14: at 6 mm it came down on the neighbour's edge)
ROW_PUSH_FORCE = 10.0  # N: the held slide pushing the row on (twostep.ROW_PUSH_STOP_N)
HELD_SLIDE_FORCE = 5.0  # N within GUARD_WINDOW: the held block has met its neighbour (2026-11-17, operator: close the gap before letting go)
SIDE_GAP = 0.015  # m: next to one neighbour the block is set down this much further from it than the slot spacing, then pushed sideways onto
#                   it (2026-11-14, marker 51: at 6 mm the block came down with its edge on the neighbour, ~2 cm off: grip and twist errors)
CARRY_ABOVE = 0.080  # m: the fingertips this far above the tower's top surface while carrying
PLACE_FORCE = 6.0
SLIDE_GAP = 0.021  # m: a block set down next to another lands this much further out (one finger, 15.7 mm at the pads, must fit between),
#                    then is slid in with the closed fingers to the usual 1 mm (2026-11-12: the finger hit the stacked block next to the slot)  # N: the lowering stops on this force deviation (the block sits on the layer below)


class NeighbourOut(Exception):
    """The look after the push saw a neighbour out of place: the driver rescans and decides (take it out first, or pull the target)."""

    def __init__(self, flagged):
        super().__init__(f"neighbour(s) out of place: {flagged}")
        self.flagged = flagged


class TwoStep(Calibrator):
    # the free-space planner keeps 5 cm from the tower instead of 10 (2026-11-12: the far-side grasp needs the hand next to the tower, and
    # at 10 cm the hand-over point for the straight approach was out of the arm's reach); the straight lines are checked against the model
    TOWER_PAD = 0.05

    def __init__(self, args):
        super().__init__(args)
        from dataclasses import replace

        # the gripper's planning world: no padding round the tower, 12 mm clearance from everything, fingers open (the free-space moves of
        # the far-side grasp, the carry and the looks; straight lines are checked in the 3 mm stroke world)
        base = demo20.SurveyConfig.from_dict(json.loads((ROOT / "configs" / "survey-real.json").read_text()))
        meta = json.loads((ROOT / "results" / "tool-view" / "tool_scene.json").read_text())
        scene = demo20.load_scene(ROOT / "results" / "tool-view" / "scene_top.npz", self.D, meta["marker_mm"])
        scene.top_center = np.array(meta["top_center_base_m"])
        boxes, _ = demo20.obstacle_boxes(scene, tower_xy=self.state["tower"]["center_base_xy_m"])
        from fr_jenga.toolgrasp import tool_area_boxes

        self.grip_world, _ = demo20.build_world(base, self.state, [*boxes, *tool_area_boxes(ROOT, self.D, with_scene=False)], 0.012,
                                                hand=replace(base.hand, tool=True, gripper_width=0.080,
                                                             tool_axis=(1.0, 0.0, 0.0) if self.tool_grip == "side" else (0.0, 0.0, 1.0)),
                                                marker_ids=self.marker_ids)
        self.grip_world.set_tool_state("standing")

    def grip_plan(self, q0, q1, title, timeout=10, accept=None):
        """OMPL in the gripper's world; ``accept(path)`` an extra test (the held block's clearance), other seeds when it fails."""
        from fr_jenga.dual import build_trajectory, validate_trajectory
        from fr_jenga.planner import plan_path_ompl

        for k in range(6 if accept else 4):
            path = plan_path_ompl(self.grip_world, q0, q1, timeout=timeout, seed=31 + 7 * k, check_resolution=0.003)
            if path is not None and not validate_trajectory(self.grip_world, build_trajectory(path, self.arm.speed, self.arm.accel)) \
                    and (accept is None or accept(path)):
                return path
        return None
    # ------------------------------------------------------------------ kinematics
    def tcp_ik(self, tcp, R_WH, seed):
        """Joints with the fingertip centre at ``tcp`` (base frame) and the hand rotation ``R_WH``."""
        cam = self.world.config.camera
        R_WF = R_WH @ push19.R_FH.T
        p_F = np.asarray(tcp) - TCP_OFF * R_WH[:, 2]
        return push19.precise_ik(self.world, p_F + R_WF @ np.asarray(cam.mount_position) + self.base_pos, R_WF @ cam.mount_rotation(), seed)

    def tcp_line(self, p0, p1, R0, R1, seed, world=None, check=True):
        """Joint samples every millimetre of a straight fingertip line from p0 to p1, the hand turning from R0 to R1 about z. None if the IK
        breaks or (``check``) the arm or hand touches anything in ``world`` (default: the stroke world: no padding, target block left out)."""
        world = world or self.stroke_world
        yaw0, yaw1 = math.atan2(R0[1, 0], R0[0, 0]), math.atan2(R1[1, 0], R1[0, 0])
        dyaw = (yaw1 - yaw0 + math.pi) % (2 * math.pi) - math.pi
        # one sample per millimetre of travel and per half degree of turn (a turn in place has no length)
        n = max(2, int(np.linalg.norm(np.asarray(p1) - np.asarray(p0)) / 0.001) + 1, int(abs(dyaw) / math.radians(0.5)) + 1)
        qs, q_prev = [], seed
        for k in range(n):
            f = k / (n - 1)
            Rz = np.array([[math.cos(f * dyaw), -math.sin(f * dyaw), 0], [math.sin(f * dyaw), math.cos(f * dyaw), 0], [0, 0, 1.0]])
            q = self.tcp_ik(np.asarray(p0) + f * (np.asarray(p1) - np.asarray(p0)), Rz @ R0, q_prev)
            if q is None or np.max(np.abs(q - q_prev)) > (0.02 if k else 0.6):
                return None
            qs.append(q)
            q_prev = q
        qs = np.array(qs)
        if check and any(world.collisions(qs[i]) for i in range(0, len(qs), 4)):
            return None
        return qs

    def move_line(self, qs, v, a, label, force_limit=None, stop_on_force=False):
        """Execute joint samples of a straight line (1 mm apart). Timing reflexes resume from where the arm stopped (run_line); with
        ``stop_on_force`` a force deviation ends the move where it is (a guarded move)."""
        spl = CubicSpline(np.arange(len(qs)) * 0.001, qs, axis=0)
        L = (len(qs) - 1) * 0.001
        if force_limit is None:
            return self.run_line(spl, 0.0, L, v, a, label)
        s_t = push19.speed_profile(L, v, a)
        try:
            return self.arm.run([], label, tower=True, force_limit=force_limit, traj=Trajectory(spl(s_t), [0, len(s_t) - 1]), validate=False,
                                force_stop_ok=stop_on_force)
        except RuntimeError as exc:  # 2026-11-13: a force stop can come back as "aborted, force estimate deviated": it is still a stop
            if not (stop_on_force and "force estimate deviated" in str(exc)):
                raise
            time.sleep(0.3)
            if self.live:
                self.arm.q = np.array(self.arm.real_state()["q"])
            return dict(label=label, stopped_by_force=True, reason=str(exc).split("aborted, ")[-1])

    def goto_safe(self, q, label):
        """(operator, 2026-11-14: the look after the push came very close to the stacked tower, maybe touching it with the cable; "always
        consider the stacked tower and behave the same") A free move to a LOOK pose planned like every other free move: the padded tower
        (TOWER_PAD, stacked layers included) and 25 mm clearance. Only when the arm starts inside that margin (it just worked at the tower)
        does it fall back to the gripper's world."""
        try:
            path = self.plan(np.asarray(self.arm.q, float), np.asarray(q, float), label, seed=9)
        except RuntimeError as exc:
            if not self.world.collisions(np.asarray(self.arm.q, float)):
                raise
            print(f"{label}: the arm starts inside the padded tower zone: planning in the gripper's world ({str(exc)[:80]})", flush=True)
            return self.goto(q, label)
        self.run(path, label)

    def goto(self, q, label):
        """Free-space move in the gripper's world (no tower padding, 12 mm clearance)."""
        path = self.grip_plan(self.arm.q, q, label)
        if path is None and self.in_tool_box_only(self.arm.q):
            # (2026-11-13) the arm stands in the tool's keep-out margin (a scan tour can end there): step out of it first, checked against
            # everything but the margin box, then plan on from there
            esc = self.tool_box_escape(np.asarray(self.arm.q, float), np.asarray(q, float))
            rest = None if esc is None else self.grip_plan(esc, q, label)
            if rest is not None:
                print(f"{label}: the arm starts inside the tool's margin box: stepping out of it first", flush=True)
                path = [np.asarray(self.arm.q, float), *rest]
        start_hits = self.grip_world.collisions(np.asarray(self.arm.q))
        robot_part = lambda nm: nm.strip().startswith(("fr3_", "body:fh_", "fh_"))  # noqa: E731
        if path is None and start_hits and all(all(robot_part(x) for x in h.split(" / ")) for h in start_hits):
            # (2026-11-17, after a push-in with the closed fingers: 'fr3_link5_collision / body:fh_hand') the arm was stopped in a pose the
            # planner's own link-to-link margin rejects; the robot itself drove it there. Plan out ignoring exactly those pairs; the tower,
            # the table and every other pair stay checked
            base_col, allowed = self.grip_world.collisions, set(start_hits)
            self.grip_world.collisions = lambda qq, _b=base_col: [h for h in _b(qq) if h not in allowed]
            try:
                path = self.grip_plan(self.arm.q, q, label)
            finally:
                del self.grip_world.collisions
            if path is not None:
                print(f"{label}: the start pose is inside the planner's link-to-link margin ({start_hits[:2]}): planned out ignoring that pair",
                      flush=True)
        if path is None:
            raise RuntimeError(f"{label}: no collision-free path (gripper world; start touches {self.grip_world.collisions(np.asarray(self.arm.q))[:3]}, "
                               f"goal touches {self.grip_world.collisions(np.asarray(q))[:3]})")
        self.run(path, label, validate=False)

    def down_rotation(self, close_axis):
        """Hand pointing down, fingers closing along the horizontal ``close_axis``."""
        y = np.array([close_axis[0], close_axis[1], 0.0])
        y /= np.linalg.norm(y)
        return np.column_stack([np.cross(y, [0, 0, -1.0]), y, [0, 0, -1.0]])

    # ------------------------------------------------------------------ looking
    def depth_points(self, frames=6, T_fc=None):
        """Depth points of the current view in the base frame (raw hand-eye: downward views; ``T_fc`` another hand-eye, the corrected one for
        side views)."""
        T_bc = flange_T_base(self.world, self.arm.q) @ (self.T_fc_raw if T_fc is None else T_fc)
        K = self.cam.K
        zs = []
        for _ in range(frames):
            _, d = self.cam.read_rgbd()
            zs.append(np.nan_to_num(d))
        z = np.median(np.array(zs), axis=0)
        v, u = np.nonzero((z > 0.1) & (z < 1.0))
        zz = z[v, u]
        P = np.column_stack([(u - K[0, 2]) / K[0, 0] * zz, (v - K[1, 2]) / K[1, 1] * zz, zz])
        return P @ T_bc[:3, :3].T + T_bc[:3, 3]

    def camera_down_pose(self, target, dists=(0.30, 0.25, 0.20, 0.17), tilts=(0, 20, 35, 50)):
        """Joints with the camera looking at ``target`` (base frame) from above: straight down first, then tilted back towards the robot (the
        camera nearer the robot, looking down and away from it), at the given distances; the solution closest to the current pose wins among
        the first (tilt, distance) that has one."""
        target = np.asarray(target, float)
        away = np.array([target[0], target[1], 0.0])
        away = away / (np.linalg.norm(away) or 1.0)
        rng = np.random.default_rng(4)
        for tilt in np.radians(tilts):
            v = math.sin(tilt) * away + math.cos(tilt) * np.array([0, 0, -1.0])  # viewing direction
            x0 = np.cross(v, [0, 0, 1.0]) if tilt > 1e-6 else np.array([1.0, 0, 0])
            x0 /= np.linalg.norm(x0)
            for dist in dists:
                p = target - v * dist + self.base_pos
                best = None
                for roll in np.radians(np.arange(0, 360, 30)):
                    x = math.cos(roll) * x0 + math.sin(roll) * np.cross(v, x0)
                    R = np.column_stack([x, np.cross(v, x), v])
                    # also from home and from above the tool (2026-11-13: after a scan the arm stood at the last viewpoint and no seed near it
                    # reached a view of the 21-level top, while the same view was found from above the tool)
                    anchors = [self.arm.q, np.array([0, -0.3, 0, -2.0, 0, 1.8, 0.785]), np.array(self.pick["q_pre"])]
                    for seed in [*anchors, *[a + rng.normal(0, 0.3, 7) for a in anchors for _ in range(2)]]:
                        q = self.world.solve_ik(p, R, [seed])
                        if q is not None and not self.world.collisions(q):
                            c = float(np.max(np.abs(q - self.arm.q)))
                            if best is None or c < best[0]:
                                best = (c, q)
                            break
                if best is not None:
                    return best[1]
        raise RuntimeError(f"no pose looking down at {np.round(1000 * target, 0).tolist()} mm")

    def camera_face_poses(self, target, n, dists=(0.28, 0.24, 0.32, 0.20), elevs=(35, 50, 65, 80), limit=4):
        """Joints with the camera outside a tower face (outward normal ``n``) looking back at ``target``, from ``elevs`` degrees above the
        horizontal at ``dists`` m: up to ``limit`` collision-free solutions [(q, elevation deg, distance m)], best first (each the closest to
        the current pose for its elevation and distance). precise_ik, not the scan's IK: that one refuses postures over 1.8 rad from its home,
        and every look at a far face is one (2026-11-14: 9 of 38 faces had a pose with it). Checked in the padded planning world (operator,
        2026-11-14: in the gripper's 12 mm world the look came very close to the stacked tower); a face without such a pose gets a rescan."""
        target = np.asarray(target, float)
        n = np.array([n[0], n[1], 0.0]) / np.linalg.norm(n[:2])
        rng = np.random.default_rng(5)
        anchors = [self.arm.q, np.array([0, -0.3, 0, -2.0, 0, 1.8, 0.785]), np.array(self.pick["q_pre"])]
        seeds = [*anchors, *[a + rng.normal(0, 0.5, 7) for a in anchors for _ in range(3)]]
        out = []
        for el in np.radians(elevs):
            v = -math.cos(el) * n + math.sin(el) * np.array([0, 0, -1.0])  # viewing direction: back at the face and down
            x0 = np.cross(v, [0, 0, 1.0])
            x0 /= np.linalg.norm(x0)
            for dist in dists:
                p = target - v * dist + self.base_pos
                best = None
                for roll in np.radians(np.arange(0, 360, 45)):
                    x = math.cos(roll) * x0 + math.sin(roll) * np.cross(v, x0)
                    R = np.column_stack([x, np.cross(v, x), v])
                    for seed in seeds:
                        q = push19.precise_ik(self.world, p, R, seed, tol_p=5e-4, tol_r=5e-3, iters=150)
                        if q is not None and not self.world.collisions(q):
                            c = float(np.max(np.abs(q - self.arm.q)))
                            if best is None or c < best[0]:
                                best = (c, q)
                            break
                if best is not None:
                    out.append((best[1], math.degrees(el), dist))
                    if len(out) >= limit:
                        return out
                    break  # the next elevation (a different view), not another distance of this one
        return out

    def neighbour_look_before(self, marker):
        """(2026-11-16) The first of the two same-pose looks at the far face: before the tool is picked up and the block probed. Kept in
        self.nb_before = (joints, depth, camera pose); None when no look pose keeps the usual margin from the tower."""
        self.nb_before = None
        face0, n, _, _ = self.face_of(marker ^ 1)
        h = self.state["tower"]["layer_height_m"]
        target = face0 + n * 0.02 + np.array([0, 0, 0.5 * h])
        for q, el, dist in self.camera_face_poses(target, n):
            try:
                self.goto_safe(q, f"look at the far face before the push ({dist * 100:.0f} cm, {el:.0f} deg down)")
            except RuntimeError as exc:
                if "reflex" in str(exc):
                    raise
                continue
            if self.live:
                time.sleep(0.5)
                zs = [np.nan_to_num(self.cam.read_rgbd()[1]) for _ in range(6)]
                T_bc = flange_T_base(self.world, self.arm.q) @ self.T_fc_cor
                self.nb_before = (np.array(q, float), np.median(np.array(zs), axis=0), T_bc)
            else:
                self.nb_before = (np.array(q, float), None, None)
            print(f"far face seen before the push ({dist * 100:.0f} cm, {el:.0f} deg down)", flush=True)
            return
        print("no look at the far face before the push: the check after it compares with the scan", flush=True)

    def neighbour_check(self, marker, expected_out):
        """(operator, 2026-11-13: marker 71's push dragged 76/77 out over the far face; "after pushing, check the push layer and the layers
        above and below") After the push, the tool back: the camera looks at the face the block sticks out of; depth that no scanned block
        explains on layers L-1..L+2 = a neighbour came out (fr_jenga.neighbours). Returns the flagged neighbours ([] = none; None = no pose to
        look from, nothing checked). The points are kept in results/two-step/neighbour_looks for offline tests."""
        from fr_jenga import neighbours as NB

        face0, n, _, block = self.face_of(marker ^ 1)  # the far end face as scanned; n out of the tower
        h = self.state["tower"]["layer_height_m"]
        target = face0 + n * 0.02 + np.array([0, 0, 0.5 * h])  # just outside the face, between the target's layer and the one above
        before = getattr(self, "nb_before", None)
        if before is not None:
            try:
                self.goto_safe(before[0], "look at the far face again (the same joints as before the push)")
                if not self.live:
                    return []
                time.sleep(0.5)
                zs = [np.nan_to_num(self.cam.read_rgbd()[1]) for _ in range(6)]
                dep = np.median(np.array(zs), axis=0)
                T_bc = flange_T_base(self.world, self.arm.q) @ self.T_fc_cor
                if before[1] is not None and np.max(np.abs(np.asarray(self.arm.q) - before[0])) < 0.01:
                    r = NB.check_diff(before[1], dep, self.cam.K, T_bc, self.state, marker // 2, n, expected_out, cam=T_bc[:3, 3])
                    keep = ROOT / "results" / "two-step" / "neighbour_looks"
                    keep.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(keep / f"{time.strftime('%Y%m%d-%H%M%S')}-m{marker}-diff.npz", before=before[1].astype(np.float32),
                                        after=dep.astype(np.float32), K=self.cam.K, T_bc=T_bc, marker=marker, expected_out=expected_out,
                                        state=str(self.args.state))
                    print(f"neighbour check (before/after): {r['closer_px']} pixels came nearer; " + (", ".join(
                        f"block {f['block']} (markers {'/'.join(map(str, f['markers']))}, layer {f['layer']}) {f['out_mm']:.0f} mm out of place "
                        f"({f['area_cm2']:.1f} cm2)" for f in r["flagged"]) or "no neighbour out of place"), flush=True)
                    return r["flagged"]
            except RuntimeError as exc:
                if "reflex" in str(exc):
                    raise
                print(f"  the before/after look failed ({str(exc)[:80]}): the check against the scan", flush=True)
        reached = None
        for q, el, dist in self.camera_face_poses(target, n):
            try:
                self.goto_safe(q, f"look at the far face ({dist * 100:.0f} cm, {el:.0f} deg down)")
            except RuntimeError as exc:
                if "reflex" in str(exc):  # stopped on the way (timing): never go on from an unplanned place close to the tower
                    raise
                print(f"  {exc}; the next view", flush=True)
                continue
            reached = (el, dist)
            break
        if reached is None:
            # no look that keeps the usual margin from the tower: the full scan instead (it plans with the padded tower), the driver decides
            print("neighbour check: no look pose with the usual margin from the tower: a full rescan instead", flush=True)
            return [dict(block=-1, markers=[], layer=-1, slot=-1, area_cm2=0.0, out_mm=0.0, note="no look pose: rescan")]
        if not self.live:
            return []
        time.sleep(0.5)
        T_bc = flange_T_base(self.world, self.arm.q) @ self.T_fc_cor
        zs = [np.nan_to_num(self.cam.read_rgbd()[1]) for _ in range(6)]
        dep = np.median(np.array(zs), axis=0)
        P = NB.depth_to_points(dep, self.cam.K, T_bc)
        bid = marker // 2
        r = NB.check(P, self.state, bid, n, expected_out, cam=T_bc[:3, 3])
        keep = ROOT / "results" / "two-step" / "neighbour_looks"
        keep.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(keep / f"{time.strftime('%Y%m%d-%H%M%S')}-m{marker}.npz", depth_m=dep.astype(np.float32), K=self.cam.K, T_bc=T_bc,
                            q=np.array(self.arm.q), marker=marker, expected_out=expected_out, state=str(self.args.state))
        print(f"neighbour check: {r['points']} depth points near layers {block['layer'] - 1}..{block['layer'] + 2}, {r['unexplained']} not explained "
              f"by the scan; " + (", ".join(f"block {f['block']} (markers {'/'.join(map(str, f['markers']))}, layer {f['layer']}) "
                                            f"{f['out_mm']:.0f} mm out of place ({f['area_cm2']:.1f} cm2)" for f in r["flagged"]) or "no neighbour out of place"),
              flush=True)
        return r["flagged"]

    def layer_frame(self, layer):
        """(along, across) of a layer. (operator, 2026-11-14: "the upper blocks are a bit rotated, not perfectly straight ... place it a bit
        diagonally if it requires") With blocks scanned in the layer, it follows their mean heading (within 20 deg of the nominal one; the
        tower is twisted ~3 deg); an empty layer follows the layer below it the same way, else the nominal direction."""
        t = self.state["tower"]
        yaw0 = math.radians(t["yaw_deg"])
        yaw = yaw0 + (layer % 2) * math.pi / 2
        for ref, turn in ((layer, 0.0), (layer - 1, math.pi / 2)):
            offs = []
            for b in self.state["blocks"].values():
                if b["layer"] == ref:
                    dv = (math.radians(b["yaw_deg"]) + turn - yaw + math.pi / 2) % math.pi - math.pi / 2
                    offs.append(dv)
            if offs and max(abs(o) for o in offs) < math.radians(20):
                yaw = yaw + float(np.mean(offs))
                break
        along = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        across = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        return along, across

    def slot_axis(self, layer):
        """Unit vector (base frame) in which the slot number grows in this layer, as the reconstruction numbers them. (2026-11-13: in odd
        layers the scan numbers the slots towards -across; slot_centre assumed +across, so with two blocks in layer 19 the 'free slot 0'
        came out on top of marker 63.) The reconstruction's rule (calibration.state_scene): even layers along the tower's y axis (+across),
        odd layers along its x axis (-across)."""
        _, across = self.layer_frame(layer)
        return across if layer % 2 == 0 else -across

    def slot_centre(self, layer, slot):
        """Base-frame centre of a slot: from the blocks the scan saw in that layer, else from the tower centre. Across the layer it is one
        block width from the NEAREST block in the layer (2026-11-13: marker 63 lay 35 mm from marker 83, not 26; the layer's average put the
        free slot 0 nearly on marker 83); along the blocks it is their mean."""
        t = self.state["tower"]
        h = t["layer_height_m"]
        along, _ = self.layer_frame(layer)
        across = self.slot_axis(layer)
        gap = BLOCK_W + 0.001
        members = [b for b in self.state["blocks"].values() if b["layer"] == layer]
        c0 = np.array(t["center_base_xy_m"])
        if members:
            near = min(abs(b["slot"] - slot) for b in members)
            rel = [np.array(b["position_base_m"][:2]) - c0 for b in members]
            a = float(np.mean([r @ along[:2] for r in rel]))
            c = float(np.mean([r @ across[:2] + (slot - b["slot"]) * gap for r, b in zip(rel, members) if abs(b["slot"] - slot) == near]))
            xy = c0 + a * along[:2] + c * across[:2]
        else:
            xy = c0 + across[:2] * (slot - 1) * gap
        return np.array([xy[0], xy[1], t["table_z_m"] + (layer + 0.5) * h])

    def top_look(self):
        """Camera 30 cm above the tower top looking down: which slots of the top layer hold a block (depth at the slot centres), the measured top
        surface. Returns (layer, slot, centre) where the block goes, and the measured surface it will sit on."""
        t = self.state["tower"]
        h = t["layer_height_m"]
        top = max(b["layer"] for b in self.state["blocks"].values())
        z_top = t["table_z_m"] + (top + 1) * h
        c = np.array(t["center_base_xy_m"])
        P = None
        try:
            q = self.camera_down_pose(np.array([c[0], c[1], z_top]))
        except RuntimeError:
            # (2026-11-13) with layer 20 the top is 653 mm above the base: no camera pose 17-30 cm above it is reachable. The scan is fresh
            # (taken after every round), so its view of the top layer is used, as in a dry run
            q = None
            print(f"  top look: no reachable pose above the top ({1000 * z_top:.0f} mm): using the scan's view of the top layer", flush=True)
        if q is not None:
            self.goto_safe(q, "above the tower top")
            time.sleep(0.5)
            P = self.depth_points() if self.live else None
        along, across = self.layer_frame(top)
        taken, surf = {}, {}
        for s in (0, 1, 2):
            sc = self.slot_centre(top, s)
            if P is None:  # dry run: the scan's view
                taken[s] = any(b["layer"] == top and b["slot"] == s for b in self.state["blocks"].values())
                continue
            rel = P[:, :2] - sc[:2]
            m = (np.abs(rel @ along[:2]) < 0.050) & (np.abs(rel @ across[:2]) < 0.015)
            zs = P[m, 2]
            if len(zs) < 50:
                taken[s] = any(b["layer"] == top and b["slot"] == s for b in self.state["blocks"].values())
                print(f"  top look: slot {s}: too few depth points ({len(zs)}), using the scan", flush=True)
                continue
            zm = float(np.median(zs))
            taken[s] = zm > z_top - h / 2
            surf[s] = zm
            print(f"  top look: layer {top} slot {s}: surface at {1000 * zm:.0f} mm ({'taken' if taken[s] else 'free'}; a block's top is at "
                  f"{1000 * z_top:.0f} mm)", flush=True)
        free = [s for s in (1, 0, 2) if not taken[s]]
        if free:
            layer, slot = top, free[0]
        else:
            layer, slot = top + 1, 1
        pc = getattr(self, "place_choice", None)
        if pc and int(pc.get("layer", -1)) == layer and int(pc["slot"]) != slot and (layer > top or int(pc["slot"]) in free):
            print(f"  top look: the twin's choice, slot {pc['slot']}, is free too: placing there", flush=True)
            slot = int(pc["slot"])
        elif pc and int(pc.get("layer", -1)) != layer:
            print(f"  top look: the twin placed it on layer {pc.get('layer')}, the look says layer {layer}: following the look", flush=True)
            self.place_choice = None
        centre = self.slot_centre(layer, slot)
        # the height from the surface it will sit on, as measured (2026-11-12: the top read 553-555 mm, the nominal lattice 560: the block
        # was let go 5 mm high); a new layer sits on the measured top, a filled slot beside blocks whose tops were measured
        on = [surf[k] for k in surf if taken[k]]
        if on:
            centre[2] = (float(np.median(on)) + h / 2) if layer > top else (float(np.median(on)) - h / 2)
        # 2026-11-13: the scan wins where it has blocks to go by. From 30 cm the depth read the tops ~7 mm low (marker 91: 584 mm, scanned
        # 591 mm; the scan's layers are 31 mm apart as they should be), which put the planned lowering inside the scanned blocks
        same = [b["position_base_m"][2] for b in self.state["blocks"].values() if b["layer"] == layer]
        below = [b["position_base_m"][2] for b in self.state["blocks"].values() if b["layer"] == layer - 1]
        if same or below:
            z_scan = float(np.median(same)) if same else float(np.median(below)) + h
            print(f"place height: {1000 * z_scan:.0f} mm from the scan (depth gave {1000 * centre[2]:.0f} mm)", flush=True)
            centre[2] = z_scan
        print(f"place: layer {layer} slot {slot}{' (a new layer)' if layer > top else ''}, centre {np.round(1000 * centre, 0).tolist()} mm", flush=True)
        self.place_taken = set() if layer > top else {k for k in taken if taken[k]}
        return layer, slot, centre

    def look_far(self, marker_far, expected_out):
        """The far end face's marker, live, with the block pushed ``expected_out`` out: (face centre, outward normal along the block axis)."""
        face, n, d, block = self.face_of(marker_far)
        face = face + n * expected_out
        centre = face + n * LOOK_DIST
        sols, rng = [], np.random.default_rng(3)
        down = np.array([0.0, 0.0, -1.0])
        for roll in (0.0, 90.0, 180.0, 270.0):
            right = np.cross(down, d)
            R0 = np.column_stack([right, down, d])
            cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
            R = R0 @ np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
            for _ in range(12):
                q = self.world.solve_ik(centre + self.base_pos, R, [self.arm.q + rng.normal(0, 0.3, 7)])
                if q is not None and not self.world.collisions(q):
                    sols.append(q)
        if not sols:
            raise RuntimeError(f"no pose looking at the far end (marker {marker_far})")
        q_look = min(sols, key=lambda q: float(np.max(np.abs(q - self.arm.q))))
        self.goto(q_look, f"look at marker {marker_far}")
        time.sleep(0.6)
        if not self.live:
            return face, n
        found = self.locate(marker_far, demo20.TOWER_MARKER_MM, self.T_fc_cor)
        if found is None:
            raise RuntimeError(f"marker {marker_far} (far end) not seen")
        c_obs = found[0]
        out = float((c_obs - (face - n * expected_out)) @ n)
        print(f"far end marker {marker_far}: {1000 * out:.0f} mm out of the tower (expected {1000 * expected_out:.0f})", flush=True)
        if not 0.5 * expected_out < out < 1.5 * expected_out:
            raise RuntimeError(f"the block is {1000 * out:.0f} mm out, not {1000 * expected_out:.0f}: not grasping")
        return c_obs, n

    def measure_far_marker(self, marker_far, face0, n, expected_out):
        """The far end face's marker, live (stereo inside its quad): (face centre, how far it is out), or None if it is not read."""
        if not self.live:
            return None
        found = self.locate(marker_far, demo20.TOWER_MARKER_MM, self.T_fc_raw)
        if found is None:
            print(f"far end marker {marker_far} not read from here", flush=True)
            return None
        c = found[0]
        far = float((c - face0) @ n)
        lat = float((c - face0) @ np.array([-n[1], n[0], 0.0]))
        print(f"far end marker {marker_far}: the block is {1000 * far:.0f} mm out (expected {1000 * expected_out:.0f}), {1000 * lat:+.0f} mm "
              f"sideways, end face centre at {1000 * c[2]:.0f} mm (scan {1000 * face0[2]:.0f})", flush=True)
        if abs(far - expected_out) > 0.020 or abs(lat) > 0.015 or abs(c[2] - face0[2]) > 0.010:
            raise RuntimeError("the protruding block is not where it should be: not grasping")
        return c, far

    def measure_protrusion(self, face0, n, expected_out):
        """From the pre-grasp pose (camera looking down at the protruding part): the block's top face outside the tower in the depth image ->
        (far end centre at mid-height, how far it is out). ``face0`` is the far end face before the push (from the scan). None in a dry run."""
        if not self.live:
            return None
        h = self.state["tower"]["layer_height_m"]
        P = self.depth_points(6)
        rel = P - face0
        along = rel @ n
        across = rel @ np.array([-n[1], n[0], 0.0])
        top = face0[2] + h / 2
        m = (np.abs(P[:, 2] - top) < 0.008) & (along > 0.005) & (along < expected_out + 0.040) & (np.abs(across) < 0.045)
        if m.sum() < 200:
            raise RuntimeError(f"the protruding block is not seen from above ({int(m.sum())} depth points on its top face)")
        far = float(np.percentile(along[m], 98))
        lat = float(np.median(across[m]))
        z = float(np.median(P[m, 2]))
        print(f"protruding block seen from above: {1000 * far:.0f} mm out (expected {1000 * expected_out:.0f}), {1000 * lat:+.0f} mm sideways, "
              f"top at {1000 * z:.0f} mm (expected {1000 * top:.0f}); {int(m.sum())} points", flush=True)
        if abs(far - expected_out) > 0.020 or abs(lat) > 0.015 or abs(z - top) > 0.008:
            raise RuntimeError("the protruding block is not where it should be: not grasping")
        centre = face0 + n * far + np.array([-n[1], n[0], 0.0]) * lat
        centre[2] = z - h / 2
        return centre, far

    def grasp_rotation(self, n, tilt_deg, sgn):
        """Fingers closing horizontally across the block (axis n), the hand tilted ``tilt_deg`` outward: its body leans away from the tower face
        (2026-11-12: straight down, the hand and camera hit the blocks above a block only 61 mm out)."""
        th = math.radians(tilt_deg)
        z = -n * math.sin(th) - np.array([0, 0, 1.0]) * math.cos(th)
        y = sgn * np.array([-n[1], n[0], 0.0])
        return np.column_stack([np.cross(y, z), y, z])

    def plan_grasp(self, face, n, pull_len, accept=None, short_check=True):
        """The cheapest collision-free grasp of the far end at ``face`` (centre of the protruding end face): tilt, pad position, camera side and
        arm posture searched; returns (R, g_in, q_way, approach line, descent, pull line, grasp point, tilt) or None."""
        rng = np.random.default_rng(0)
        home = np.array([0, -0.3, 0, -2.0, 0, 1.8, 0.785])
        seeds = [self.arm.q, home, *[home + rng.normal(0, 0.6, 7) for _ in range(40)]]
        best = None
        why, cands = {}, []
        for tilt in GRASP_TILTS:
            for g_in in (G_IN, 0.020):
                grasp = face - n * g_in + np.array([0, 0, Z_UP])
                for sgn in (1.0, -1.0):
                    R = self.grasp_rotation(n, tilt, sgn)
                    # every arm posture the seeds give, until one does the descent and the pull (2026-11-13, marker 101: the first posture
                    # found failed both lines for every tilt, while the reach check, with other seeds, had found one)
                    found, tried, seen = None, 0, []
                    for sd in seeds:
                        q_g = self.tcp_ik(grasp, R, sd)
                        if q_g is None or self.stroke_world.collisions(q_g) or any(np.max(np.abs(q_g - s)) < 0.05 for s in seen):
                            continue
                        seen.append(q_g)
                        tried += 1
                        pre = grasp - R[:, 2] * 0.06  # 6 cm back along the fingers
                        down_rev = self.tcp_line(grasp, pre, R, R, q_g)  # planned from the grasp outwards: this posture is kept
                        if down_rev is None or not self.arm_clear(down_rev):
                            why["descent line"] = why.get("descent line", 0) + 1
                            continue
                        pull = self.tcp_line(grasp, grasp + n * pull_len, R, R, q_g)
                        if pull is None or not self.arm_clear(pull):  # (2026-11-16) the arm's links 12 mm from the tower all along
                            why["pull line"] = why.get("pull line", 0) + 1
                            continue
                        found = (q_g, down_rev, pull, pre)
                        break
                    if found is None:
                        if not tried:
                            why["grasp pose"] = why.get("grasp pose", 0) + 1
                        continue
                    q_g, down_rev, pull, pre = found
                    q_pre = down_rev[-1]
                    if self.grip_world.collisions(q_pre):
                        why["pre-grasp pose too close"] = why.get("pre-grasp pose too close", 0) + 1
                        continue
                    # margin for a block that comes out short (2026-11-13, marker 91: pushed 55 mm instead of 61; the untilted hand's palm then
                    # met the top layer on the way down to the block as seen): the descent from this pre-grasp pose to a grasp SHORT_OUT closer
                    # to the tower must be clear as well
                    g_s = grasp - n * SHORT_OUT
                    robust = self.tcp_line(pre, g_s, R, R, q_pre) is not None
                    if short_check and not robust:
                        why["no margin for a short push"] = why.get("no margin for a short push", 0) + 1
                    cands.append((tilt, float(np.max(np.abs(q_pre - self.arm.q))), (R, g_in, q_pre, None, down_rev[::-1], pull, grasp, float(tilt)), robust))
        cands = [c[:3] for c in sorted(cands, key=lambda c: (not c[3], c[0], c[1]))]  # with margin first, then the least tilt
        for tilt, cost, c in cands[:10]:  # plan the free-space move to its pre-grasp pose
            # ``accept``: the rest of the job must work from this grasp too (the carry to the top), else the next candidate (2026-11-13, marker
            # 73: the best grasp had no carry while another one had; the reach check had found that one)
            if accept is not None and not accept(c):
                why["no carry from this grasp"] = why.get("no carry from this grasp", 0) + 1
                continue
            path = self.grip_plan(self.arm.q, c[2], "to the pre-grasp pose")
            if path is not None:
                return (c[0], c[1], path, None, *c[4:])
            why["no free path to the pre-grasp pose"] = why.get("no free path to the pre-grasp pose", 0) + 1
        print(f"  grasp search failed: {why} ({len(cands)} candidate grasps)", flush=True)
        return None

    def already_out(self, marker):
        """How far (m) the block already sticks out on the far side (pushed in from this marker's face), from the scan; 0 for a block in place,
        NEGATIVE for one whose far end is short of flush (2026-11-13, marker 91: stacked 9 mm proud on the robot's side; clamped to 0, the push
        left it 51 mm out instead of 61 and no grasp fitted)."""
        _, n, _, blk = self.face_of(marker)
        c = np.array(self.state["tower"]["center_base_xy_m"])
        return float(-(np.array(blk["position_base_m"][:2]) - c) @ n[:2])

    def push_options(self, marker):
        """[(total protrusion fraction, push distance m from the scanned face)] to try in turn: 40 % first, down to 30 %."""
        L, out0 = extraction.BLOCK_LENGTH, self.already_out(marker)
        opts = []
        for f in PUSH_FRACTIONS:
            push = max(f * L - out0, 0.012)
            if not opts or push < opts[-1][1] - 1e-4:
                opts.append(((out0 + push) / L, push))
        return opts

    FREE_PATH_SEEDS, FREE_PATH_TIMEOUT = (6, 17), 4.0  # --reach-thorough: (6, 17, 23, 31, 47, 59), 20 s (2026-11-18, marker 19: found on the 10th 20 s try)

    def free_path_ok(self, q_way, timeout=None):
        """(2026-11-16, marker 23: the push line planned but no free path to its start existed with the tool in the hand; the robot had picked
        the tool up and searched 5 minutes) a free path from above the socket, the tool held, to the start of the approach line."""
        w = self.world
        w.set_tool_state(self.pushing_tool_state())
        w.set_gripper(self.pushing_gripper())
        self.tool_box(False)
        try:
            # the very planner and validation the run uses (2026-11-16: a bare OMPL path existed for marker 23, the validated plan did not)
            from fr_jenga.dual import build_trajectory, validate_trajectory
            from fr_jenga.planner import plan_path_ompl

            for s0 in self.FREE_PATH_SEEDS:  # tries with the run's planner and validation (the run itself tries 8 x 30 s)
                path = plan_path_ompl(w, np.array(self.pick["q_pre"]), np.asarray(q_way, float), timeout=timeout or self.FREE_PATH_TIMEOUT, seed=s0,
                                      check_resolution=0.003)
                if path is not None and not validate_trajectory(w, build_trajectory(path, self.arm.speed, self.arm.accel)):
                    return True
            return False
        finally:
            w.set_tool_state("standing")
            self.tool_box(True)

    def push_choice(self, marker):
        """The first push option whose straight line plans from above the tool socket (as reachable() checks it), or None. Cached."""
        cache = self.__dict__.setdefault("_push_choice", {})
        if marker not in cache:
            face, n, d, blk = self.face_of(marker)
            self.stroke_world.set_tool_state(self.pushing_tool_state())
            self.stroke_world.set_gripper(self.pushing_gripper())
            self.stroke_world_for(blk["scene_block"])
            q_keep, self.arm.q = self.arm.q, np.array(self.pick["q_pre"])
            cache[marker] = None
            # the deepest push whose straight line plans (the first approach length whose start is clear of the padded box), then ONE free-path
            # test to that start; failing it, the next push depth's line, at most 3 tests (2026-11-16: testing every depth x approach length
            # with the full planner took over 20 minutes for one block)
            tests = 0
            for frac, push in self.push_options(marker):
                way = None
                for back in (0.10, 0.13, 0.16, 0.20, 0.25, 0.30):
                    f = self.plan_stroke(face, n, d, STANDOFF + push + PUSH_SHORTFALL, back=back)
                    if f is not None and not self.world.collisions(f[1][0]):
                        way = f[1][0]
                        break
                if way is None:
                    continue
                tests += 1
                if self.free_path_ok(way):
                    cache[marker] = (frac, push)
                    break
                if tests >= 3:
                    break
            self.arm.q = q_keep
        return cache[marker]

    def reachable(self, marker, seeds=40):
        """Can the robot do this block at all: the 40 % push line plans, and a clean far-side grasp exists whose descent and full pull are
        straight, collision-free lines. (No free-space planning: fast enough to run on every candidate after every scan.)"""
        rng = np.random.default_rng(0)
        home = np.array([0, -0.3, 0, -2.0, 0, 1.8, 0.785])
        face, n, d, blk = self.face_of(marker)
        self.stroke_world.set_tool_state(self.pushing_tool_state())
        self.stroke_world.set_gripper(self.pushing_gripper())
        self.stroke_world_for(blk["scene_block"])
        self.arm.q = np.array(self.pick["q_pre"])
        choice = self.push_choice(marker)
        if choice is None:
            return False, "no push line to even 25 % out"
        frac, push_m = choice
        self.stroke_world.set_tool_state("standing")
        self.stroke_world.set_gripper(0.08)
        face0, nf, _, _ = self.face_of(marker ^ 1)
        fface = face0 + nf * push_m
        need = extraction.BLOCK_LENGTH * (1 - frac) + PULL_CLEAR
        sd = [home, *[home + rng.normal(0, 0.6, 7) for _ in range(seeds)]]
        for tilt, g_in in [(t, gi) for t in GRASP_TILTS for gi in (G_IN, 0.020)]:
            for sgn in (1.0, -1.0):
                R = self.grasp_rotation(nf, tilt, sgn)
                grasp = fface - nf * g_in + np.array([0, 0, Z_UP])
                # (2026-11-16, block 49) every distinct arm posture, as plan_grasp does (the first one found broke on the pull while another
                # may not); descent and pull keep the arm's links 12 mm from the tower (operator, 2026-11-14)
                pull, seen = None, []
                for s0 in sd:
                    q = self.tcp_ik(grasp, R, s0)
                    if q is None or self.stroke_world.collisions(q) or any(np.max(np.abs(q - x)) < 0.05 for x in seen):
                        continue
                    seen.append(q)
                    dn = self.tcp_line(grasp, grasp - R[:, 2] * 0.06, R, R, q)
                    if dn is None or not self.arm_clear(dn):
                        continue
                    pl = self.tcp_line(grasp, grasp + nf * need, R, R, q)
                    if pl is None or not self.arm_clear(pl):
                        continue
                    pull = pl
                    break
                if pull is None:
                    continue
                layer, slot, centre = self.scan_place()
                drop, _ = self.drop_point(layer, slot, centre)
                if self.plan_carry(marker, grasp, nf, R, g_in, need, layer, drop, pull[-1]) is None:
                    no_carry = True
                    continue
                return True, f"grasp tilted {tilt} deg, carry to layer {layer} slot {slot}"
        return False, "no carry to the top" if locals().get("no_carry") else "no clean far-side grasp with the full pull"

    def scan_place(self):
        """Where the block goes on top, from the scan alone (the robot checks the top layer by looking before it places)."""
        top = max(b["layer"] for b in self.state["blocks"].values())
        have = {b["slot"] for b in self.state["blocks"].values() if b["layer"] == top}
        if len(have) == 3:
            self.place_taken = set()
            return top + 1, 1, self.slot_centre(top + 1, 1)
        slot = next(s for s in (1, 0, 2) if s not in have)
        self.place_taken = have
        return top, slot, self.slot_centre(top, slot)

    def drop_point(self, layer, slot, centre):
        """Where the block is set down (its centre, before the push-in along its length): the slot, SIDE_GAP further from a single neighbour.
        Returns (centre, None): the fingers stay outside the tower (INSERT_OUT), so no sideways slide is needed any more."""
        taken = getattr(self, "place_taken", set())
        self.set_down_gap, self.to_neighbour = 0.0, None
        if slot == 1 or not any(abs(t - slot) == 1 for t in taken):
            return centre, None
        across = self.slot_axis(layer)
        out = across * (1.0 if slot == 2 else -1.0)  # away from the single neighbour
        # (operator, 2026-11-17: "the top has a smaller distance for a third block") how far the layer below holds a block on this side: its
        # blocks cross this layer, their far ends along ``out`` are the edge of the support; the set-down gap shrinks so that the block does
        # not land more than MAX_OVERHANG past that edge (else SIDE_GAP as before, never under MIN_SET_GAP)
        below = [b for b in self.state["blocks"].values() if b["layer"] == layer - 1]
        gap = SIDE_GAP
        pc = getattr(self, "place_choice", None)
        if pc and int(pc["slot"]) == slot and int(pc.get("layer", -1)) == layer:
            gap = max(0.0, float(pc["gap_mm"]) / 1000)
            self.placing_twin = True
            print(f"set-down: {1000 * gap:.0f} mm from the neighbour, then {float(pc.get('push_mm', 0)):.0f} mm past the touch: the twin's best"
                  + (" (straight onto the slot)" if gap == 0 else ""), flush=True)
            self.set_down_gap, self.to_neighbour = gap, -out
            return centre + out * gap, None
        if below:
            edge = max(float(np.asarray(b["position_base_m"][:2]) @ out[:2]) + extraction.BLOCK_LENGTH / 2 for b in below)
            outer = float(centre[:2] @ out[:2]) + BLOCK_W / 2
            room = edge + MAX_OVERHANG - outer
            gap = float(np.clip(room, MIN_SET_GAP, SIDE_GAP))
            print(f"set-down: the layer below reaches {1000 * (edge - outer):+.0f} mm past the slot's outer side: set down {1000 * gap:.0f} mm "
                  f"from the neighbour", flush=True)
        self.set_down_gap, self.to_neighbour = gap, -out
        return centre + out * gap, None

    # ------------------------------------------------------------------ the sequence after the tool is back
    def pull_and_stack(self, marker):
        marker_far = marker ^ 1
        _, n_front, _, block = self.face_of(marker)
        self.stroke_world.set_tool_state("standing")
        self.stroke_world.set_gripper(0.08)
        self.world.set_gripper(0.08)
        # the target is out of the tower by now: neither world may treat its old place as an obstacle for the fingers
        self.stroke_world_for(block["scene_block"])
        face0, n, _, _ = self.face_of(marker_far)  # far end face as scanned, before the push; n points out of the tower
        # the push actually made (40 % down to 30 % out, counting what stuck out already); a --pull-only run plans it the same way, unless
        # its scan already shows the block pushed out (a fresh scan after the push: nothing more to add, 2026-11-13 marker 71)
        out0 = self.already_out(marker)
        base_out = 0.0  # how far the block already stood out of the far face where the scan put it (face0)
        if getattr(self, "pushed", None) is None and out0 >= 0.2 * extraction.BLOCK_LENGTH:
            frac, expected_out = out0 / extraction.BLOCK_LENGTH, 0.0
            base_out = out0
        else:
            frac, expected_out = getattr(self, "pushed", None) or self.push_choice(marker) or (PUSH_FRACTION, PUSH_FRACTION * extraction.BLOCK_LENGTH)
        if not getattr(self, "skip_neighbour_check", False):
            flagged = self.neighbour_check(marker, expected_out)
            if flagged:
                raise NeighbourOut(flagged)
        layer, slot, centre = self.top_look()
        face = face0 + n * expected_out
        pull_len = extraction.BLOCK_LENGTH * (1 - frac) + PULL_CLEAR
        drop, _ = self.drop_point(layer, slot, centre)
        carries = lambda c: self.plan_carry(marker, c[6], n, c[0], c[1], pull_len, layer, drop, c[5][-1]) is not None  # noqa: E731
        best = self.plan_grasp(face, n, pull_len, accept=carries)
        if best is None:
            raise RuntimeError(f"no collision-free grasp of marker {marker}'s far end with a carry to the top")
        R, g_in, path, _, down, pull, grasp, tilt = best
        print(f"grasp: hand tilted {tilt:.0f} deg outward, pads {1000 * g_in:.0f} mm from the far end", flush=True)
        if self.plan_carry(marker, grasp, n, R, g_in, pull_len, layer, drop, pull[-1]) is None:  # before the block is touched
            raise RuntimeError("no carry to the top slot from this grasp: not grasping (the block stays 40 % out)")
        self.arm_open()
        self.run(path, "to above the protruding block", validate=False)
        # look from 10 cm further back along the fingers: at the pre-grasp pose the block is 7-10 cm from the camera, inside its minimum
        # depth range (2026-11-12, marker 83: no depth on its top face); there the far end marker and the top face are both measurable
        # (2026-11-13, marker 63, hand tilted 50 deg: no 10 cm line back; measured from the pre-grasp pose, inside the D405's minimum range,
        # the block read 30 mm out instead of ~60) back off as far as the arm allows (5 cm is already beyond the minimum range), else look
        # straight down from above; never measure from the pre-grasp pose itself
        # (2026-11-14, marker 51) after a fresh scan face0 is where the scan shows the pushed-out end: measured from there the block read -2 mm
        # and a 194 mm pull was planned (no grasp fitted). Measure from the tower face (face0 - base_out) and expect the whole protrusion
        face_ref, exp_total = face0 - n * base_out, expected_out + base_out
        seen, obs, back = None, None, 0.0
        for back in (0.10, 0.08, 0.06, 0.05):
            obs = self.tcp_line(self.tcp_now(), self.tcp_now() - R[:, 2] * back, R, R, self.arm.q)
            if obs is not None:
                break
        if obs is not None:
            self.move_line(obs, 0.05, 0.1, f"{100 * back:.0f} cm back along the fingers to look at the block")
            time.sleep(0.4)
            seen = self.measure_far_marker(marker_far, face_ref, n, exp_total)
            if seen is None:
                seen = self.measure_protrusion(face_ref, n, exp_total)
            back_down = self.tcp_line(self.tcp_now(), self.tcp_now() + R[:, 2] * back, R, R, self.arm.q)
            self.move_line(back_down, 0.05, 0.1, "back down above the block")
        else:
            q_pre = np.array(self.arm.q)
            top = face_ref + n * (0.5 * exp_total) + np.array([0, 0, self.state["tower"]["layer_height_m"] / 2])
            try:
                q_look = self.camera_down_pose(top)
            except RuntimeError:
                raise RuntimeError("no pose to measure the protruding block from (too close at the pre-grasp pose): not grasping")
            try:
                self.goto(q_look, "above the protruding block to look at it")
                time.sleep(0.4)
                seen = self.measure_far_marker(marker_far, face_ref, n, exp_total) or self.measure_protrusion(face_ref, n, exp_total)
            finally:
                self.goto(q_pre, "back to the pre-grasp pose")
        if seen is not None:  # aim at the block as seen: re-plan the descent and the pull from here
            face, out = seen
            grasp = face - n * g_in + np.array([0, 0, Z_UP])
            pull_len = extraction.BLOCK_LENGTH - out + PULL_CLEAR
            down = self.tcp_line(self.tcp_now(), grasp, R, R, self.arm.q)
            pull = None if down is None else self.tcp_line(grasp, grasp + n * pull_len, R, R, down[-1])
            if pull is None:  # this hand pose does not fit the block as seen: search a new grasp of it from here (tilt, pads, posture)
                print("the planned hand pose does not fit the block as seen: searching a new grasp of it", flush=True)
                best = self.plan_grasp(face, n, pull_len,
                                       accept=lambda c: self.plan_carry(marker, c[6], n, c[0], c[1], pull_len, layer, drop, c[5][-1]) is not None)
                if best is None:
                    raise RuntimeError("no straight descent/pull to the block as seen")
                R, g_in, path, _, down, pull, grasp, tilt = best
                if self.plan_carry(marker, grasp, n, R, g_in, pull_len, layer, drop, pull[-1]) is None:
                    raise RuntimeError("no carry to the top slot from the new grasp: not grasping (the block stays 40 % out)")
                print(f"new grasp: hand tilted {tilt:.0f} deg outward, pads {1000 * g_in:.0f} mm from the far end", flush=True)
                self.run(path, "to the new pre-grasp pose", validate=False)
        self.move_line(down, 0.02, 0.05, "down around the block")
        if self.live:
            res = self.arm.grasp(BLOCK_W, speed=0.04, force=GRASP_FORCE, eps_inner=0.008, eps_outer=0.008)
            if not res["success"] or not 0.040 < res["width"] < 0.058:
                self.arm.set_gripper(0.08)
                raise RuntimeError(f"block grasp failed ({res}); fingers opened again, the block is where it was")
            print(f"grasped: width {1000 * res['width']:.1f} mm", flush=True)
        self.world.set_gripper(BLOCK_W)
        self.move_line(pull, PULL_V, PULL_A, "pull the block out", force_limit=35.0)
        print("pulled out", flush=True)
        # up, over the tower, turned to the new layer, down until it sits (planned with the block in the hand checked against the tower)
        plan = self.plan_carry(marker, grasp, n, R, g_in, pull_len, layer, drop, self.arm.q)
        if plan is None:
            raise RuntimeError("no carry to the top slot with the block in the hand; the block is held just outside the tower")
        return self.carry_and_place(plan, drop, layer, slot, centre)

    # ------------------------------------------------------------------ a block that tipped after the push (2026-11-17)
    @staticmethod
    def block_rotation(b):
        """The scanned block's rotation, tilt included (reconstruct.py: Rz(yaw) Ry(pitch) Rx(roll); x from the even to the odd sticker)."""
        y, p, r = (math.radians(float(b.get(k, 0.0))) for k in ("yaw_deg", "pitch_deg", "roll_deg"))
        Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1.0]])
        Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1.0, 0], [-math.sin(p), 0, math.cos(p)]])
        Rx = np.array([[1.0, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
        return Rz @ Ry @ Rx

    @staticmethod
    def tilt_rotation(n, a):
        """The rotation about the horizontal axis across ``n`` that turns ``n`` into ``a`` (the block's tilt; a level grasp turned with it)."""
        w = np.array([-n[1], n[0], 0.0])
        ang = math.atan2(float(np.cross(n, a) @ w), float(n @ a))
        K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K, ang

    def tip_block_in_worlds(self, b, Rb):
        """Every planning world shows the block as scanned, tilted, instead of level (the worlds are built from yaw alone)."""
        import mujoco
        from scipy.spatial.transform import Rotation

        for w in (self.world, self.stroke_world, self.grip_world):
            m, d = w.model, w.data
            gid = m.geom(b["scene_block"] + "_geom").id
            mujoco.mj_forward(m, d)
            body = int(m.geom_bodyid[gid])
            xb, Rbody = d.xpos[body].copy(), d.xmat[body].reshape(3, 3).copy()
            p_w = d.geom_xpos[gid].copy()  # the scanned centre (the level box was put there)
            m.geom_pos[gid] = Rbody.T @ (p_w - xb)
            x, y, z, q_w = Rotation.from_matrix(Rbody.T @ Rb).as_quat()
            m.geom_quat[gid] = (q_w, x, y, z)
            if hasattr(m, "geom_sameframe"):
                m.geom_sameframe[gid] = 0
            mujoco.mj_forward(m, d)

    def placed_obstacle(self, scene_block, centre, layer, extra):
        """(2026-11-17) A block the robot set down after the scan, in every planning world: the geom of ``scene_block`` (a block no longer
        where the scan had it) moved to ``centre`` along ``layer``'s direction, ``extra`` longer at each end (where it sticks out is unknown)."""
        import mujoco
        from scipy.spatial.transform import Rotation

        along, across = self.layer_frame(layer)
        Rb = np.column_stack([along, across, [0, 0, 1.0]])
        for w in (self.world, self.stroke_world, self.grip_world):
            m, d = w.model, w.data
            gid = m.geom(scene_block + "_geom").id
            mujoco.mj_forward(m, d)
            body = int(m.geom_bodyid[gid])
            xb, Rbody = d.xpos[body].copy(), d.xmat[body].reshape(3, 3).copy()
            p_w = np.asarray(centre, float) + self.base_pos
            m.geom_pos[gid] = Rbody.T @ (p_w - xb)
            x, y, z, q_w = Rotation.from_matrix(Rbody.T @ Rb).as_quat()
            m.geom_quat[gid] = (q_w, x, y, z)
            size0 = self.__dict__.setdefault("_geom_size0", {}).setdefault((id(w), gid), m.geom_size[gid].copy())
            size = size0.copy()
            size[int(np.argmax(size))] += extra
            m.geom_size[gid] = size
            m.geom_rbound[gid] = float(np.linalg.norm(size))
            if hasattr(m, "geom_aabb"):
                m.geom_aabb[gid] = np.concatenate([np.zeros(3), size])
            if hasattr(m, "geom_sameframe"):
                m.geom_sameframe[gid] = 0
            m.geom_contype[gid] = 2
            mujoco.mj_forward(m, d)

    def tower_clearance(self, q, world=None):
        """The smallest distance (m) between the robot's links and the tower's blocks at ``q`` (the hand's fingers and camera included)."""
        import mujoco

        w = world or self.grip_world
        w.set_q(q)
        mujoco.mj_forward(w.model, w.data)
        best = 0.10
        for g in w.robot_geoms:
            for t in w.tower_geoms:
                if w.model.geom_contype[t] == 0:
                    continue
                d = mujoco.mj_geomDistance(w.model, w.data, int(g), int(t), best, None)
                best = min(best, d)
        return best

    def margin_escape(self, q0, q_goal, margin=0.012, step=0.01):
        """(2026-11-17, above marker 37's far end after a lift: link 5 inside even the 3 mm margin of layers 19-21) Small joint steps from
        ``q0`` towards each of a few escape poses (home, the shoulder back, the elbow folded): a direction is taken only while the arm's
        clearance from the tower never shrinks, until it is ``margin`` clear; returns the joint waypoints or None."""
        c0 = self.tower_clearance(q0)
        goals = [np.asarray(q_goal, float), q0 + np.array([0, -0.4, 0, 0, 0, 0, 0]), q0 + np.array([0, 0, 0, -0.4, 0, 0, 0]),
                 q0 + np.array([0, -0.3, 0, -0.3, 0, 0.3, 0])]
        print(f"  escape: clearance from the tower now {1000 * c0:.1f} mm", flush=True)
        for gi, g in enumerate(goals):
            d = g - q0
            n = max(2, int(np.max(np.abs(d)) / step) + 1)
            path, c_prev = [q0], c0
            for k in range(1, n + 1):
                q = q0 + d * (k / n)
                c = self.tower_clearance(q)
                if c < c_prev - 0.0005:
                    break
                path.append(q)
                c_prev = c
                if c >= margin and not self.grip_world.collisions(q):
                    print(f"  escape: towards pose {gi}: {len(path) - 1} steps, clearance {1000 * c0:.1f} -> {1000 * c:.1f} mm", flush=True)
                    return path
        return None

    def tcp_turn(self, p, R0, R1, seed, held, skip, world=None):
        """Joint samples (every half degree) turning the hand from R0 to R1 about the fingertip centre ``p`` with the block held; None if the
        IK breaks, the arm touches ``world`` (default the stroke world) or the held block comes within CARRY_MARGIN of a scanned block."""
        from scipy.spatial.transform import Rotation, Slerp

        world = world or self.stroke_world
        rots = Rotation.from_matrix(np.stack([R0, R1]))
        ang = float(np.linalg.norm((rots[1] * rots[0].inv()).as_rotvec()))
        k = max(2, int(math.degrees(ang) / 0.5) + 1)
        sl = Slerp([0.0, 1.0], rots)
        qs, q_prev = [], seed
        for f in np.linspace(0.0, 1.0, k):
            q = self.tcp_ik(p, sl([f]).as_matrix()[0], q_prev)
            if q is None or np.max(np.abs(q - q_prev)) > (0.03 if qs else 0.6):
                return None
            qs.append(q)
            q_prev = q
        qs = np.array(qs)
        if any(world.collisions(qs[i]) for i in range(0, len(qs), 2)) or not self.path_block_clear(qs, held, skip, step=None):
            return None
        return qs

    TIPPED_PULL_UP = (2.0, None, "level", -5.0)  # deg above the block's own tilt (None: half the tilt; "level": horizontal; -5: 5 deg upward)

    def tipped_geometry(self, marker, face=None, a=None, pull_up=2.0):
        """Far end of ``marker``'s block as scanned, tilt included (or as seen: ``face``, ``a``): (face centre, a = out of the tower along the
        block, n = a's horizontal direction, the tilt Q (n -> a), tilt angle, pull length along the pull direction, pull direction)."""
        b = self.state["blocks"][str(marker // 2)]
        if face is None:
            Rb = self.block_rotation(b)
            a = (1.0 if (marker ^ 1) % 2 else -1.0) * Rb[:, 0]
            face = np.asarray(b["position_base_m"]) + a * extraction.BLOCK_LENGTH / 2
        a = np.asarray(a, float) / np.linalg.norm(a)
        n = np.array([a[0], a[1], 0.0]) / np.linalg.norm(a[:2])
        Q, phi = self.tilt_rotation(n, a)
        h = self.state["tower"]["layer_height_m"]
        # the tower's far face here: the farthest end, along n, of the blocks lying parallel to this one at about its height
        z0 = float(face[2])
        ends = [float(np.asarray(o["position_base_m"]) @ n) + extraction.BLOCK_LENGTH / 2 for k, o in self.state["blocks"].items()
                if int(k) != marker // 2 and abs(float(np.asarray(o["position_base_m"])[2]) - z0) < 2.5 * h
                and abs(math.cos(math.radians(o["yaw_deg"])) * n[0] + math.sin(math.radians(o["yaw_deg"])) * n[1]) > 0.9]
        s_face = max(ends) if ends else float(np.asarray(face) @ n)
        # pulled along the block, 2 deg higher than it lies (phi > 0: the far end down): it lifts off the support edge rather than pressing into it
        if pull_up == "level":
            psi = 0.0
        elif pull_up is None:
            psi = phi / 2
        elif float(pull_up) < 0:
            psi = math.radians(float(pull_up))  # upward
        else:
            psi = phi - math.radians(float(pull_up))
        # (2026-11-18, block 9 at layer 3: its far end hangs 51 mm above the table; pulled along its 26 deg tilt it would reach the table) the
        # pull may be flatter than the block lies: the block slides over the support edge as it comes out
        p_dir = n * math.cos(psi) - np.array([0, 0, 1.0]) * math.sin(psi)
        inner = np.asarray(face) - a * extraction.BLOCK_LENGTH
        need = s_face + PULL_CLEAR + 0.5 * h * abs(math.sin(phi)) - float(inner @ n)
        pull_len = max(0.0, need) / max(1e-3, float(p_dir @ n))
        return np.asarray(face, float), a, n, Q, phi, pull_len, p_dir

    def plan_tipped(self, marker, layer, drop, geo=None, seeds=None):
        """A grasp of the tipped block's far end square to the block, its pull along the block (2 deg up), a back-off and a turn back to level
        in free air, and the carry to the top from there. Returns a dict of the pieces or None."""
        face, a, n, Q, phi, pull_len, p_dir = geo or self.tipped_geometry(marker)
        skip = marker // 2
        rng = np.random.default_rng(0)
        home = np.array([0, -0.3, 0, -2.0, 0, 1.8, 0.785])
        seeds = seeds or [self.arm.q, home, *[home + rng.normal(0, 0.6, 7) for _ in range(40)]]
        why = {}
        for tilt in GRASP_TILTS:
            for g_in in (G_IN, 0.020):
                for sgn in (1.0, -1.0):
                    R_l = self.grasp_rotation(n, tilt, sgn)
                    R_t = Q @ R_l
                    grasp = face - a * g_in + (Q @ np.array([0, 0, 1.0])) * Z_UP
                    held = self.held_tcp(n, R_l, g_in)  # the block in hand coordinates: the same for the tilted and the level hand
                    seen = []
                    for sd in seeds:
                        q_g = self.tcp_ik(grasp, R_t, sd)
                        if q_g is None or self.stroke_world.collisions(q_g) or any(np.max(np.abs(q_g - x)) < 0.05 for x in seen):
                            continue
                        seen.append(q_g)
                        pre = grasp - R_t[:, 2] * 0.06
                        down_rev = self.tcp_line(grasp, pre, R_t, R_t, q_g)
                        if down_rev is None or not self.arm_clear(down_rev) or self.grip_world.collisions(down_rev[-1]):
                            why["descent"] = why.get("descent", 0) + 1
                            continue
                        p_pe = grasp + p_dir * pull_len
                        pull = self.tcp_line(grasp, p_pe, R_t, R_t, q_g)
                        if pull is None or not self.arm_clear(pull):
                            why["pull along the block"] = why.get("pull along the block", 0) + 1
                            continue
                        self.holding_block(self.held_pose(n, R_l, g_in))
                        try:
                            back = self.line_with_block(p_pe, p_pe + n * 0.03, R_t, R_t, pull[-1], held, skip)
                            turn = None if back is None else self.tcp_turn(p_pe + n * 0.03, R_t, R_l, back[-1], held, skip)
                        finally:
                            self.holding_block(None)
                        if turn is None:
                            why["back off and turn level"] = why.get("back off and turn level", 0) + 1
                            continue
                        p_lvl = p_pe + n * 0.03
                        carry = self.plan_carry(marker, p_lvl, n, R_l, g_in, 0.0, layer, drop, turn[-1])
                        if carry is None:
                            why["carry"] = why.get("carry", 0) + 1
                            continue
                        path = self.grip_plan(self.arm.q, down_rev[-1], "to above the tipped block")
                        if path is None:
                            why["free path to the pre-grasp pose"] = why.get("free path to the pre-grasp pose", 0) + 1
                            continue
                        return dict(R_t=R_t, R_l=R_l, g_in=g_in, tilt=tilt, path=path, down=down_rev[::-1], pull=pull, back=back, turn=turn,
                                    carry=carry, grasp=grasp, p_lvl=p_lvl, held=held, geo=(face, a, n, Q, phi, pull_len, p_dir))
        print(f"  tipped grasp search failed: {why}", flush=True)
        return None

    def pull_tipped(self, marker):
        """(2026-11-17, marker 45: pushed 64 mm towards an empty slot of the layer below, the block tipped 21 deg over the edge of the block
        under it; its far end hangs ~40 mm low) Grasp the far end square to the block, pull it out along the block, 2 deg up (it lifts off
        the edge instead of pressing into it, nothing turns inside the tower), back off 3 cm, turn it level in free air, carry and stack."""
        marker_far = marker ^ 1
        b = self.state["blocks"][str(marker // 2)]
        self.stroke_world.set_tool_state("standing")
        for w in (self.world, self.stroke_world, self.grip_world):
            w.set_gripper(0.08)
        self.stroke_world_for(b["scene_block"])
        self.tip_block_in_worlds(b, self.block_rotation(b))
        geo = self.tipped_geometry(marker)
        face, a, n, Q, phi, pull_len, p_dir = geo
        print(f"tipped block {marker // 2} (markers {marker}/{marker_far}): far end {math.degrees(phi):.1f} deg down, face centre at "
              f"{1000 * face[2]:.0f} mm; pull {1000 * pull_len:.0f} mm along the block", flush=True)
        layer, slot, centre = self.top_look()
        drop, _ = self.drop_point(layer, slot, centre)
        plan = None
        for up in self.TIPPED_PULL_UP:
            geo = self.tipped_geometry(marker, pull_up=up)
            plan = self.plan_tipped(marker, layer, drop, geo)
            if plan is not None:
                face, a, n, Q, phi, pull_len, p_dir = geo
                print(f"tipped pull: {'along the block, 2 deg up' if up == 2.0 else 'half its tilt' if up is None else 'level' if up == 'level' else '5 deg upward'}"
                      f", {1000 * pull_len:.0f} mm", flush=True)
                self.tipped_pull_up = up
                break
        if plan is None:
            raise RuntimeError(f"no grasp, pull and carry for the tipped block of marker {marker}")
        print(f"grasp: hand tilted {plan['tilt']:.0f} deg outward and {math.degrees(phi):.0f} deg with the block, pads "
              f"{1000 * plan['g_in']:.0f} mm from its end", flush=True)
        self.arm_open()
        self.run(plan["path"], "to above the tipped block", validate=False)
        if self.live:  # the far end marker, live: where the end is and which way the block points (the marker's normal is its axis)
            R_t = plan["R_t"]
            obs = None
            for back in (0.10, 0.08, 0.06, 0.05):
                obs = self.tcp_line(self.tcp_now(), self.tcp_now() - R_t[:, 2] * back, R_t, R_t, self.arm.q)
                if obs is not None:
                    break
            if obs is None:
                raise RuntimeError("no line back to look at the tipped block: not grasping")
            self.move_line(obs, 0.05, 0.1, f"{100 * back:.0f} cm back along the fingers to look at the tipped block")
            time.sleep(0.4)
            found = self.locate(marker_far, demo20.TOWER_MARKER_MM, self.T_fc_raw)
            if found is None:
                raise RuntimeError(f"far end marker {marker_far} not seen: not grasping the tipped block")
            c_live, nrm = np.asarray(found[0]), np.asarray(found[1])
            nrm = nrm if nrm @ a > 0 else -nrm
            off, dang = 1000 * float(np.linalg.norm(c_live - face)), math.degrees(math.acos(float(np.clip(nrm @ a, -1, 1))))
            tilt_live = math.degrees(math.asin(float(np.clip(-nrm[2], -1, 1))))
            print(f"far end marker {marker_far} live: {off:.0f} mm from the scan, tilted {tilt_live:.1f} deg down (scan {math.degrees(phi):.1f}), "
                  f"axis {dang:.1f} deg from the scan's", flush=True)
            if off > 15.0 or dang > 8.0:
                raise RuntimeError("the tipped block is not where the scan put it: not grasping")
            back_down = self.tcp_line(self.tcp_now(), self.tcp_now() + R_t[:, 2] * back, R_t, R_t, self.arm.q)
            self.move_line(back_down, 0.05, 0.1, "back down above the tipped block")
            if off > 4.0 or dang > 2.0:  # aim at the block as seen: plan it again from here
                geo = self.tipped_geometry(marker, face=c_live, a=nrm, pull_up=getattr(self, "tipped_pull_up", 2.0))
                plan2 = self.plan_tipped(marker, layer, drop, geo, seeds=[self.arm.q])
                if plan2 is None:
                    raise RuntimeError("no grasp of the tipped block as seen from this pose")
                self.run(plan2["path"], "to the corrected pre-grasp pose", validate=False)
                plan, (face, a, n, Q, phi, pull_len, p_dir) = plan2, geo
        self.move_line(plan["down"], 0.02, 0.05, "down around the tipped block")
        if self.live:
            res = self.arm.grasp(BLOCK_W, speed=0.04, force=GRASP_FORCE, eps_inner=0.008, eps_outer=0.008)
            if not res["success"] or not 0.040 < res["width"] < 0.058:
                self.arm.set_gripper(0.08)
                raise RuntimeError(f"tipped block grasp failed ({res}); fingers opened again, the block is where it was")
            print(f"grasped: width {1000 * res['width']:.1f} mm", flush=True)
        self.world.set_gripper(BLOCK_W)
        self.move_line(plan["pull"], PULL_V, PULL_A, "pull the tipped block out along itself", force_limit=35.0)
        print("pulled out", flush=True)
        self.move_line(plan["back"], 0.02, 0.05, "back off 3 cm")
        self.move_line(plan["turn"], 0.02, 0.05, "turn the block level")
        # the carry from where the arm is now, planned again (the arm may sit a little off the plan)
        carry = self.plan_carry(marker, plan["p_lvl"], n, plan["R_l"], plan["g_in"], 0.0, layer, drop, self.arm.q)
        if carry is None:
            raise RuntimeError("no carry to the top slot with the block in the hand; the block is held level just outside the tower")
        return self.carry_and_place(carry, drop, layer, slot, centre)

    def restack_top(self, bid):
        """(2026-12-13, block 29: carried out on top of marker 50 and set down with it, lying across it as a 'layer 21', turned 23 deg) A
        block lying loose on the robot's stack: the place is planned from the scan WITHOUT it (the top layer and its free slots); it is
        grasped by an end that overhangs the block under it (nothing under the fingers), lifted straight up 3 cm off what it rests on, then
        carried and set down as usual (held slide, push in, align, side push, confirm)."""
        b = self.state["blocks"][str(int(bid))]
        Rb = self.block_rotation(b)
        centre = np.asarray(b["position_base_m"], float)
        sb = b["scene_block"]
        self.stroke_world.set_tool_state("standing")
        for w in (self.world, self.stroke_world, self.grip_world):
            w.set_gripper(0.08)
        self.stroke_world_for(sb)  # the fingers go round it
        gid = self.grip_world.model.geom(sb + "_geom").id
        self.grip_world.model.geom_contype[gid] = 0  # and the free moves near it do not treat it as the tower
        # the place: the scan without this block
        saved = self.state["blocks"].pop(str(int(bid)))
        try:
            others = list(self.state["blocks"].values())
            top = max(o["layer"] for o in others)
            have = {int(o["slot"]) for o in others if o["layer"] == top}
            if len(have) >= 3:
                layer, slot = top + 1, 1
            else:
                pc = self.place_choice
                slot = int(pc["slot"]) if pc and int(pc.get("layer", -1)) == top and int(pc["slot"]) not in have else \
                    next(sl for sl in (1, 0, 2) if sl not in have)
                layer = top
            centre_slot = self.slot_centre(layer, slot)
            same = [o["position_base_m"][2] for o in others if o["layer"] == layer]
            below = [o["position_base_m"][2] for o in others if o["layer"] == layer - 1]
            h = self.state["tower"]["layer_height_m"]
            centre_slot[2] = float(np.median(same)) if same else float(np.median(below)) + h
            self.place_taken = set() if layer > top else have
            print(f"restack: block {bid} lies on the stack; its place from the scan without it: layer {layer} slot {slot}, centre "
                  f"{np.round(1000 * centre_slot, 0).tolist()} mm", flush=True)
            print(f"place: layer {layer} slot {slot}, centre {np.round(1000 * centre_slot, 0).tolist()} mm", flush=True)  # for the driver's record
            drop, _ = self.drop_point(layer, slot, centre_slot)
        finally:
            self.state["blocks"][str(int(bid))] = saved
        rng = np.random.default_rng(0)
        home = np.array([0, -0.3, 0, -2.0, 0, 1.8, 0.785])
        seeds = [self.arm.q, home, *[home + rng.normal(0, 0.6, 7) for _ in range(40)]]
        best = None
        for sgn_end in (1.0, -1.0):  # either end
            a = sgn_end * Rb[:, 0]
            n = np.array([a[0], a[1], 0.0]) / np.linalg.norm(a[:2])
            face = centre + a * extraction.BLOCK_LENGTH / 2
            for tilt in (0, 10, 20, 30):
                for g_in in (G_IN, 0.020):
                    for sgn in (1.0, -1.0):
                        R = self.grasp_rotation(n, tilt, sgn)
                        grasp = face - n * g_in + np.array([0, 0, Z_UP])
                        q_g = next((q for q in (self.tcp_ik(grasp, R, sd) for sd in seeds) if q is not None and not self.stroke_world.collisions(q)), None)
                        if q_g is None:
                            continue
                        down_rev = self.tcp_line(grasp, grasp - R[:, 2] * 0.06, R, R, q_g)
                        if down_rev is None or not self.arm_clear(down_rev) or self.grip_world.collisions(down_rev[-1]):
                            continue
                        up = self.tcp_line(grasp, grasp + np.array([0, 0, 0.03]), R, R, q_g)  # off what it rests on
                        if up is None or not self.arm_clear(up):
                            continue
                        carry = self.plan_carry(2 * int(bid), grasp + np.array([0, 0, 0.03]), n, R, g_in, 0.0, layer, drop, up[-1])
                        if carry is None:
                            continue
                        path = self.grip_plan(self.arm.q, down_rev[-1], "to above the block on the stack")
                        if path is None:
                            continue
                        best = (R, g_in, path, down_rev[::-1], up, carry, tilt, n)
                        break
                    if best:
                        break
                if best:
                    break
            if best:
                break
        if best is None:
            raise RuntimeError(f"restack: no grasp, lift and carry for block {bid}: not touching it")
        R, g_in, path, down, up, carry, tilt, n = best
        print(f"restack: grasp by its end, hand tilted {tilt} deg, pads {1000 * g_in:.0f} mm in", flush=True)
        self.arm_open()
        self.run(path, "to above the block on the stack", validate=False)
        self.move_line(down, 0.02, 0.05, "down around it")
        if self.live:
            res = self.arm.grasp(BLOCK_W, speed=0.04, force=GRASP_FORCE, eps_inner=0.008, eps_outer=0.008)
            if not res["success"] or not 0.040 < res["width"] < 0.058:
                self.arm.set_gripper(0.08)
                raise RuntimeError(f"restack: grasp failed ({res}); fingers opened again, the block is where it was")
            print(f"grasped: width {1000 * res['width']:.1f} mm", flush=True)
        self.world.set_gripper(BLOCK_W)
        self.move_line(up, 0.02, 0.05, "lift it off the stack")
        # the carry again from where the arm really is (it may sit a little off the plan); the planned one if that fails
        carry = self.plan_carry(2 * int(bid), self.tcp_now(), n, R, g_in, 0.0, layer, drop, self.arm.q) or carry
        return self.carry_and_place(carry, drop, layer, slot, centre_slot)

    def plan_drag(self, bid, directions, layer, drop):
        """(operator, 2026-11-13) A block that came out with another one (dragged) is taken out along whatever direction is safest, not
        necessarily its own axis: ``directions`` = [(unit xy, travel m)] best first (from twostep.imagine_drag). The fingers close across it
        on its most exposed part; a candidate counts only if its descent, the drag line and the carry to the top all plan. Returns
        (R, axis, g_in, grasp, direction, travel, path to the pre-grasp pose, descent, drag line) or None."""
        b = self.state["blocks"][str(bid)]
        c0 = np.array(b["position_base_m"], float)
        yaw = math.radians(b["yaw_deg"])
        u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        tc = np.array([*self.state["tower"]["center_base_xy_m"], c0[2]])
        a = u if np.linalg.norm(c0 + u * 0.075 - tc) > np.linalg.norm(c0 - u * 0.075 - tc) else -u  # towards the end that sticks out
        rng = np.random.default_rng(0)
        home = np.array([0, -0.3, 0, -2.0, 0, 1.8, 0.785])
        seeds = [self.arm.q, home, *[home + rng.normal(0, 0.6, 7) for _ in range(40)]]
        why = {}
        for dxy, travel in directions:
            d = np.array([dxy[0], dxy[1], 0.0]) / np.linalg.norm(dxy)
            pull_len = travel + 0.015
            # from near the exposed end inwards (pads >= 20 mm from it): near the middle the palm meets the layers above (76/77: its middle
            # was only ~4 mm past the ends of the layer-13 blocks)
            # (2026-11-14, block 20 on layer 6 under 15 layers: no pose from above) as the far-end grasp: tilts up to horizontal, pads up to
            # 12 mm from the exposed end. (operator, 2026-11-14: "it can grasp it diagonally ... not necessarily in the middle ... up down side
            # as well") also the fingers on its top and bottom faces, the hand level, coming in along the block or up to 40 deg across it
            options = [(f"tilted {tilt} deg", tilt, sg, None) for tilt in (0, 10, 20, 30, 45, 60, 75, 90) for sg in (1.0, -1.0)]
            # (2026-11-14 evening, block 20) a top-bottom grasp carried straight to the tower: the block turned in the fingers and came down on
            # its neighbour, the arm came very close to the tower. OFF until the table re-grasp (--held-to-table) is part of the loop and the
            # real table outline is modelled (the block was let go past the table edge and fell to the floor)
            if ALLOW_PINCH_DRAG:
                options += [(f"top-bottom, {yo:+d} deg across", None, sg, yo) for yo in (0, 20, -20, 40, -40) for sg in (1.0, -1.0)]
            for label, tilt, sgn, yaw_off in options:
                for s in (0.064, 0.060, 0.055, 0.045, 0.035, 0.025, 0.015, 0.0):
                    if yaw_off is not None and s < 0.045:
                        continue  # top-bottom: only out at the exposed end (the layers above and below are in the way further in)
                    g_in = extraction.BLOCK_LENGTH / 2 - s
                    grasp = c0 + a * s + np.array([0, 0, Z_UP])
                    if True:
                        if yaw_off is None:
                            R = self.grasp_rotation(a, tilt, sgn)
                        else:
                            yo = math.radians(yaw_off)
                            zh = -np.array([a[0] * math.cos(yo) - a[1] * math.sin(yo), a[0] * math.sin(yo) + a[1] * math.cos(yo), 0.0])
                            yh = np.array([0.0, 0.0, sgn])
                            R = np.column_stack([np.cross(yh, zh), yh, zh])
                        q_g = next((q for q in (self.tcp_ik(grasp, R, sd) for sd in seeds) if q is not None and not self.stroke_world.collisions(q)), None)
                        if q_g is None:
                            why["grasp pose"] = why.get("grasp pose", 0) + 1
                            continue
                        pre = grasp - R[:, 2] * 0.06
                        down_rev = self.tcp_line(grasp, pre, R, R, q_g)
                        if down_rev is None or self.grip_world.collisions(down_rev[-1]):
                            why["descent"] = why.get("descent", 0) + 1
                            continue
                        pull = self.tcp_line(grasp, grasp + d * pull_len, R, R, q_g)
                        if pull is None:
                            why["drag line"] = why.get("drag line", 0) + 1
                            continue
                        if self.plan_carry(2 * bid, grasp, a, R, g_in, pull_len, layer, drop, pull[-1], pull_dir=d) is None:
                            why["carry"] = why.get("carry", 0) + 1
                            continue
                        path = self.grip_plan(self.arm.q, down_rev[-1], "to above the dragged block")
                        if path is None:
                            why["free path"] = why.get("free path", 0) + 1
                            continue
                        self.pinch = yaw_off is not None
                        print(f"drag grasp: direction {np.round(d[:2], 3).tolist()}, hand {label}, pads {1000 * s:+.0f} mm from its middle, "
                              f"drag {1000 * pull_len:.0f} mm", flush=True)
                        return R, a, g_in, grasp, d, pull_len, path, down_rev[::-1], pull
        print(f"  drag search failed: {why}", flush=True)
        return None

    def drag_and_stack(self, bid, directions):
        """Take block ``bid`` out along the best drag direction that plans and stack it on top (the same placing as pull_and_stack)."""
        b = self.state["blocks"][str(bid)]
        self.stroke_world.set_tool_state("standing")
        self.stroke_world.set_gripper(0.08)
        self.world.set_gripper(0.08)
        self.stroke_world_for(b["scene_block"])
        layer, slot, centre = self.top_look()
        drop, _ = self.drop_point(layer, slot, centre)
        found = self.plan_drag(bid, directions, layer, drop)
        if found is None:
            raise RuntimeError(f"no drag of block {bid} (markers {2 * bid}/{2 * bid + 1}) with a carry to the top: not touching it")
        R, a, g_in, grasp, d, pull_len, path, down, pull = found
        pinch = getattr(self, "pinch", False)
        w_nom, (w_lo, w_hi) = (BLOCK_H, (0.024, 0.038)) if pinch else (BLOCK_W, (0.040, 0.058))
        self.arm_open()
        self.run(path, "to above the dragged block", validate=False)
        self.move_line(down, 0.02, 0.05, "down around the block" if not pinch else "in round the block's top and bottom")
        if self.live:
            res = self.arm.grasp(w_nom, speed=0.04, force=GRASP_FORCE, eps_inner=0.010, eps_outer=0.010)
            if not res["success"] or not w_lo < res["width"] < w_hi:
                self.arm.set_gripper(0.08)
                raise RuntimeError(f"block grasp failed ({res}); fingers opened again, the block is where it was")
            print(f"grasped: width {1000 * res['width']:.1f} mm", flush=True)
        self.world.set_gripper(BLOCK_W)
        self.move_line(pull, PULL_V, PULL_A, "drag the block out", force_limit=35.0)
        print("dragged out", flush=True)
        plan = self.plan_carry(2 * bid, grasp, a, R, g_in, pull_len, layer, drop, self.arm.q, pull_dir=d)
        if plan is None:
            raise RuntimeError("no carry to the top slot with the dragged block in the hand; it is held just outside the tower")
        return self.carry_and_place(plan, drop, layer, slot, centre)

    def carry_and_place(self, plan, drop, layer, slot, centre):
        """The block in the hand: carry, set it down on its slot, let go, push it in, centre it, confirm, sideways onto its neighbour."""
        segs, path, lower, e = plan
        for qs, label in segs:
            self.move_line(qs, 0.03, 0.1, label)
        self.run(path, "carry the block over the tower", validate=False)
        try:
            print(f"lowered: {self.guarded_lower(lower)}", flush=True)
            released = False
        except RuntimeError as exc:
            # (operator, 2026-11-14, marker 51: "it placed it above the block, replace it correctly next to the block") the guard keeps it in the
            # hand above a neighbour: lift, move it away from the neighbour, lower again (an edge slot next to one neighbour only)
            taken = getattr(self, "place_taken", set())
            if "keeps stopping" not in str(exc) or slot == 1 or not any(abs(t - slot) == 1 for t in taken):
                raise
            away = self.slot_axis(layer) * (1.0 if slot == 2 else -1.0)
            end = self.tcp_pose(lower[-1])[0]
            print("the block rests on its neighbour: lifting it and setting it down further from it", flush=True)
            shift = self.replace_held(away[:2], above_end=float(self.tcp_now()[2] - end[2]))
            drop = drop + away * shift
            print(f"lowered: re-placed {1000 * shift:.0f} mm further from the neighbour", flush=True)
            released = True
        if not released:
            self.held_slide()
            if self.live:
                self.arm.set_gripper(0.075)
            self.world.set_gripper(0.075)
            self.lift_off()
        self.push_in(drop, e)
        self.align(drop, e)  # centred along its length, pushed from whichever end sticks out
        ok = self.confirm(centre)
        # (operator, 2026-11-13) then sideways onto its neighbour if it does not touch it: set down SIDE_GAP away, it usually does not
        gap, to_nb = self.side_gap(drop, layer, slot)
        if gap is not None and gap >= 0.002:
            if self.push_end(drop - to_nb * (BLOCK_W / 2), -to_nb, gap + 0.001, "push it sideways onto its neighbour") is not None:
                ok = self.confirm(centre)
                gap2, _ = self.side_gap(drop + to_nb * gap, layer, slot)
        print(f"STACKED: layer {layer} slot {slot}, {'confirmed' if ok else 'NOT confirmed'}", flush=True)
        return ok

    def guarded_lower(self, lower):
        """Lower the held block until it sits. A force stop counts as contact only within 16 mm of the line's end (the line ends 4 mm below the
        planned contact); higher up it is a false trigger (2026-11-13, marker 91: the guard stopped 1 cm into the 7 cm descent, the hand let go
        and the block fell about 6 cm onto the tower): keep the block, settle, re-zero the force reading and lower on."""
        end = self.tcp_pose(lower[-1])[0]
        time.sleep(0.6)  # the carry has just ended: the force reading taken at the start of the guarded move must be a still one
        for attempt in range(4):
            res = self.move_line(lower, 0.010, 0.03, "lower onto the tower", force_limit=PLACE_FORCE, stop_on_force=True)
            if not res.get("stopped_by_force"):
                return "reached the place height"
            if self.live:
                self.arm.q = np.array(self.arm.real_state()["q"])
            hz = float(self.tcp_now()[2] - end[2])
            if hz <= 0.016:
                return f"stopped on contact, {1000 * (hz - 0.004):+.0f} mm from the planned contact"
            print(f"lowering stopped {1000 * hz:.0f} mm above the end of the line ({res.get('reason')}): not letting go; settling, then lowering on",
                  flush=True)
            time.sleep(0.8)
            R = self.hand_R_now()
            lower = self.tcp_line(self.tcp_now(), end, R, R, self.arm.q, check=False)
            if lower is None or len(lower) < 2:
                raise RuntimeError("no straight line down from where the lowering stopped: the block is still in the hand")
        raise RuntimeError("the lowering keeps stopping above the tower: the block is still in the hand")

    def replace_held(self, d_xy, shifts=(0.020, 0.030, 0.040), above_end=0.031):
        """(2026-11-14, marker 51) The held block came down with its edge on a neighbour (the top blocks are a little turned) and the guard
        kept it in the hand ``above_end`` above the end of its lowering line. Lift 4 cm, move it ``shift`` along ``d_xy`` (towards the free
        slot), lower with the guard; still stopped high -> lift and the next shift. Let go only on a low contact or at the line's end."""
        p0, R = self.tcp_now(), self.hand_R_now()
        d = np.array([d_xy[0], d_xy[1], 0.0]) / np.linalg.norm(d_xy)
        z_end = p0[2] - above_end
        up = np.array([0.0, 0.0, 0.040])
        for shift in shifts:
            here = self.tcp_now()
            lift = self.tcp_line(here, here + up if here[2] < p0[2] + 0.030 else here, R, R, self.arm.q, check=False)
            if lift is not None and len(lift) > 1:
                self.move_line(lift, 0.02, 0.05, "lift the block 4 cm")
            top = self.tcp_now()
            target = p0 + d * shift
            side = self.tcp_line(top, np.array([target[0], target[1], top[2]]), R, R, self.arm.q, check=False)
            if side is None:
                raise RuntimeError("no straight sideways line: the block is still in the hand")
            self.move_line(side, 0.01, 0.03, f"move it {1000 * shift:.0f} mm towards the free slot")
            lower = self.tcp_line(self.tcp_now(), np.array([target[0], target[1], z_end]), R, R, self.arm.q, check=False)
            time.sleep(0.6)
            res = self.move_line(lower, 0.010, 0.03, "lower onto the tower", force_limit=PLACE_FORCE, stop_on_force=True)
            if self.live:
                self.arm.q = np.array(self.arm.real_state()["q"])
            hz = float(self.tcp_now()[2] - z_end)
            if not res.get("stopped_by_force") or hz <= 0.016:
                print(f"set down {1000 * shift:.0f} mm towards the free slot ({1000 * hz:+.0f} mm from the line's end)", flush=True)
                if self.live:
                    self.arm.set_gripper(0.075)
                self.world.set_gripper(0.075)
                print("lifted:", self.lift_off(), flush=True)
                return shift
            print(f"still stopped {1000 * hz:.0f} mm high after a {1000 * shift:.0f} mm move: not letting go", flush=True)
        raise RuntimeError("the block still rests on a neighbour after every shift: it is still in the hand")

    def push_end(self, end_face, s, dist, label):
        """Push a block lying on the top by its end face ``end_face`` (unit ``s`` points out of that face) ``dist`` inwards: fingers closed,
        outside the tower, their tips 5 mm above the block's bottom; slow, stopping on PUSH_IN_FORCE. The hand as it is, else turned about
        the vertical (the far end of the tower top needs another hand turn). Returns how far it pushed (m) or None when it found no motion."""
        h = self.state["tower"]["layer_height_m"]
        Rcur = self.hand_R_now()
        # the pushes are made with the hand VERTICAL, whatever the grasp was (a horizontal grasp would push with the fingertips and overshoot);
        # of the two vertical hands, the one turned least from the current hand about the vertical
        Rv = [self.grasp_rotation(s, 0, sg) for sg in (1.0, -1.0)]
        R0 = min(Rv, key=lambda R: abs((math.atan2(R[1, 0], R[0, 0]) - math.atan2(Rcur[1, 0], Rcur[0, 0]) + math.pi) % (2 * math.pi) - math.pi))
        if self.live:
            self.arm.set_gripper(PUSH_FINGERS)
        for w in (self.world, self.stroke_world):
            w.set_gripper(0.0)
        try:
            z = np.array([0, 0, -h / 2 + 0.005 + 0.015])  # the TCP ~15 mm above the fingertips
            start = end_face + s * (FINGER_HALF + 0.015) + z
            stop = end_face + s * FINGER_HALF - s * dist + z
            above = start + np.array([0, 0, 0.05])
            plan, why = None, []
            # (2026-11-17, block 22 on layer 22 slot 0 at 70 cm, pushed sideways from the far side: the vertical hand is past the arm's reach
            # there) then the hand leaned along the block, about the push direction: the closed fingers still press square on the face
            Ks = np.array([[0, -s[2], s[1]], [s[2], 0, -s[0]], [-s[1], s[0], 0]])
            options = [(t, 0.0) for t in (0.0, math.pi, math.pi / 2, -math.pi / 2)] + \
                      [(t, math.radians(ln)) for ln in (-20, 20, -35, 35, -50, 50) for t in (0.0, math.pi)]
            for turn, lean in options:
                Rz = np.array([[math.cos(turn), -math.sin(turn), 0], [math.sin(turn), math.cos(turn), 0], [0, 0, 1.0]])
                R = Rz @ (np.eye(3) + math.sin(lean) * Ks + (1 - math.cos(lean)) * Ks @ Ks) @ R0
                over = self.tcp_line(self.tcp_now(), above, Rcur, R, self.arm.q) if np.allclose(Rcur[:, 2], R[:, 2], atol=0.05) else None
                if over is None:  # a long way round (or the hand must turn to vertical first): plan it free in the gripper's world, then the straight lines
                    # (2026-11-17, block 22 on layer 22 slot 0, pushed from the robot's side: two seeds found no pose above it for any hand turn)
                    home_q = np.array([0, -0.3, 0, -2.0, 0, 1.8, 0.785])
                    rng_s = np.random.default_rng(5)
                    seeds_ab = [self.arm.q, home_q, *[home_q + rng_s.normal(0, 0.6, 7) for _ in range(30)]]
                    q_ab = next((q for q in (self.tcp_ik(above, R, sd) for sd in seeds_ab) if q is not None and not self.grip_world.collisions(q)), None)
                    path = None if q_ab is None else self.grip_plan(self.arm.q, q_ab, label)
                    if path is None:
                        why.append(f"turn {math.degrees(turn):.0f}/lean {math.degrees(lean):.0f}: " + ("no pose above the start" if q_ab is None else "no free path to above it"))
                        continue
                    down = self.tcp_line(above, start, R, R, q_ab)
                else:
                    path, down = None, self.tcp_line(above, start, R, R, over[-1])
                push = None if down is None else self.tcp_line(start, stop, R, R, down[-1], check=False)
                if push is not None:
                    plan = (over, path, down, push, R)
                    break
                why.append(f"turn {math.degrees(turn):.0f}/lean {math.degrees(lean):.0f}: " + ("no line down behind it" if down is None else "no push line (IK)"))
            if plan is None:
                print(f"{label}: no motion behind the block's end ({'; '.join(why)})", flush=True)
                return None
            over, path, down, push, R = plan
            if abs(math.degrees(math.acos(float(np.clip(R[2, 2], -1, 1)))) - 180) > 1:
                print(f"{label}: the hand leaned {180 - math.degrees(math.acos(float(np.clip(R[2, 2], -1, 1)))):.0f} deg along the block (a vertical hand does not reach)", flush=True)
            if over is not None:
                self.move_line(over, 0.04, 0.1, "behind the block's end")
            else:
                self.run(path, "round to the block's end", validate=False)
            self.move_line(down, 0.02, 0.05, "down behind it")
            p0 = self.tcp_now()
            res = self.move_line(push, 0.008, 0.02, label, force_limit=PUSH_IN_FORCE, stop_on_force=True)
            pushed = max(0.0, float(np.dot(p0 - self.tcp_now(), s)) - 0.015)  # the first 15 mm close the gap to the end face
            print(f"{label}: {1000 * pushed:.0f} of {1000 * dist:.0f} mm" + (f" (stopped on {res.get('reason', 'force')})" if res.get("stopped_by_force") else ""),
                  flush=True)
            back = self.tcp_line(self.tcp_now(), self.tcp_now() + s * 0.02 + np.array([0, 0, 0.06]), R, R, self.arm.q, check=False)
            if back is not None:
                self.move_line(back, 0.04, 0.1, "away from the pushed block")
                if self.live:  # (operator, 2026-11-17: "always release it when not using") clear of the block: the fingers open again
                    self.arm.set_gripper(0.075)
            return pushed
        finally:
            for w in (self.world, self.stroke_world):
                w.set_gripper(0.08)

    def push_in(self, drop, e):
        """(operator, 2026-11-13) The block was set down INSERT_OUT out along its length (``e``: towards the gripped end): push its end face in
        until it is PUSH_IN_PROUD short of flush (then align() centres it from both ends as measured)."""
        return self.push_end(drop + e * (INSERT_OUT + extraction.BLOCK_LENGTH / 2), e, INSERT_OUT - PUSH_IN_PROUD, "push the block in") is not None

    def along_offset(self, centre, e):
        """From above the slot: how far the top block's middle sits from ``centre`` along ``e`` (its length), from its two ends in the depth
        image (top surface band). None if they are not both seen."""
        if not self.live:
            return 0.0
        h = self.state["tower"]["layer_height_m"]
        self.goto(self.camera_down_pose(np.array([centre[0], centre[1], centre[2] + h / 2])), "look at the block's ends")
        time.sleep(0.4)
        P = self.depth_points(6)
        w = np.array([-e[1], e[0], 0.0])
        rel = P[:, :2] - centre[:2]
        a, c = rel @ e[:2], rel @ w[:2]
        core = (np.abs(a) < 0.040) & (np.abs(c) < 0.015)
        if core.sum() < 30:
            print("align: too few depth points on the block", flush=True)
            return None
        zt = float(np.median(P[core, 2]))
        band = (np.abs(c) < 0.018) & (np.abs(P[:, 2] - zt) < 0.006) & (np.abs(a) < 0.16)
        bins = np.arange(-0.16, 0.1605, 0.001)
        occ = np.histogram(a[band], bins=bins)[0] >= 3
        mid = int(np.searchsorted(bins, 0.0))
        if not occ[mid]:
            print("align: the block's middle is not seen", flush=True)
            return None
        lo = mid
        while lo > 0 and occ[lo - 1]:
            lo -= 1
        hi = mid
        while hi < len(occ) - 1 and occ[hi + 1]:
            hi += 1
        a_lo, a_hi = bins[lo], bins[hi + 1]
        length = a_hi - a_lo
        print(f"align: block ends at {1000 * a_lo:+.0f} / {1000 * a_hi:+.0f} mm along it (length seen {1000 * length:.0f} mm)", flush=True)
        if not 0.135 < length < 0.170 or lo == 0 or hi == len(occ) - 1:
            print("align: the ends are not clear in the depth image", flush=True)
            return None
        # relative to the layer below in the SAME image (2026-11-13, marker 63: the absolute ends moved 4-13 mm between looks from different
        # poses; the blur and the camera pose shift both edges alike): the layer below spans the tower along e too, seen beside the block
        low = (np.abs(P[:, 2] - (zt - h)) < 0.006) & (np.abs(c) > 0.030) & (np.abs(c) < 0.075) & (np.abs(a) < 0.16)
        occ2 = np.histogram(a[low], bins=bins)[0] >= 3
        if occ2[mid]:
            lo2 = mid
            while lo2 > 0 and occ2[lo2 - 1]:
                lo2 -= 1
            hi2 = mid
            while hi2 < len(occ2) - 1 and occ2[hi2 + 1]:
                hi2 += 1
            l_lo, l_hi = bins[lo2], bins[hi2 + 1]
            if 0.135 < l_hi - l_lo < 0.170 and lo2 > 0 and hi2 < len(occ2) - 1:
                off = 0.5 * (a_lo + a_hi) - 0.5 * (l_lo + l_hi)
                print(f"align: layer below from {1000 * l_lo:+.0f} to {1000 * l_hi:+.0f} mm: the block sits {1000 * off:+.1f} mm off its middle",
                      flush=True)
                return off
        print("align: the layer below is not clear beside the block: measured against the planned centre", flush=True)
        return 0.5 * (a_lo + a_hi)

    def align(self, centre, e):
        """(operator, 2026-11-13) After stacking: ONE correction along the block's length, from the end that sticks out, then no more (with
        repeated looks it pushed back and forth on the depth's few-mm noise, marker 63). The sideways push onto a neighbour is the other one."""
        off = self.along_offset(centre, e)
        if off is None:
            return False
        if abs(off) <= ALIGN_TOL:
            print(f"align: centred ({1000 * off:+.1f} mm)", flush=True)
            return True
        s = e * (1.0 if off > 0 else -1.0)
        end_face = centre + e * off + s * extraction.BLOCK_LENGTH / 2
        return self.push_end(end_face, s, abs(off), f"align: push {1000 * abs(off):.0f} mm in from the {'gripped' if off > 0 else 'other'} end") is not None

    # ------------------------------------------------------------------ re-grasp on the table (operator, 2026-11-14)
    TABLE_DROPS = (0.025, 0.04, 0.06, 0.08)  # m the block's bottom above the table when it is let go (level, far from the tower), lowest first

    TABLE_OUTLINE_KNOWN = False  # (2026-11-14) the model's table reaches past the real (blue) one: no table set-down until it is measured

    def table_spot(self, a, R, g_in):
        """A free place on the table for the held block (its axis ``a``, gripped ``g_in`` from that end, hand rotation R kept): reachable,
        clear of everything with the block in the model, >= 28 cm from the tower centre and 18 cm from the tool. (TCP, joints) or None."""
        if not self.TABLE_OUTLINE_KNOWN:
            raise RuntimeError("the real table outline is not modelled yet (2026-11-14: a block was let go past its edge): no table set-down")
        t = self.state["tower"]
        tc = np.array(t["center_base_xy_m"])
        sock = np.array(self.pick["cube_center_m"][:2])
        home = np.array([0, -0.3, 0, -2.0, 0, 1.8, 0.785])
        rng = np.random.default_rng(3)
        seeds = [self.arm.q, home, *[home + rng.normal(0, 0.5, 7) for _ in range(12)]]
        cands = [np.array([x, y]) for x in np.arange(0.20, 0.56, 0.04) for y in np.arange(-0.45, 0.30, 0.04)]
        cands = [c for c in cands if np.linalg.norm(c - tc) > 0.28 and np.linalg.norm(c - sock) > 0.18]
        cands.sort(key=lambda c: np.linalg.norm(c - np.array([0.30, -0.20])))  # nearer the robot first: the re-grasp from above must reach

        def regrasp_ok(cxy, a2):
            # (2026-11-14, dry run) a spot is only good if the block lying there can be grasped again at one end from above
            zc = t["table_z_m"] + BLOCK_H / 2
            for n in (a2, -a2):
                face = np.array([*(cxy + n[:2] * extraction.BLOCK_LENGTH / 2), zc])
                for tilt in (0, 15, 30):
                    for sgn in (1.0, -1.0):
                        Rg = self.grasp_rotation(n, tilt, sgn)
                        gp = face - n * G_IN + np.array([0, 0, Z_UP])
                        qg = next((qq for qq in (self.tcp_ik(gp, Rg, sd) for sd in seeds[:4]) if qq is not None), None)
                        if qg is not None and not self.grip_world.collisions(qg):
                            return True
            return False

        # the hand stays level (the block flat): its body reaches ~5 cm above and below the fingertips, so the lowest drop that clears the
        # table (2026-11-14: at 2.5 cm no spot)
        # the hand may turn about the vertical with the block (its heading on the table does not matter; it stays flat)
        turns = [np.array([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]])
                 for th in np.radians(np.arange(0, 360, 30))]
        for drop_h in self.TABLE_DROPS:
            z = t["table_z_m"] + drop_h + BLOCK_H / 2 + Z_UP
            for cxy in cands:
                for Rz in turns:
                    R2, a2 = Rz @ R, Rz @ a
                    tcp = np.array([*(cxy + a2[:2] * (extraction.BLOCK_LENGTH / 2 - g_in)), z])
                    for sd in seeds[:6]:
                        q = self.tcp_ik(tcp, R2, sd)
                        if q is not None and not self.grip_world.collisions(q):
                            pre = self.tcp_line(tcp, tcp + np.array([0, 0, 0.12]), R2, R2, q, world=self.grip_world)
                            if pre is not None and regrasp_ok(cxy, a2):
                                print(f"table spot {np.round(1000 * cxy, 0).tolist()} mm, block let go {100 * drop_h:.1f} cm above the table", flush=True)
                                return tcp, q, pre[::-1], R2, a2
                            break
        return None

    def lay_on_table(self, a, R, g_in):
        """Put the held block down on the table, level, and let it go 2.5 cm above it; back off along the fingers. Returns the block's
        centre as set down (table height)."""
        pose = self.held_pose(a, R, g_in)
        self.holding_block(pose)
        try:
            found = self.table_spot(a, R, g_in)
            if found is None:
                raise RuntimeError("no free, reachable place on the table for the held block")
            tcp, q_down, down, R_t, a_t = found
            p0 = self.tcp_now()
            up = self.tcp_line(p0, p0 + np.array([0, 0, 0.08]), R, R, self.arm.q, check=False)
            if up is not None and self.arm_clear(up):
                self.move_line(up, 0.03, 0.1, "lift the block 8 cm")
            path = self.grip_plan(self.arm.q, down[0], "to above the table spot")
            if path is None:
                raise RuntimeError("no free path with the block to the table spot")
            self.run(path, "carry the block to the table", validate=False)
            res = self.move_line(down, 0.02, 0.05, "down to just above the table", force_limit=PLACE_FORCE, stop_on_force=True)
            if self.live:
                self.arm.q = np.array(self.arm.real_state()["q"])
            print(f"above the table: {'stopped on contact' if res.get('stopped_by_force') else 'reached'}", flush=True)
        finally:
            self.holding_block(None)
        if self.live:
            self.arm.set_gripper(0.060)  # each finger ~15 mm off the block (the lower one is still above the table)
        self.world.set_gripper(0.060)
        self.pinch = False  # released: whatever grasp brought it here, the next one is the usual one
        p, Rn = self.tcp_now(), self.hand_R_now()
        for dd in (0.08, 0.06, 0.04):
            back = self.tcp_line(p, p - Rn[:, 2] * dd, Rn, Rn, self.arm.q, check=False)
            if back is not None and self.arm_clear(back):
                self.move_line(back, 0.03, 0.1, f"back along the fingers {100 * dd:.0f} cm")
                break
        p2 = self.tcp_now()
        upl = self.tcp_line(p2, p2 + np.array([0, 0, 0.10]), Rn, Rn, self.arm.q, check=False)
        if upl is not None and self.arm_clear(upl):
            self.move_line(upl, 0.05, 0.1, "up 10 cm")
        c = tcp - a_t * (extraction.BLOCK_LENGTH / 2 - g_in) - np.array([0, 0, Z_UP])
        c[2] = self.state["tower"]["table_z_m"] + BLOCK_H / 2
        print(f"block let go on the table near {np.round(1000 * c, 0).tolist()} mm", flush=True)
        self.table_axis_guess = a_t
        return c

    def find_on_table(self, c_guess):
        """Look down at the block lying on the table: (centre, unit axis) from the depth points of its top face. Dry run: the guess."""
        q = self.camera_down_pose(np.array([c_guess[0], c_guess[1], c_guess[2] + BLOCK_H / 2]), dists=(0.30, 0.25, 0.35))
        self.goto(q, "look at the block on the table")
        if not self.live:
            return np.asarray(c_guess, float), getattr(self, "table_axis_guess", None)
        time.sleep(0.5)
        P = self.depth_points(6)
        zt = self.state["tower"]["table_z_m"]
        m = (np.abs(P[:, 2] - (zt + BLOCK_H)) < 0.010) & (np.linalg.norm(P[:, :2] - c_guess[:2], axis=1) < 0.15)
        if m.sum() < 300:
            raise RuntimeError(f"the block on the table is not seen ({int(m.sum())} points of its top face)")
        Q = P[m, :2]
        ctr = Q.mean(axis=0)
        w, v = np.linalg.eigh(np.cov((Q - ctr).T))
        ax = v[:, int(np.argmax(w))]
        ext = (Q - ctr) @ ax
        print(f"block on the table: centre {np.round(1000 * ctr, 0).tolist()} mm, length seen {1000 * (ext.max() - ext.min()):.0f} mm, "
              f"heading {np.degrees(np.arctan2(ax[1], ax[0])):.0f} deg", flush=True)
        return np.array([ctr[0], ctr[1], zt + BLOCK_H / 2]), np.array([ax[0], ax[1], 0.0])

    def regrasp_and_stack(self, bid, c, ax):
        """Grasp the block lying on the table at one end from above (the usual far-end grasp, no pull) and stack it as every pulled block."""
        layer, slot, centre = self.top_look()
        drop, _ = self.drop_point(layer, slot, centre)
        if ax is None:
            b = self.state["blocks"][str(bid)]
            ax = np.array([math.cos(math.radians(b["yaw_deg"])), math.sin(math.radians(b["yaw_deg"])), 0.0])
        def from_table(grasp, R, g_in, q_at, n):
            # (2026-11-14) the block lies on the table (in contact in the model): straight up 5 cm first, the carry from there
            up = self.tcp_line(grasp, grasp + np.array([0, 0, 0.05]), R, R, q_at, check=False)
            if up is None or not self.arm_clear(up):
                return None
            plan = self.plan_carry(2 * bid, grasp + np.array([0, 0, 0.05]), n, R, g_in, 0.002, layer, drop, up[-1])
            return None if plan is None else (up, plan)

        for n in (ax, -ax):
            face = c + n * extraction.BLOCK_LENGTH / 2
            best = self.plan_grasp(face, n, 0.002, accept=lambda cc, n=n: from_table(cc[6], cc[0], cc[1], cc[5][0], n) is not None,
                                   short_check=False)
            if best is not None:
                break
        else:
            raise RuntimeError("no grasp of the block on the table with a carry to the top")
        R, g_in, path, _, down, pull, grasp, tilt = best
        print(f"re-grasp on the table: hand tilted {tilt:.0f} deg, pads {1000 * g_in:.0f} mm from its end", flush=True)
        self.arm_open()
        self.run(path, "to above the block on the table", validate=False)
        self.move_line(down, 0.02, 0.05, "down around the block")
        if self.live:
            res = self.arm.grasp(BLOCK_W, speed=0.04, force=GRASP_FORCE, eps_inner=0.008, eps_outer=0.008)
            if not res["success"] or not 0.040 < res["width"] < 0.058:
                self.arm.set_gripper(0.08)
                raise RuntimeError(f"re-grasp on the table failed ({res}); the block stays on the table")
            print(f"grasped: width {1000 * res['width']:.1f} mm", flush=True)
        self.world.set_gripper(BLOCK_W)
        got = from_table(grasp, R, g_in, self.arm.q, n)
        if got is None:
            raise RuntimeError("no lift and carry to the top slot with the re-grasped block in the hand")
        up, plan = got
        self.move_line(up, 0.03, 0.1, "lift the block off the table")
        return self.carry_and_place(plan, drop, layer, slot, centre)

    def arm_clear(self, qs, step=4):
        """The arm's links (not the hand, fingers or camera: those work at the block) keep the gripper world's 12 mm from everything along
        the samples (2026-11-14: a retreat line passed link 3 within 3-12 mm of layer 10)."""
        for i in range(0, len(qs), step):
            if any(not any(k in c for k in ("finger", "fh_hand", "camera", "held_block")) for c in self.grip_world.collisions(np.asarray(qs[i]))):
                return False
        return True

    def lift_off(self):
        """The open hand off the block it just set down: straight up 10 cm, else back along the fingers (they slide straight off the block),
        else shorter lifts (2026-11-13, marker 91 on layer 18 with the hand tilted 10 deg: no IK for the 10 cm vertical line)."""
        p, R = self.tcp_now(), self.hand_R_now()
        if getattr(self, "pinch", False):  # fingers above and below the block: straight up the lower one would hit it; out along the fingers
            # (2026-11-14, dry run of block 20) checked against the tower: at the edge of the arm's reach the unchecked line swung the elbow
            # into layers 10-14
            up = np.array([0.0, 0.0, 1.0])
            for vec, label in [(-R[:, 2] * dd, f"back along the fingers {100 * dd:.0f} cm") for dd in (0.10, 0.08, 0.06, 0.04, 0.03, 0.025)] + \
                              [((-R[:, 2] + up) / math.sqrt(2) * dd, f"back along the fingers and up {100 * dd:.0f} cm") for dd in (0.08, 0.06, 0.04)]:
                back = self.tcp_line(p, p + vec, R, R, self.arm.q, check=True)
                if back is None or not self.arm_clear(back):
                    continue
                self.move_line(back, 0.03, 0.1, f"off the placed block: {label}")
                self.pinch = False
                p2 = self.tcp_now()
                for up_d in (0.06, 0.04, 0.02):
                    ln = self.tcp_line(p2, p2 + up * up_d, R, R, self.arm.q, check=True)
                    if ln is not None and self.arm_clear(ln):
                        self.move_line(ln, 0.05, 0.1, f"then up {100 * up_d:.0f} cm")
                        break
                return label + ", then up"
            raise RuntimeError("no collision-free line off the block after a top-bottom grasp: the open hand stays where it is (operator)")
        # (2026-11-17) every line checked, the arm's links 12 mm from the tower included: an unchecked 10 cm lift from beside layer 6 (a
        # recovery after a hot-hand stop, hand tilted 40 deg) swung the forearm ~33 mm into the modelled upper layers; the hand's own contact
        # with the block it just let go is left out of the check (stroke world: target out, 3 mm), the arm's links are not
        for d, label in ((np.array([0, 0, 0.10]), "up 10 cm"), (-R[:, 2] * 0.10, "back along the fingers 10 cm"),
                         (np.array([0, 0, 0.06]), "up 6 cm"), (-R[:, 2] * 0.06, "back along the fingers 6 cm"),
                         (np.array([0, 0, 0.04]), "up 4 cm"), (-R[:, 2] * 0.04, "back along the fingers 4 cm")):
            up = self.tcp_line(p, p + d, R, R, self.arm.q, check=False)
            # the hand may stay in the contacts it starts with (the fingers at the block they just let go, the tower edge); nothing new on
            # the way, and the arm's links keep 12 mm from the tower all along
            start_hits = set(self.stroke_world.collisions(np.asarray(self.arm.q, float)))
            if up is not None and all(set(self.stroke_world.collisions(up[i])) <= start_hits for i in range(0, len(up), 4)) and self.arm_clear(up):
                self.move_line(up, 0.05, 0.1, f"off the placed block: {label}")
                return label
        raise RuntimeError("no checked straight line off the block: the open hand stays where it is")

    # ------------------------------------------------------------------ the block in the hand
    def tcp_pose(self, q):
        pos, rot = self.world.flange_pose(q)
        R_WH = rot @ push19.R_FH
        return pos - self.base_pos + TCP_OFF * R_WH[:, 2], R_WH

    def block_points(self, p, R, held):
        """Points of the held block (grid on its volume) for the hand at TCP ``p`` and rotation ``R``; ``held`` = the block in hand coordinates."""
        o, a, c, v = held
        L, W, H = extraction.BLOCK_LENGTH, BLOCK_W, self.state["tower"]["layer_height_m"]
        g = np.array([[i, j, k] for i in np.linspace(-0.5, 0.5, 9) for j in (-0.5, 0, 0.5) for k in (-0.5, 0.5)])
        return p + R @ o + (g[:, :1] * L) * (R @ a) + (g[:, 1:2] * W) * (R @ c) + (g[:, 2:3] * H) * (R @ v)

    def block_clear(self, pts, skip, margin=0.010):
        """No point of the held block within ``margin`` of a tower block (the scan's poses; ``skip`` = the held one) or the table."""
        h = self.state["tower"]["layer_height_m"]
        if np.any(pts[:, 2] < self.state["tower"]["table_z_m"] + margin):
            return False
        for nb, b in self.state["blocks"].items():
            if int(nb) == skip:
                continue
            yaw = math.radians(b["yaw_deg"])
            u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            w = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
            rel = pts - np.asarray(b["position_base_m"])
            if np.any((np.abs(rel @ u) < extraction.BLOCK_LENGTH / 2 + margin) & (np.abs(rel @ w) < BLOCK_W / 2 + margin) & (np.abs(rel[:, 2]) < h / 2 + margin)):
                return False
        return True

    def line_with_block(self, p0, p1, R0, R1, q0, held, skip, margin=CARRY_MARGIN):
        qs = self.tcp_line(p0, p1, R0, R1, q0)
        if qs is None:
            return None
        return qs if self.path_block_clear(qs, held, skip, margin, step=None) else None

    def path_block_clear(self, qs, held, skip, margin=CARRY_MARGIN, step=0.01):
        """The held block (``held`` from held_tcp) keeps ``margin`` from every scanned block and the table along the joint path ``qs``
        (waypoints, interpolated every ``step`` rad; ``step=None``: qs is already dense, every 5th sample is checked)."""
        if step is None:
            samples = [qs[i] for i in list(range(0, len(qs), 5)) + [len(qs) - 1]]
        else:
            samples = [qs[0]]
            for a, b in zip(qs[:-1], qs[1:]):
                k = max(1, int(np.ceil(np.max(np.abs(np.asarray(b) - np.asarray(a))) / step)))
                samples += [np.asarray(a) + (np.asarray(b) - np.asarray(a)) * (j / k) for j in range(1, k + 1)]
        for q in samples:
            pp, RR = self.tcp_pose(q)
            if not self.block_clear(self.block_points(pp, RR, held), skip, margin):
                return False
        return True

    def held_tcp(self, n, R, g_in):
        """The held block relative to the TCP in hand axes, for block_points: (centre, length axis, width axis, height axis)."""
        o = R.T @ (-n * (extraction.BLOCK_LENGTH / 2 - g_in) - np.array([0, 0, Z_UP]))
        return o, R.T @ n, R.T @ np.array([-n[1], n[0], 0.0]), R.T @ np.array([0, 0, 1.0])

    def held_pose(self, n, R, g_in):
        """The block in the hand frame (centre, rotation) as gripped: pads G_IN in from its far end, Z_UP above its mid-height."""
        a_h, c_h, v_h = R.T @ n, R.T @ np.array([-n[1], n[0], 0.0]), R.T @ np.array([0, 0, 1.0])
        o_h = R.T @ (-n * (extraction.BLOCK_LENGTH / 2 - g_in) - np.array([0, 0, Z_UP])) + np.array([0, 0, TCP_OFF])
        return o_h, np.column_stack([a_h, c_h, v_h])

    def holding_block(self, pose):
        for w in (self.world, self.stroke_world, self.grip_world):  # the free-space planner's world keeps the held block CARRY_MARGIN clear
            # (no runtime growth of the box: MuJoCo's mid-phase keeps the compiled size and misses part of it; the free-space planner
            # checks the CARRY_MARGIN against the scanned blocks instead, see plan_carry)
            w.set_held_block(*(pose if pose is not None else (None, None)))
            w.set_gripper(BLOCK_W if pose is not None else 0.08)  # the fingers closed on the block while it is held

    def plan_carry(self, marker, grasp, n, R, g_in, pull_len, layer, centre, q_pull_end, pull_dir=None):
        """From the end of the pull to the top slot, with the block in the hand part of the collision model (survey.set_held_block): lift 3 cm
        and back off 3 cm (straight), a planned free-space move to 7 cm above the slot with the block turned to the layer's direction, then
        straight down (the last 10 mm unchecked: the block comes to rest on the layer below). Returns (lines before, path, lowering) or None."""
        pose = self.held_pose(n, R, g_in)
        held, skip = self.held_tcp(n, R, g_in), marker // 2
        self.holding_block(pose)
        pd = n if pull_dir is None else np.asarray(pull_dir, float)  # a dragged block leaves along pull_dir, not its own axis n
        try:
            p_end = grasp + pd * pull_len
            back = lift = None
            # away from the tower first, then up (2026-11-13: lifting first, the held block touched the tower twice); every line keeps
            # CARRY_MARGIN between the held block and the scanned blocks
            for off, up in ((0.03, 0.05), (0.02, 0.05), (0.0, 0.05), (0.0, 0.03)):
                b = self.line_with_block(p_end, p_end + pd * off, R, R, q_pull_end, held, skip) if off > 0 else np.array([q_pull_end])
                if b is None:
                    continue
                top = p_end + pd * off
                lft = self.line_with_block(top, top + np.array([0, 0, up]), R, R, b[-1], held, skip)
                if lft is None or self.grip_world.collisions(lft[-1]):
                    continue
                back, lift = b, lft
                break
            if lift is None:
                print("  carry: no straight back-off and lift with the block clear of the tower", flush=True)
                return None
            along, _ = self.layer_frame(layer)
            rng = np.random.default_rng(2)
            home = np.array([0, -0.3, 0, -2.0, 0, 1.8, 0.785])
            seeds = [lift[-1], home, *[home + rng.normal(0, 0.5, 7) for _ in range(40)]]
            why = {}
            for e in (along, -along):  # the block's far end may point either way along its new layer
                ang = math.atan2(e[1], e[0]) - math.atan2(n[1], n[0])
                Rp = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1.0]]) @ R
                # set down 75 % onto the slot, the gripped end INSERT_OUT outside the tower (the fingers never come down between blocks)
                tcp_place = centre + e * (INSERT_OUT + extraction.BLOCK_LENGTH / 2 - g_in) + np.array([0, 0, Z_UP])
                above = tcp_place + np.array([0, 0, 0.07])
                q_above = next((q for q in (self.tcp_ik(above, Rp, sd) for sd in seeds) if q is not None and not self.grip_world.collisions(q)), None)
                if q_above is None:
                    why["above the slot"] = why.get("above the slot", 0) + 1
                    continue
                low1 = self.line_with_block(above, tcp_place + np.array([0, 0, 0.010]), Rp, Rp, q_above, held, skip, margin=0.003)
                if low1 is None:
                    bad = self.tcp_line(above, tcp_place + np.array([0, 0, 0.010]), Rp, Rp, q_above, check=False)
                    why["lowering " + ("IK" if bad is None else str(next((self.stroke_world.collisions(x)[:1] for x in bad[::4] if self.stroke_world.collisions(x)), "")))] = 1
                    continue
                low2 = self.tcp_line(tcp_place + np.array([0, 0, 0.010]), tcp_place + np.array([0, 0, -0.004]), Rp, Rp, low1[-1], check=False)
                if low2 is None:
                    continue
                # the planner's validity test includes the held block's CARRY_MARGIN from the SCANNED blocks (its own tower is nominal)
                base_col = self.grip_world.collisions

                def col(q, _base=base_col):
                    c = _base(q)
                    if c:
                        return c
                    pp, RR = self.tcp_pose(q)
                    return [] if self.block_clear(self.block_points(pp, RR, held), skip, CARRY_MARGIN) else ["held block / scanned tower"]

                self.grip_world.collisions = col
                try:
                    path = self.grip_plan(lift[-1], q_above, "carry the block to the top", timeout=15,
                                          accept=lambda p: self.path_block_clear(p, held, skip))
                finally:
                    del self.grip_world.collisions
                if path is None:
                    why["planner"] = why.get("planner", 0) + 1
                    continue
                segs = ([(back, "back off from the tower")] if len(back) > 1 else []) + [(lift, "lift the block")]
                return segs, path, np.vstack([low1, low2[1:]]), e
            print(f"  carry: no collision-free move with the block to above the slot {why}", flush=True)
            return None
        finally:
            self.holding_block(None)

    @property
    def place_choice(self):
        """(2026-11-17) The twin's best set-down for this round (two_step_loop.plan_placement, environment FR_JENGA_PLACE): layer, slot, gap
        from the neighbour, row push past the touch (mm); None to place by the rules."""
        if not hasattr(self, "_place_choice"):
            import os
            try:
                self._place_choice = json.loads(os.environ["FR_JENGA_PLACE"]) if os.environ.get("FR_JENGA_PLACE") else None
            except ValueError:
                self._place_choice = None
        return self._place_choice

    @place_choice.setter
    def place_choice(self, v):
        self._place_choice = v

    def finish(self, ok=True):
        """(operator, 2026-11-17: "make sure to always release it when not using") A run ends with an empty hand open: fingers closed on
        nothing (under 6 mm) are opened; a held tool (~30 mm) or block (~50 mm) is left as it is for the recovery."""
        try:
            if self.live:
                w = self.arm.real_state().get("gripper_width")
                if w is not None and w < 0.006:
                    self.arm.set_gripper(0.075)
                    print("fingers opened (empty hand)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"could not open the empty hand at the end: {exc}", flush=True)
        return super().finish(ok)

    def held_slide(self):
        """(operator, 2026-11-17: "push the blocks a bit while placing before releasing ... so it can align them") The block sits on the layer,
        still in the fingers, set_down_gap from its single neighbour: slide it sideways onto the neighbour (2 mm more than the gap), stopping
        as soon as it presses on it (HELD_SLIDE_FORCE within the guard window), then it is let go. The after-release side push stays as
        the fallback for whatever gap is still measured."""
        gap, to_nb = getattr(self, "set_down_gap", 0.0), getattr(self, "to_neighbour", None)
        if to_nb is None or gap <= 0.0:
            return None
        p, R = self.tcp_now(), self.hand_R_now()
        # (operator, 2026-11-17: "push the blocks a bit while placing") the twin's row push: on past the touch, the neighbours moving with it
        pc = self.place_choice
        push = float(pc.get("push_mm", 0.0)) / 1000 if pc and getattr(self, "placing_twin", False) else 0.0
        ln = self.tcp_line(p, p + np.asarray(to_nb) * (gap + 0.002 + push), R, R, self.arm.q, check=False)
        if ln is None:
            print("held slide: no straight line sideways from here; let go where it is (the side push after it closes the gap)", flush=True)
            return None
        res = self.move_line(ln, 0.006, 0.02, "slide the held block onto its neighbour" + (f" and {1000 * push:.0f} mm on" if push > 0 else ""),
                             force_limit=ROW_PUSH_FORCE if push > 0 else HELD_SLIDE_FORCE, stop_on_force=True)
        if self.live:
            self.arm.q = np.array(self.arm.real_state()["q"])
        moved = float((self.tcp_now() - p) @ np.asarray(to_nb))
        print(f"held slide: {1000 * moved:.0f} of {1000 * (gap + 0.002 + push):.0f} mm towards the neighbour"
              + (" (stopped: it touches the neighbour)" if res.get("stopped_by_force") else ""), flush=True)
        self.side_slid = moved
        return moved

    def slide_in(self, drop, out, layer, dist=SLIDE_GAP - 0.001):
        """Push the block ``dist`` sideways, against its neighbour's side (``out`` points away from the neighbour): the fingers closed and turned
        along the block, their tips 5 mm above its bottom, on its outer side; slowly, stopping on 8 N."""
        h = self.state["tower"]["layer_height_m"]
        R0 = self.hand_R_now()
        if self.live:
            self.arm.set_gripper(PUSH_FINGERS)
        self.world.set_gripper(0.0)
        self.stroke_world.set_gripper(0.0)
        over = down = push = None
        for turn in (0.0, math.pi / 2, -math.pi / 2):  # the closed fingers as they are, or turned along the block
            Rz = np.array([[math.cos(turn), -math.sin(turn), 0], [math.sin(turn), math.cos(turn), 0], [0, 0, 1.0]])
            R1 = Rz @ R0
            start = drop + out * (BLOCK_W / 2 + 0.020) + np.array([0, 0, -h / 2 + 0.005 + 0.015])  # tips ~15 mm below the TCP
            above = start + np.array([0, 0, 0.06])
            over = self.tcp_line(self.tcp_now(), above, R0, R1, self.arm.q)
            down = None if over is None else self.tcp_line(above, start, R1, R1, over[-1])
            push = None if down is None else self.tcp_line(start, start - out * dist, R1, R1, down[-1], check=False)
            if push is not None:
                break
        if push is None:
            print(f"slide: no straight motion beside the block ({'over' if over is None else 'down' if down is None else 'push'}); left where it was let go", flush=True)
            self.stroke_world.set_gripper(0.08)
            return False
        self.move_line(over, 0.04, 0.1, "beside the placed block")
        self.move_line(down, 0.02, 0.05, "down beside it")
        res = self.move_line(push, 0.008, 0.02, "slide it in", force_limit=8.0, stop_on_force=True)
        print(f"slid sideways: {'stopped on contact' if res.get('stopped_by_force') else f'{1000 * dist:.0f} mm'}", flush=True)
        self.lift_off()
        if self.live:
            self.arm.set_gripper(0.08)
        self.stroke_world.set_gripper(0.08)
        return True

    def tcp_now(self):
        pos, rot = self.world.flange_pose(self.arm.q)
        R_WF = rot
        R_WH = R_WF @ push19.R_FH
        return pos - self.base_pos + TCP_OFF * R_WH[:, 2]

    def hand_R_now(self):
        _, rot = self.world.flange_pose(self.arm.q)
        return rot @ push19.R_FH

    def confirm(self, centre):
        """Look down at the stacked block: its top surface must read within 8 mm of where it should be."""
        h = self.state["tower"]["layer_height_m"]
        try:
            q = self.camera_down_pose(np.array([centre[0], centre[1], centre[2] + h / 2]))
            self.goto(q, "look at the stacked block")
        except RuntimeError as exc:  # (2026-11-14) never fail a placed block for its look: the rescan shows it
            print(f"confirm: no view of the stacked block ({str(exc)[:90]}): not checked, the rescan will show it", flush=True)
            return False
        time.sleep(0.4)
        if not self.live:
            return True
        P = self.depth_points(4)
        rel = np.linalg.norm(P[:, :2] - centre[:2], axis=1)
        zs = P[rel < 0.02, 2]
        if len(zs) < 30:
            print("confirm: too few depth points on the block", flush=True)
            return False
        zm = float(np.median(zs))
        print(f"confirm: block top at {1000 * zm:.0f} mm (expected {1000 * (centre[2] + h / 2):.0f})", flush=True)
        # one layer above the layer below, measured in the same image (the depth reads 7-10 mm low from up here, both surfaces alike)
        near = np.linalg.norm(P[:, :2] - centre[:2], axis=1) < 0.090
        below = P[near & (np.abs(P[:, 2] - (zm - h)) < 0.008), 2]
        if len(below) >= 30:
            dz = zm - float(np.median(below))
            print(f"confirm: {1000 * dz:.0f} mm above the layer below (one layer is {1000 * h:.0f} mm)", flush=True)
            return abs(dz - h) < 0.005
        return abs(zm - (centre[2] + h / 2)) < 0.012

    def side_gap(self, drop, layer, slot):
        """(operator, 2026-11-13) From the confirm view: the gap between the block just placed and its neighbour in the layer, measured on the
        top surfaces in the depth image across the layer. Returns (gap m, unit vector towards the neighbour) or (None, None)."""
        nb = [s for s in getattr(self, "place_taken", set()) if abs(s - slot) == 1]
        if not nb or not self.live:
            return None, None
        along, _ = self.layer_frame(layer)
        to_nb = self.slot_axis(layer) * (1.0 if nb[0] > slot else -1.0)
        P = self.depth_points(6)
        rel = P[:, :2] - drop[:2]
        a, c = rel @ along[:2], rel @ to_nb[:2]
        core = (np.abs(a) < 0.040) & (np.abs(c) < 0.015)
        if core.sum() < 30:
            print("side check: too few depth points on the block", flush=True)
            return None, to_nb
        zt = float(np.median(P[core, 2]))  # the layer's top as the depth reads it (it reads a few mm low)
        band = (np.abs(a) < 0.045) & (np.abs(P[:, 2] - zt) < 0.006)
        bins = np.arange(0.0, 0.090, 0.0005)
        occ = np.histogram(c[band], bins=bins)[0] >= 3
        i = 0
        while i < len(occ) and occ[i]:  # the placed block's top, from its middle towards the neighbour
            i += 1
        j = i
        while j < len(occ) and not occ[j]:  # the gap
            j += 1
        if j >= len(occ):
            print("side check: the neighbour's top is not seen", flush=True)
            return None, to_nb
        gap = (j - i) * 0.0005
        print(f"side check: {1000 * gap:.1f} mm between the block and its neighbour (block edge {1000 * bins[i]:.0f} mm from where it was set down)",
              flush=True)
        return gap, to_nb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--state", required=True)
    ap.add_argument("--marker", type=int)
    ap.add_argument("--reach", help="comma-separated markers: print which ones the robot can push and pull (twin only), then exit")
    ap.add_argument("--decision-dir")
    ap.add_argument("--go", action="store_true", help="no probe and no waiting: push, pull and stack straight away")
    ap.add_argument("--probe-mm", type=float, default=10.0)
    ap.add_argument("--pull-only", action="store_true", help="the block is already pushed out and the tool is in its socket: grasp, pull, stack")
    ap.add_argument("--tipped", action="store_true", help="with --pull-only: the pushed-out block has tipped over the edge below it (scan pitch): "
                                                          "grasp it square to the block, pull along it, level it in free air, stack (2026-11-17)")
    ap.add_argument("--placed", help="with --recover-home: 'x,y,z,layer,block' (mm; state block number): a block set down since the scan, "
                                     "modelled as an obstacle")
    ap.add_argument("--finish-place", help="'layer,slot,x,y,z,block' (mm; state block number): a block set down on top but not pushed in or "
                                           "aligned (a run stopped after letting go): align it once, push it onto its neighbour, confirm, home")
    ap.add_argument("--guard-test", action="store_true", help="with --recover-home: then 3 x (4 cm up, 4 cm down) in free air above the tool "
                                                              "with the placing force guard, to see whether it trips with nothing touching")
    ap.add_argument("--recover-home", action="store_true",
                    help="the block was let go on top and the run stopped: lift the open hand off and go home (refuses if the fingers hold something)")
    ap.add_argument("--restack", type=int, help="state block number of a block lying loose on the robot's stack (carried out with another "
                                                "one, 2026-12-13): lift it off by an overhanging end, set it down in a free top slot (the hand must be empty)")
    ap.add_argument("--drag", type=int, help="state block number of a block dragged out with another one: take it out along --drag-dirs and stack "
                                             "it (no tool; the hand must be empty)")
    ap.add_argument("--drag-dirs", default="", help="'dx,dy,travel_m;...' best first (from twostep.imagine_drag)")
    ap.add_argument("--no-neighbour-check", action="store_true",
                    help="skip the look for dragged neighbours after the push (the driver rescanned and decided already)")
    ap.add_argument("--neighbour-look", action="store_true",
                    help="test: only the look for dragged neighbours at --marker's far face (nothing pushed), then home; the hand must be empty")
    ap.add_argument("--tool-grip", choices=["axial", "side", "fingers"], default="axial",
                    help="how the tool is held for the probe and push: axial = rod along the fingers (the usual grasp), side = the handle gripped "
                         "from its side (2026-11-14; the loop picks it for blocks whose push line plans only that way)")
    ap.add_argument("--held-to-table", help="'pinch|side,yaw_off_deg,s_mm': the block held as the drag grasped it (top-bottom or side, its offset "
                                            "across, pads s_mm from its middle; with --drag BID): onto the table, look, re-grasp at one end, stack")
    ap.add_argument("--replace-held", help="'dx,dy': the held block rests on a neighbour: lift 4 cm, move it along this direction (towards the free "
                                           "slot) 20/30/40 mm, lower with the guard, let go (2026-11-14)")
    ap.add_argument("--reach-thorough", action="store_true", help="with --reach: the free path to the push start searched 6 x 20 s, not 2 x 4 s "
                                                                 "(the operator's blocks, 2026-11-18)")
    ap.add_argument("--reach-side", action="store_true", help="with --reach: also try the side grasp of the tool where the usual one has no push line")
    ap.add_argument("--reach-fingers", action="store_true", help="with --reach: also try the push with the closed fingers (outer slots, no tool) "
                                                                 "where neither grasp of the tool has a push line (2026-11-16)")
    a = ap.parse_args()
    if not a.ip and not a.dry_run:
        ap.error("give --ip or --dry-run")
    args = argparse.Namespace(ip=a.ip, dry_run=not a.ip, state=a.state, look=False, extract=None, output=None, go_pre=False, plan_only=False,
                              experiments=None, tool_in_hand=False, tip_cam_mm=None, snap_level=0, tool_grip=a.tool_grip)
    ts = TwoStep(args)
    ts.snap_level = 0
    ts.skip_neighbour_check = a.no_neighbour_check
    if a.reach:
        if a.reach_thorough:
            TwoStep.FREE_PATH_SEEDS, TwoStep.FREE_PATH_TIMEOUT = (6, 17, 23, 31, 47, 59), 20.0
        ts_side = ts_fing = None
        for m in [int(x) for x in a.reach.split(",") if x]:
            ok, why = ts.reachable(m)
            ch = ts.__dict__.get("_push_choice", {}).get(m)
            grip = "axial"
            if not ok and why.startswith("no push line") and a.reach_side:
                # (2026-11-14) the usual grasp has no push line: the same check with the tool gripped from its side (the rest of the check does
                # not depend on the grasp); the usual grasp stays first wherever it works
                if ts_side is None:
                    ts_side = TwoStep(argparse.Namespace(**{**vars(args), "tool_grip": "side"}))
                    ts_side.snap_level = 0
                ok, why = ts_side.reachable(m)
                ch = ts_side.__dict__.get("_push_choice", {}).get(m)
                grip = "side"
            if not ok and why.startswith("no push line") and a.reach_fingers:
                # (operator, 2026-11-16) no tool: the closed fingers push an outer-slot block from its open side
                if ts_fing is None:
                    ts_fing = TwoStep(argparse.Namespace(**{**vars(args), "tool_grip": "fingers"}))
                    ts_fing.snap_level = 0
                ok, why = ts_fing.reachable(m)
                ch = ts_fing.__dict__.get("_push_choice", {}).get(m)
                grip = "fingers"
            if ok and ch is not None:
                why += f", push to {100 * ch[0]:.0f} % out ({1000 * ch[1]:.0f} mm; {1000 * ts.already_out(m):.0f} mm out before)"
            if ok and grip == "side":
                why += ", side grasp of the tool"
            if ok and grip == "fingers":
                why += ", finger push (no tool)"
            print(f"REACH {m} {'yes' if ok else 'no'} {why}", flush=True)
        return
    try:
        if a.recover_home:  # (2026-11-13) after a stop with the block let go on top: the open hand off it, home
            width = ts.arm.real_state()["gripper_width"] if ts.live else 0.075
            # (2026-11-17) fingers closed on nothing (left closed by a push with the fingers): under 5 mm nothing is held (block ~50, tool ~30)
            if width is not None and 0.005 < width < 0.060:
                raise RuntimeError(f"the fingers are at {1000 * width:.0f} mm: they may hold the block or the tool; not moving")
            ts.arm.q = np.array(ts.arm.real_state()["q"]) if ts.live else ts.arm.q
            for w in (ts.world, ts.stroke_world, ts.grip_world):
                w.set_gripper(0.075)
            if a.placed:  # 'x,y,z mm,layer,block': the block set down since the scan, as an obstacle (its overhang unknown: INSERT_OUT both ends)
                x_, y_, z_, lay, blk = a.placed.split(",")
                ts.placed_obstacle(ts.state["blocks"][str(int(blk))]["scene_block"], np.array([float(x_), float(y_), float(z_)]) / 1000, int(lay),
                                   INSERT_OUT)
                print(f"placed block {blk} modelled on layer {lay} at ({x_}, {y_}, {z_}) mm, {1000 * INSERT_OUT:.0f} mm longer at both ends", flush=True)
            # the lift is for a hand still around a block it set down; a hand whose fingertips are well above the tower top (a look pose,
            # 2026-11-13 17:05: no straight line further up from there) goes home directly
            t = ts.state["tower"]
            top_z = t["table_z_m"] + (1 + max(b["layer"] for b in ts.state["blocks"].values())) * t["layer_height_m"]
            if ts.tcp_now()[2] > top_z + 0.10:
                print(f"fingertips {1000 * (ts.tcp_now()[2] - top_z):.0f} mm above the tower top: no lift needed", flush=True)
            elif ts.tower_clearance(np.asarray(ts.arm.q, float)) < 0.012:  # (2026-11-17) an arm link near the tower: no unchecked lift
                print(f"an arm link is {1000 * ts.tower_clearance(np.asarray(ts.arm.q, float)):.1f} mm from the tower: no lift, the escape "
                      "moves it", flush=True)
            else:
                try:
                    print("lifted:", ts.lift_off(), flush=True)
                except RuntimeError as exc:  # (2026-11-17) a folded wrist: no straight line at all; the planned move home is checked instead
                    print(f"{exc}: planning straight home from here", flush=True)
            try:
                ts.goto(np.array(ts.pick["q_pre"]), "home above the tool")
            except RuntimeError as exc:
                if "no collision-free path" not in str(exc):
                    raise
                # (2026-11-17, above marker 37's far end: link 5 inside the 12 mm margin of layers 17-19 after the lift) the way out planned
                # in the 3 mm world the straight lines use (every pose still checked against the tower), then home as usual
                print(f"home above the tool: the arm starts inside the 12 mm margin ({str(exc)[:120]}): stepping out, never closer to the tower",
                      flush=True)
                esc = ts.margin_escape(np.asarray(ts.arm.q, float), np.array(ts.pick["q_pre"]))
                if esc is None:
                    raise RuntimeError("home above the tool: no way out that keeps the arm from coming closer to the tower: it stays where it is")
                ts.run(esc, "out of the tower margin, never closer", validate=False)
                ts.goto(np.array(ts.pick["q_pre"]), "home above the tool")
            print("RECOVERED HOME", flush=True)
            if a.guard_test:  # (2026-11-17) guarded slow lines in free air above the tool: does the force guard trip with nothing touching?
                R = ts.hand_R_now()
                for k in range(3):
                    p0 = ts.tcp_now()
                    for d, lab in ((0.04, "up 4 cm"), (-0.04, "down 4 cm")):
                        ln = ts.tcp_line(ts.tcp_now(), ts.tcp_now() + np.array([0, 0, d]), R, R, ts.arm.q, check=False)
                        res = ts.move_line(ln, 0.010, 0.03, f"guard test {k + 1}: {lab}", force_limit=PLACE_FORCE, stop_on_force=True)
                        if res.get("stopped_by_force"):
                            print(f"guard test {k + 1} {lab}: STOPPED ({res.get('reason')})", flush=True)
                            if ts.live:
                                ts.arm.q = np.array(ts.arm.real_state()["q"])
                            back = ts.tcp_line(ts.tcp_now(), p0, R, R, ts.arm.q, check=False)
                            ts.move_line(back, 0.010, 0.03, "back to the start")
                            break
                ts.goto(np.array(ts.pick["q_pre"]), "home above the tool")
            return
        if a.finish_place:  # (2026-11-17) a block set down on top but not pushed in / aligned: align once, onto its neighbour, confirm, home
            lay, sl, x_, y_, z_, blk = a.finish_place.split(",")
            lay, sl, blk = int(lay), int(sl), int(blk)
            width = ts.arm.real_state()["gripper_width"] if ts.live else 0.075
            if width is not None and 0.005 < width < 0.060:
                raise RuntimeError(f"the fingers are at {1000 * width:.0f} mm: they may hold something; not moving")
            ts.arm.q = np.array(ts.arm.real_state()["q"]) if ts.live else ts.arm.q
            centre = np.array([float(x_), float(y_), float(z_)]) / 1000
            sb = ts.state["blocks"][str(blk)]["scene_block"]
            ts.placed_obstacle(sb, centre, lay, INSERT_OUT)  # where it sticks out is not known yet: both ends longer
            ts.place_taken = {int(b_["slot"]) for b_ in ts.state["blocks"].values() if b_["layer"] == lay}  # its neighbours, for side_gap
            along, _ = ts.layer_frame(lay)
            off = ts.along_offset(centre, along)
            if off is None:
                raise RuntimeError("the placed block's ends are not both seen from above: not pushing")
            ts.placed_obstacle(sb, centre + along * off, lay, 0.0)
            for w in (ts.stroke_world, ts.grip_world):  # the pushes work right beside it (as after a normal set-down, where it is not modelled)
                w.model.geom_contype[w.model.geom(sb + "_geom").id] = 0
            if abs(off) > ALIGN_TOL:
                sgn = 1.0 if off > 0 else -1.0
                ts.push_end(centre + along * off + along * sgn * extraction.BLOCK_LENGTH / 2, along * sgn, abs(off),
                            f"push it in {1000 * abs(off):.0f} mm from the end that sticks out")
            else:
                print(f"align: centred ({1000 * off:+.1f} mm)", flush=True)
            ok = ts.confirm(centre)
            gap, to_nb = ts.side_gap(centre, lay, sl)
            if gap is not None and gap >= 0.002:
                if ts.push_end(centre - to_nb * (BLOCK_W / 2), -to_nb, gap + 0.001, "push it sideways onto its neighbour") is not None:
                    ok = ts.confirm(centre)
            print(f"FINISHED PLACING: layer {lay} slot {sl}, {'confirmed' if ok else 'NOT confirmed'}", flush=True)
            ts.goto(np.array(ts.pick["q_pre"]), "home above the tool")
            return
        if a.held_to_table:  # (operator, 2026-11-14) the held block onto the table, look, re-grasp at one end, stack
            kind, yo, s_mm = a.held_to_table.split(",")
            bid = int(a.drag) if a.drag is not None else int(a.marker) // 2
            ts.arm.q = np.array(ts.arm.real_state()["q"]) if ts.live else ts.arm.q
            R = ts.hand_R_now()
            zh = R[:, 2]
            yo_r = math.radians(float(yo))
            if kind == "pinch":  # zh = -Rz(yo) a  ->  a = -Rz(-yo) zh
                a_dir = -np.array([zh[0] * math.cos(-yo_r) - zh[1] * math.sin(-yo_r), zh[0] * math.sin(-yo_r) + zh[1] * math.cos(-yo_r), 0.0])
            else:
                a_dir = np.array([zh[0], zh[1], 0.0])
            a_dir /= np.linalg.norm(a_dir)
            g_in = extraction.BLOCK_LENGTH / 2 - float(s_mm) / 1000
            ts.pinch = kind == "pinch"
            c = ts.lay_on_table(a_dir, R, g_in)
            c, ax = ts.find_on_table(c)
            ok = ts.regrasp_and_stack(bid, c, ax)
            ts.goto(np.array(ts.pick["q_pre"]), "home above the tool")
            print("TABLE RE-GRASP DONE" + ("" if ok else " (stacking not confirmed)"), flush=True)
            return
        if a.replace_held:  # (2026-11-14) the held block rests on a neighbour: lift, move towards the free slot, lower again, let go
            dx, dy = (float(x) for x in a.replace_held.split(","))
            ts.arm.q = np.array(ts.arm.real_state()["q"]) if ts.live else ts.arm.q
            ts.replace_held((dx, dy))
            ts.goto(np.array(ts.pick["q_pre"]), "home above the tool")
            print("REPLACED: the block is down and let go", flush=True)
            return
        if a.neighbour_look:
            width = ts.arm.real_state()["gripper_width"] if ts.live else 0.075
            if width is not None and width < 0.060:
                raise RuntimeError(f"the fingers are at {1000 * width:.0f} mm: they may hold the tool or a block; not moving")
            for w in (ts.world, ts.stroke_world, ts.grip_world):
                w.set_gripper(0.08)
            flagged = ts.neighbour_check(a.marker, 0.0)
            ts.goto(np.array(ts.pick["q_pre"]), "home above the tool")
            print(f"NEIGHBOUR LOOK: {json.dumps(flagged)}", flush=True)
            return
        if a.restack is not None:
            width = ts.arm.real_state()["gripper_width"] if ts.live else 0.075
            if width is not None and 0.005 < width < 0.060:
                raise RuntimeError(f"the fingers are at {1000 * width:.0f} mm: they may hold something; not moving")
            ok = ts.restack_top(a.restack)
            ts.goto(np.array(ts.pick["q_pre"]), "home above the tool")
            print("RESTACK DONE" + ("" if ok else " (stacking not confirmed)"), flush=True)
            return
        if a.drag is not None:
            width = ts.arm.real_state()["gripper_width"] if ts.live else 0.075
            if width is not None and width < 0.060:
                raise RuntimeError(f"the fingers are at {1000 * width:.0f} mm: they may hold the tool or a block; not dragging")
            dirs = [((float(x), float(y)), float(t)) for x, y, t in (it.split(",") for it in a.drag_dirs.split(";") if it)]
            ok = ts.drag_and_stack(a.drag, dirs)
            ts.goto(np.array(ts.pick["q_pre"]), "home above the tool")
            print("DRAG DONE" + ("" if ok else " (stacking not confirmed)"), flush=True)
            return
        if not a.pull_only:
            face, n, d, block = ts.face_of(a.marker)
            ts.faces[a.marker] = dict(face=face, n=n, d=d, block=block, delta=0.0)
            ts.arm_open()
            if not a.no_neighbour_check:
                ts.neighbour_look_before(a.marker)  # (2026-11-16) the first of the two same-pose looks, the hand still empty
            ts.step2_tool()
            ts.measure_tip()
            go = a.go
            if not a.go:
                run = ts.experiment(a.marker, a.probe_mm, 4.0)
                ddir = Path(a.decision_dir)
                ddir.mkdir(parents=True, exist_ok=True)
                (ddir / "decision.json").unlink(missing_ok=True)
                (ddir / "probe_done.json").write_text(json.dumps(dict(run=str(run), time=time.strftime("%H:%M:%S"))))
                print(f"probe done -> {run}; holding the tool and waiting for the decision", flush=True)
                t0 = time.time()
                while time.time() - t0 < 900 and not (ddir / "decision.json").exists():
                    time.sleep(0.5)
                go = (ddir / "decision.json").exists() and bool(json.loads((ddir / "decision.json").read_text()).get("go"))
                print(f"decision: {'PUSH, PULL AND STACK' if go else 'do not extract'}", flush=True)
            if go:
                # on along the same line, to 40 % out, else as far as a line plans down to 30 % (counting what stuck out already); a failed
                # plan raises before anything moves
                for frac, push_m in ts.push_options(a.marker):
                    try:
                        ts.experiment(a.marker, 1000 * (push_m + PUSH_SHORTFALL), 6.0)
                    except RuntimeError as exc:
                        if "no collision-free straight stroke" not in str(exc):
                            raise
                        print(f"  no push line to {100 * frac:.1f} % out: trying less", flush=True)
                        continue
                    ts.pushed = (frac, push_m)
                    break
                else:
                    raise RuntimeError(f"marker {a.marker}: no collision-free straight stroke even to 25 % out")
                print(f"pushed {100 * ts.pushed[0]:.0f} % out", flush=True)
            ts.step4_return()
            print("tool returned: the tool is back in its socket, the hand is empty", flush=True)  # (2026-11-14) for the driver's recovery
            if not go:
                return
        try:
            ok = ts.pull_tipped(a.marker) if a.tipped else ts.pull_and_stack(a.marker)
        except NeighbourOut as exc:
            # the tool is in its socket and the hand empty: home, and the driver rescans and decides (operator, 2026-11-13: a dragged block
            # that could fall is taken out first, in any direction; never pushed back)
            ts.goto(np.array(ts.pick["q_pre"]), "home above the tool")
            print(f"NEIGHBOUR OUT: {json.dumps(exc.flagged)}", flush=True)
            return
        ts.goto(np.array(ts.pick["q_pre"]), "home above the tool")
        print("TWO-STEP DONE" + ("" if ok else " (stacking not confirmed)"), flush=True)
    finally:
        ts.finish()


if __name__ == "__main__":
    main()
