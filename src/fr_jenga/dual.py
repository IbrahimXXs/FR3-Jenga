"""One command stream for the real FR3 and its MuJoCo twin.

A joint path (waypoints) becomes a rest-to-rest quintic trajectory sampled at 1 kHz. The same samples are
(a) streamed to the robot as joint-position commands by a child process and (b) shown in the MuJoCo viewer,
indexed by the robot's own clock. The twin therefore moves exactly as commanded; the measured joints are
compared against the command and the run is aborted if they deviate. Without ``ip`` only the twin runs.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import time
from dataclasses import dataclass

import numpy as np

DT = 0.001  # s, libfranka control period
FR3_QD_MAX = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])  # rad/s
FR3_QDD_MAX = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])  # rad/s^2 (documented limit is higher)
MAX_TRACKING_ERROR = 0.08  # rad between command and measurement before the run is aborted
START_TOLERANCE = 0.025  # rad between the robot's pose and the trajectory start (faded out over 0.5 s; 0.01 refused a 0.018 rad sag in the align push, 2026-12-13)
# libfranka example thresholds: contact above these stops the robot.
COLLISION_TORQUE = [20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0]
COLLISION_FORCE = [20.0, 20.0, 20.0, 25.0, 25.0, 25.0]
GUARD_SETTLE = 0.35  # s: the start of a guarded move is not judged (the joints breaking loose; 0.15 s still let a 6.2 N jump stop a lowering, 2026-11-18)
GUARD_WINDOW = 0.5  # s: a guarded move compares the force with its value this long ago (drift vs contact, 2026-11-17)
GRIPPER_HOT_C, GRIPPER_COOL_C = float(os.environ.get("FR_JENGA_HAND_HOT", 55.0)), 45.0  # (operator may raise HOT for a session)  # no new grasp at or above HOT; wait (fingers open) down to COOL (2026-11-17: 58 C -> hand dropped off)


@dataclass
class Trajectory:
    q: np.ndarray  # (N, 7) at 1 kHz
    knots: list[int]  # sample index of every waypoint (the arm is at rest there)

    @property
    def duration(self) -> float:
        return (len(self.q) - 1) * DT


def _quintic(n: int) -> np.ndarray:
    tau = np.linspace(0.0, 1.0, n)
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


def build_trajectory(path: list[np.ndarray], speed: float = 0.15, accel: float = 0.15, min_time: float = 1.5) -> Trajectory:
    """Rest-to-rest quintic between consecutive waypoints; ``speed``/``accel`` are fractions of the FR3 limits.

    Straight joint-space segments, so the collision-checked polyline is exactly what is executed.
    Peak velocity of a quintic is 1.875 d/T and peak acceleration 5.77 d/T^2.
    """
    if not 0 < speed <= 0.5 or not 0 < accel <= 0.5:
        raise ValueError("speed and accel fractions must be in (0, 0.5]")
    samples, knots = [np.asarray(path[0], float)[None]], [0]
    for a, b in zip(path, path[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        delta = np.abs(b - a)
        duration = max(min_time, float(np.max(1.875 * delta / (speed * FR3_QD_MAX))),
                       float(np.max(np.sqrt(5.77 * delta / (accel * FR3_QDD_MAX)))))
        n = int(round(duration / DT))
        samples.append(a + np.outer(_quintic(n + 1)[1:], b - a))
        knots.append(knots[-1] + n)
    return Trajectory(np.vstack(samples), knots)


def validate_trajectory(world, traj: Trajectory, check_step: float = 0.01) -> list[str]:
    """Problems with a trajectory: joint limits, speed/acceleration, and collisions every ``check_step`` rad."""
    problems = []
    q = traj.q
    inside = (q >= world.lo + 0.02) & (q <= world.hi - 0.02)
    if not inside.all():
        problems.append("joint limit: the path comes within 0.02 rad of a joint limit")
    speed_ratio = np.max(np.abs(np.diff(q, axis=0)) / DT / FR3_QD_MAX)
    if speed_ratio > 0.5:
        problems.append(f"speed reaches {speed_ratio:.2f} of the joint velocity limit")
    last, bad = None, None
    for i in range(len(q)):
        if last is None or np.max(np.abs(q[i] - last)) >= check_step or i == len(q) - 1:
            last = q[i]
            found = world.collisions(q[i])
            if found:
                bad = (i, found)
                break
    if bad:
        problems.append(f"collision at t={bad[0] * DT:.2f} s: {', '.join(bad[1][:3])}")
    return problems


# ---------------------------------------------------------------------------------------------------
# Real robot: a child process owns the FCI connection (the 1 kHz loop must never wait for the GUI).
# ---------------------------------------------------------------------------------------------------
def ext_wrench(state, model) -> tuple[list, float]:
    """The external wrench at the hand in the base frame, and its source (0: the robot's O_F_ext_hat_K, 1: computed here).

    (2026-11-16) After a cartesian reflex (the hand touched the tool socket at 16:49) the robot reported O_F_ext_hat_K and K_F_ext_hat_K as exactly
    zero, while its joint estimate tau_ext_hat_filtered stayed alive: marker 17's probe at 17:12 then logged 0.00 N in every sample. A live estimate
    is never exactly zero (noise and a bias of a few newtons), so when it is, the wrench is solved here from the joint estimate with the robot's own
    zero Jacobian, tau_ext = J^T F (about 20 us, well inside the 1 ms cycle). The linear force does not depend on the Jacobian's reference point.
    """
    f = state.O_F_ext_hat_K
    if any(f) or model is None:
        return list(f), 0.0
    J = np.array(model.zero_jacobian(state)).reshape(7, 6).T
    return np.linalg.lstsq(J.T, np.array(state.tau_ext_hat_filtered), rcond=None)[0].tolist(), 1.0


def _worker(ip: str, commands, results, shared, abort) -> None:
    import pylibfranka as pf
    import resource

    # (2026-11-16) real-time scheduling for the 1 kHz loop whenever the account may use it (group 'realtime', rtprio in
    # /etc/security/limits.d): other users' jobs then cannot starve it (timing reflexes on 2026-11-14 and 16). Without the permission
    # the loop runs as before (kIgnore).
    rt_ok = resource.getrlimit(resource.RLIMIT_RTPRIO)[0] > 0
    if rt_ok:
        try:
            os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(min(80, resource.getrlimit(resource.RLIMIT_RTPRIO)[0])))
        except (PermissionError, OSError):
            rt_ok = False
    robot = None
    if rt_ok:
        try:
            robot = pf.Robot(ip, pf.RealtimeConfig.kEnforce)
        except Exception as exc:  # noqa: BLE001  (libfranka refuses real-time for another reason: the old mode, with this process on SCHED_FIFO)
            print(f"robot control: libfranka real-time mode refused ({exc}); using the normal mode", flush=True)
    if robot is None:
        robot = pf.Robot(ip, pf.RealtimeConfig.kIgnore)
    print(f"robot control: {'real-time (SCHED_FIFO)' if rt_ok else 'normal priority (no real-time permission)'}", flush=True)
    robot.automatic_error_recovery()
    robot.set_collision_behavior(COLLISION_TORQUE, COLLISION_TORQUE, COLLISION_FORCE, COLLISION_FORCE)
    robot.set_joint_impedance([3000.0, 3000.0, 3000.0, 2500.0, 2500.0, 2000.0, 2000.0])
    robot.set_cartesian_impedance([2000.0] * 3 + [200.0] * 3)
    try:
        model = robot.load_model()
    except Exception as exc:  # noqa: BLE001
        model = None
        print(f"robot model not loaded ({exc}): no fallback for a zero force estimate", flush=True)
    s0 = robot.read_once()
    if not any(s0.O_F_ext_hat_K):
        print("WARNING: the robot's force estimate O_F_ext_hat_K is exactly zero (a controller fault, seen after a reflex on 2026-11-16): "
              "the force is computed from the joint torque estimate instead", flush=True)
    try:
        gripper = pf.Gripper(ip)
    except Exception:  # no hand / gripper server not running
        gripper = None
    results.put(("ready", None))
    while True:
        kind, payload = commands.get()
        if kind == "quit":
            return
        if kind == "state":
            state = robot.read_once()
            width = temp = None
            if gripper is not None:
                try:
                    gs = gripper.read_once()
                    width, temp = float(gs.width), float(gs.temperature)
                except Exception:
                    width = temp = None
            results.put(("state", dict(q=list(state.q), mode=str(state.robot_mode), pose=list(state.O_T_EE), gripper_width=width, gripper_temp_C=temp, force=ext_wrench(state, model)[0],
                                      force_source="computed from joint torques" if ext_wrench(state, model)[1] else "robot")))
            continue
        if kind == "recover":  # clear a reflex (e.g. self-collision avoidance) so the next process can move the arm
            try:
                robot.automatic_error_recovery()
                results.put(("done", "ok"))
            except Exception as exc:
                results.put(("error", f"recover: {type(exc).__name__}: {exc}"))
            continue
        if kind == "grasp":
            try:
                if gripper is None:
                    raise RuntimeError("no gripper connection")
                g = payload
                success = gripper.grasp(g["width"], g["speed"], g["force"], g["eps_inner"], g["eps_outer"])
                state = gripper.read_once()
                results.put(("grasp", dict(success=bool(success), width=float(state.width), is_grasped=bool(state.is_grasped),
                                           temp_C=float(state.temperature))))
            except Exception as exc:
                results.put(("error", f"grasp: {type(exc).__name__}: {exc}"))
            continue
        if kind == "gripper":
            try:
                if gripper is None:
                    raise RuntimeError("no gripper connection")
                gripper.move(float(payload["width"]), float(payload["speed"]))
                # (2026-11-17) a move leaves the motor holding the fingers: the idle hand went 57 -> 58 C with nothing in it and dropped off
                # the controller. Nothing is held after a move (grasps use grasp()): stop() ends it and lets the motor rest
                try:
                    gripper.stop()
                except Exception:  # noqa: BLE001
                    pass
                results.put(("done", "ok"))
            except Exception as exc:
                results.put(("error", f"gripper: {type(exc).__name__}: {exc}"))
            continue
        traj = payload
        try:
            robot.automatic_error_recovery()
            q0 = np.array(robot.read_once().q)
            offset = q0 - traj[0]
            if np.max(np.abs(offset)) > START_TOLERANCE:
                results.put(("error", f"robot is {np.max(np.abs(offset)):.3f} rad from the trajectory start"))
                continue
            # libfranka wants the first command to equal the measured pose (an arm that idled sags by ~1e-3 rad):
            # start there and fade the small offset out over the first 0.5 s.
            fade = 0.5 * (1.0 + np.cos(np.pi * np.clip(np.arange(len(traj)) / 500.0, 0.0, 1.0)))
            traj = traj + fade[:, None] * offset[None, :]
            control = robot.start_joint_position_control(pf.ControllerMode.JointImpedance)
            t, n = 0.0, len(traj)
            while True:
                state, period = control.readOnce()
                t += period.to_sec()
                k = t / DT
                i = int(k)
                finished = i >= n - 1 or abort.is_set()
                if i >= n - 1:
                    q_cmd = traj[-1]
                else:
                    q_cmd = traj[i] + (k - i) * (traj[i + 1] - traj[i])
                shared[0] = k
                shared[1:8] = q_cmd
                shared[8:15] = state.q
                shared[15:21], shared[21] = ext_wrench(state, model)
                command = pf.JointPositions(q_cmd.tolist())
                command.motion_finished = finished
                control.writeOnce(command)
                if finished:
                    break
            control = None
            results.put(("done", "aborted" if abort.is_set() else "ok"))
        except Exception as exc:  # libfranka control exceptions carry the reason in the message
            control = None  # drop the failed control object now: while it lives, the next command is refused
            import gc

            gc.collect()
            results.put(("error", f"{type(exc).__name__}: {exc}"))


class DualArm:
    """Runs joint paths on the MuJoCo twin and, if ``ip`` is given, on the real robot at the same time."""

    def __init__(self, world, ip: str | None = None, viewer: bool = True, speed: float = 0.15, accel: float = 0.15):
        self.world, self.ip, self.speed, self.accel = world, ip, speed, accel
        self.viewer = None
        self.q = None
        self.gripper_width = None
        self.worker = None
        if ip:
            ctx = mp.get_context("spawn")
            self.commands, self.results = ctx.Queue(), ctx.Queue()
            self.shared = ctx.Array("d", 22, lock=False)  # [k, q_cmd(7), q(7), wrench(6), wrench source]
            self.abort = ctx.Event()
            self.worker = ctx.Process(target=_worker, args=(ip, self.commands, self.results, self.shared, self.abort), daemon=True)
            self.worker.start()
            self._isolate_control_core()
            kind, payload = self._wait(30)
            if kind != "ready":
                raise RuntimeError(f"robot connection failed: {payload}")
            state = self.real_state()
            for _ in range(3):  # (2026-11-13) right after a reflex the mode can still read Reflex: recover again and re-read
                if "Idle" in state["mode"] or "Move" in state["mode"] or "Reflex" not in state["mode"]:
                    break
                self.commands.put(("recover", None))
                self._wait(10)
                time.sleep(0.5)
                state = self.real_state()
            if "Idle" not in state["mode"] and "Move" not in state["mode"]:
                raise RuntimeError(f"robot is in mode {state['mode']}; release the stop / unlock the joints / activate FCI")
            self.q = np.array(state["q"])
            self.gripper_width = state["gripper_width"]
            if self.gripper_width is not None and self.gripper_width > world.gripper_width + 0.003:
                raise RuntimeError(f"real fingers are open {self.gripper_width * 1000:.0f} mm but the twin plans with "
                                   f"{world.gripper_width * 1000:.0f} mm; raise hand.gripper_width in the config")
        if viewer:
            import mujoco.viewer

            self.viewer = mujoco.viewer.launch_passive(world.model, world.data)
        if self.q is not None:
            self._show(self.q)

    def _isolate_control_core(self) -> None:
        """Give the 1 kHz control process a core (and its hyper-thread sibling) to itself.

        Rendering, OpenCV and video encoding in this process otherwise compete with the loop; a few missed
        1 ms cycles are enough for libfranka's velocity/acceleration discontinuity reflex.
        """
        try:
            cores = sorted(os.sched_getaffinity(0))
            if len(cores) < 4:
                return
            core = cores[-1]
            sibling_file = f"/sys/devices/system/cpu/cpu{core}/topology/thread_siblings_list"
            siblings = {core}
            try:
                for part in open(sibling_file).read().strip().split(","):
                    lo, _, hi = part.partition("-")
                    siblings.update(range(int(lo), int(hi or lo) + 1))
            except OSError:
                pass
            os.sched_setaffinity(self.worker.pid, {core})
            os.sched_setaffinity(0, set(cores) - siblings)  # this process and the threads it starts afterwards
            self.control_core = core
        except (AttributeError, OSError):
            pass  # not Linux, or not permitted: run unpinned

    def _wait(self, timeout: float):
        deadline = time.time() + timeout
        while True:
            try:
                return self.results.get(timeout=0.2)
            except queue.Empty:
                if not self.worker.is_alive():
                    raise RuntimeError("robot process died")
                if time.time() > deadline:
                    raise RuntimeError("timed out waiting for the robot process")

    def real_state(self) -> dict:
        self.commands.put(("state", None))
        kind, payload = self._wait(10)
        if kind != "state":
            raise RuntimeError(str(payload))
        return payload

    def set_gripper(self, width: float, speed: float = 0.05) -> None:
        """Open/close the fingers (total opening in m, 0-0.08) on the real hand and on the twin."""
        width = float(np.clip(width, 0.0, 0.08))
        speed = float(np.clip(speed, 0.01, 0.1))
        if self.worker is not None:
            self.commands.put(("gripper", dict(width=width, speed=speed)))
            kind, payload = self._wait(30)
            if kind == "error":
                raise RuntimeError(payload)
            self.gripper_width = width
        self.world.set_gripper(width)
        self._show(self.q if self.q is not None else self.world.data.qpos[self.world.qadr])

    def gripper_cool(self, hot: float = GRIPPER_HOT_C, cool: float = GRIPPER_COOL_C, max_wait: float = 1200.0) -> None:
        """(2026-11-17) Wait, fingers open, until the hand is below ``hot`` (then down to ``cool``) before it clamps again. The side grip held
        the tool at 60 N for ~7 min and the hand went 31 -> 58 C; Desk then showed "End Effector: Not connected" (also on 11-16). Raises if
        the temperature cannot be read (the hand is not connected) or it does not cool within ``max_wait`` s."""
        t = self.real_state().get("gripper_temp_C")
        if t is None:
            raise RuntimeError("the gripper does not answer (Desk: End Effector power off/on, Franka Hand -> Reinitialize)")
        print(f"gripper temperature {t:.0f} C", flush=True)
        if t < hot:
            return
        # (2026-11-17) a powered hand does not cool (57-59 C for 10+ min, fingers open, motor stopped): waiting here only ends when it drops
        # off. Stop now, nothing grasped; the driver asks for the Desk power-off and retries
        raise RuntimeError(f"the gripper is too hot to grasp ({t:.0f} C, limit {hot:.0f} C): it cools only with the End Effector powered off")
        t0 = time.time()
        while t > cool:
            if time.time() - t0 > max_wait:
                raise RuntimeError(f"the gripper is still {t:.0f} C after {max_wait / 60:.0f} min: not grasping")
            print(f"gripper at {t:.0f} C: waiting with the fingers open until it is {cool:.0f} C", flush=True)
            time.sleep(30)
            t = self.real_state().get("gripper_temp_C")
            if t is None:
                raise RuntimeError("the gripper stopped answering while it cooled")
        print(f"gripper cooled to {t:.0f} C after {(time.time() - t0) / 60:.1f} min", flush=True)

    def grasp(self, width: float, speed: float = 0.03, force: float = 20.0, eps_inner: float = 0.02, eps_outer: float = 0.02) -> dict:
        """Close on an object of expected ``width`` (m). Returns success, the measured width and the gripper's is_grasped flag. A hot hand
        is let cool first (gripper_cool)."""
        if self.worker is None:
            raise RuntimeError("grasping needs the real robot")
        self.gripper_cool()
        self.commands.put(("grasp", dict(width=width, speed=speed, force=force, eps_inner=eps_inner, eps_outer=eps_outer)))
        kind, payload = self._wait(40)
        if kind == "error":
            raise RuntimeError(payload)
        self.gripper_width = payload["width"]
        self.world.set_gripper(payload["width"])
        return payload

    def _show(self, q) -> None:
        if self.viewer is not None and self.viewer.is_running():
            with self.viewer.lock():
                self.world.set_q(q)
            self.viewer.sync()
        else:
            self.world.set_q(q)

    def hold(self, seconds: float, on_tick=None) -> None:
        """Stay at the current pose, calling ``on_tick`` (e.g. to record video) for ``seconds``."""
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            if on_tick is not None:
                on_tick(self.q, 0.0)
            else:
                time.sleep(0.02)

    def run(self, path: list[np.ndarray], label: str = "", tower: bool = True, on_tick=None, retried: bool = False,
            force_limit: float | None = None, traj: "Trajectory | None" = None, validate: bool = True,
            force_stop_ok: bool = False) -> dict:
        """Execute one path (rest-to-rest segments). Returns timing and tracking statistics.

        ``on_tick(q_cmd, tracking_error)`` is called from this thread about every 80 ms for video/overlays; it may
        take longer than that (the robot is driven by its own process), the twin simply updates less often.

        ``traj`` runs a prebuilt 1 kHz trajectory instead of building one from ``path`` (``validate=False`` if the caller
        has already checked it). ``force_limit`` [N] aborts the run when the external force estimate deviates from its
        value before the run by more than that; the deviation history is in ``self.force_log`` as (time, sample, |dF|).
        ``force_stop_ok=True`` treats that force stop as the expected end of a guarded move (e.g. a tool touching its socket
        floor): the result then has ``stopped_by_force`` and the pose reached, instead of raising.
        """
        self.world.set_tower_collidable(tower)
        if traj is None:
            traj = build_trajectory(path, self.speed, self.accel)
        if validate:
            problems = validate_trajectory(self.world, traj)
            if problems:
                raise RuntimeError(f"{label}: trajectory rejected: {'; '.join(problems)}")
        self.force_log = []
        base_force = np.array(self.real_state()["force"][:3]) if self.worker is not None else None
        f_hist = []
        abort_reason = None
        start = time.perf_counter()
        worst = 0.0
        last_tick = 0.0

        def tick(q, err):
            nonlocal last_tick
            if on_tick is not None and time.perf_counter() - last_tick >= 0.08:
                last_tick = time.perf_counter()
                on_tick(q, err)

        if self.worker is None:
            for i in range(0, len(traj.q), 10):
                q = traj.q[min(i, len(traj.q) - 1)]
                self._show(q)
                tick(q, 0.0)
                time.sleep(max(0.0, start + i * DT - time.perf_counter()))
        else:
            self.abort.clear()
            self.commands.put(("run", traj.q))
            outcome = None
            while outcome is None:
                k = int(min(self.shared[0], len(traj.q) - 1))
                if k > 0:
                    q_cmd, q_meas = np.array(self.shared[1:8]), np.array(self.shared[8:15])
                    self._show(q_cmd)
                    err = float(np.max(np.abs(q_cmd - q_meas)))
                    worst = max(worst, err)
                    tick(q_cmd, err)
                    f_now = np.array(self.shared[15:18])
                    t_now = time.perf_counter() - start
                    if force_stop_ok:
                        # (2026-11-17) a guarded move (placing, pushing in): in free air the estimate creeps 1-2 N per 0.5 s while the arm
                        # moves slowly (the guard tripped at 6 N 1-4 s into 4 cm lines with nothing near, with the robot's own estimate as
                        # well as the computed one); a contact rises within a fraction of a second. Compare with the reading GUARD_WINDOW ago.
                        if t_now < GUARD_SETTLE:
                            # (2026-11-17, marker 55: 3-6 N within 50 ms of every move's start: the joints breaking loose, not a contact) the
                            # guard follows the reading for the first GUARD_SETTLE s (1-1.5 mm at these speeds; every guarded line starts
                            # 10 mm or more before any contact)
                            f_hist.clear()
                        f_hist.append((t_now, f_now))
                        while len(f_hist) > 1 and f_hist[1][0] <= t_now - GUARD_WINDOW:
                            f_hist.pop(0)
                        # in the first GUARD_WINDOW the oldest reading of this move, not the idle one before it (2026-11-17, marker 37: a
                        # 6.6 N jump at 0.51 s against the idle reading stopped a lowering 70 mm up)
                        ref = f_hist[0][1]
                    else:
                        ref = base_force
                    dev = float(np.linalg.norm(f_now - ref))
                    self.force_log.append((t_now, k, dev))
                    if err > MAX_TRACKING_ERROR and not self.abort.is_set():
                        abort_reason = f"tracking error reached {err:.3f} rad"
                        self.abort.set()
                    if force_limit is not None and dev > force_limit and not self.abort.is_set():
                        abort_reason = f"force estimate deviated by {dev:.1f} N (limit {force_limit:.1f} N)"
                        self.abort.set()
                try:
                    outcome = self.results.get(timeout=0.02)
                except queue.Empty:
                    if not self.worker.is_alive():
                        raise RuntimeError("robot process died during a motion")
            if outcome[0] == "error" and "another control or read operation is running" in str(outcome[1]) and not retried:
                print(f"{label}: the previous control loop was still closing, retrying once", flush=True)  # after a force-stopped move
                time.sleep(2.0)
                return self.run(path, label, tower, on_tick, retried=True, force_limit=force_limit, traj=traj, validate=False, force_stop_ok=force_stop_ok)
            if outcome[0] == "error" and "start_pose_invalid" in str(outcome[1]) and not retried:
                print(f"{label}: start pose rejected by the robot, retrying once", flush=True)
                return self.run(path, label, tower, on_tick, retried=True, force_limit=force_limit, traj=traj, validate=False)
            self._force_summary(label, force_limit)
            if outcome[0] == "error" and force_stop_ok and abort_reason and abort_reason.startswith("force"):
                self.q = np.array(self.real_state()["q"])  # where the guarded move stopped
                self._show(self.q)
                return dict(label=label, stopped_by_force=True, reason=abort_reason, wall_s=time.perf_counter() - start,
                            max_force_deviation_N=max((f[2] for f in self.force_log), default=0.0))
            if outcome[0] == "error":
                raise RuntimeError(f"{label}: {outcome[1]}")
            if outcome[1] != "ok":
                raise RuntimeError(f"{label}: aborted, {abort_reason or 'tracking error ' + format(worst, '.3f') + ' rad'}")
        self.q = traj.q[-1].copy()
        self._show(self.q)
        return dict(label=label, duration_s=traj.duration, wall_s=time.perf_counter() - start, max_tracking_error_rad=worst,
                    waypoints=len(path), max_force_deviation_N=max((f[2] for f in self.force_log), default=0.0))

    def _force_summary(self, label, force_limit) -> None:
        """(2026-11-17) With the robot's hand wrench dead, guarded moves stopped 0-1 mm into their line at 6-10 N with nothing touching: print
        how the deviation from the start reading builds up in each guarded move (first 50 ms, first 300 ms, peak and when)."""
        if force_limit is None or not self.force_log:
            return
        t = np.array([f[0] for f in self.force_log])
        d = np.array([f[2] for f in self.force_log])
        k = np.array([f[1] for f in self.force_log])
        i = int(np.argmax(d))
        first = lambda s: float(d[t <= s].max()) if np.any(t <= s) else float("nan")  # noqa: E731
        src = "computed" if len(self.shared) > 21 and self.shared[21] else "robot"
        print(f"  force guard [{label}]: {first(0.05):.1f} N in the first 50 ms, {first(0.3):.1f} N in 300 ms, peak {d[i]:.1f} N at "
              f"{t[i]:.2f} s (sample {int(k[i])}), limit {force_limit:.1f} N, wrench from {src}", flush=True)

    def close(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            self.commands.put(("quit", None))
            self.worker.join(5)
        if self.viewer is not None:
            self.viewer.close()
