"""RealSense D405 and FR3 state access for the camera scripts."""

import multiprocessing as mp
import os
import sys
import time

import numpy as np

CALIBRATION = "calibration/handeye.json"


class D405:
    """Colour stream of a RealSense D405 (colour and depth share the one sensor) with factory intrinsics."""

    def __init__(self, width=1280, height=720, fps=30, serial=None, depth=False):
        import pyrealsense2 as rs

        self.rs = rs
        devices = list(rs.context().query_devices())
        for _ in range(15):  # just after a USB re-enumeration (hub dropout, re-plug) the camera can be missing for a few seconds
            if devices:
                break
            print("no RealSense camera on the bus yet; waiting", flush=True)
            time.sleep(2.0)
            devices = list(rs.context().query_devices())
        if not devices:
            sys.exit("No RealSense camera found. Check the USB-C cable (use a USB 3 port and cable), then run\n"
                     "  rs-enumerate-devices -s     and     lsusb | grep -i 8086")
        dev = next((d for d in devices if serial in (None, d.get_info(rs.camera_info.serial_number))), None)
        if dev is None:
            sys.exit(f"No RealSense with serial {serial}")
        self.name, self.serial = dev.get_info(rs.camera_info.name), dev.get_info(rs.camera_info.serial_number)
        self.firmware = dev.get_info(rs.camera_info.firmware_version)
        self.usb = dev.get_info(rs.camera_info.usb_type_descriptor) if dev.supports(rs.camera_info.usb_type_descriptor) else "?"
        self.size = (width, height)
        self.with_depth = depth
        self._rates = list(dict.fromkeys([fps, 15, 10, 5]))  # USB 2 links only offer 15 fps or less at 1280x720
        self.reconnects = 0
        profile = self._start()
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.width, self.height = intr.width, intr.height
        self.K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.0]])
        self.dist = np.array(intr.coeffs[:5], float)

    def _start(self):
        rs = self.rs
        self.pipeline = rs.pipeline()
        for rate in self._rates:
            cfg = rs.config()
            cfg.enable_device(self.serial)
            cfg.enable_stream(rs.stream.color, *self.size, rs.format.bgr8, rate)
            if self.with_depth:
                cfg.enable_stream(rs.stream.depth, *self.size, rs.format.z16, rate)
            try:
                profile = self.pipeline.start(cfg)
            except RuntimeError:
                continue
            self.fps = rate
            if self.with_depth:
                self.align = rs.align(rs.stream.color)
                self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
            for _ in range(15):  # let auto-exposure settle
                try:
                    self.pipeline.wait_for_frames(5000)
                except RuntimeError:
                    # The first start after the camera re-enumerates (cable re-plugged or a dropout) can deliver no frame at all; starting the
                    # pipeline again works (2026-10-29, three times). Only this start-up case is retried, and with a plain pipeline stop/start,
                    # never a hardware reset: a stream that stalls while running still raises (see read()).
                    # 2026-11-10: after a hub re-enumeration the frames only came after about 30 s, so wait longer each time (2+4+8+8+8 s)
                    if getattr(self, "_start_attempts", 0) >= 5:
                        raise
                    self._start_attempts = getattr(self, "_start_attempts", 0) + 1
                    print(f"camera delivered no first frame; starting the pipeline again ({self._start_attempts}/5)", flush=True)
                    self.pipeline.stop()
                    time.sleep(min(2.0 * 2 ** (self._start_attempts - 1), 8.0))
                    return self._start()
            return profile
        sys.exit(f"{self.name} does not offer {self.size[0]}x{self.size[1]} colour; see rs-enumerate-devices -c")

    def read(self):
        """Next colour frame. A stalled stream is NOT restarted or reset here: on this machine a camera restart or hardware
        reset while streaming made the xHCI controller die (2026-10-27: keyboard, mouse, Wi-Fi and Ethernet on the same
        controller went with it). Wait once more, then raise; the operator re-plugs the camera."""
        for attempt in range(2):
            try:
                frames = self.pipeline.wait_for_frames(3000)
                return np.asanyarray(frames.get_color_frame().get_data())
            except RuntimeError:
                if attempt == 1:
                    raise RuntimeError("the camera stream stalled; not restarting it automatically (re-plug the camera, check lsusb -t shows 5000M)")
                print("camera stalled; waiting once more (no automatic restart)", flush=True)
                time.sleep(1.0)

    def read_latest(self):
        """Newest colour frame without queueing behind older ones (for live video while something else is slow)."""
        frames = None
        while True:
            more = self.pipeline.poll_for_frames()
            if not more:
                break
            frames = more
        if frames is None:
            return self.read()
        return np.asanyarray(frames.get_color_frame().get_data())

    def read_rgbd(self):
        """Colour frame and the depth image aligned to it, in metres (needs ``depth=True``)."""
        frames = self.align.process(self.pipeline.wait_for_frames(5000))
        color = np.asanyarray(frames.get_color_frame().get_data())
        depth = np.asanyarray(frames.get_depth_frame().get_data()) * self.depth_scale
        return color, depth

    def close(self):
        try:
            self.pipeline.stop()
        except RuntimeError:
            pass


def _robot_worker(ip, freedrive, shared, stop):
    import pylibfranka as pf

    robot = pf.Robot(ip, pf.RealtimeConfig.kIgnore)
    robot.automatic_error_recovery()

    def publish(state):
        shared[1:17] = np.array(state.O_T_EE)
        shared[17:33] = np.array(state.F_T_EE)
        shared[33:40] = np.array(state.q)
        shared[0] += 1

    if not freedrive:
        while not stop.is_set():
            publish(robot.read_once())
            time.sleep(0.02)
        return
    # Free-drive: the robot already compensates gravity, so send only viscous damping (and a soft wall near
    # the joint limits). Torques are clipped and rate-limited; the loop ends if the stop event is set.
    from franka_limits import Q_MAX, Q_MIN

    damping = np.array([2.5, 2.5, 2.5, 2.5, 1.2, 1.0, 0.6])  # low: high damping on a noisy dq makes the arm buzz
    tau_max = np.array([4.0, 4.0, 4.0, 4.0, 2.0, 2.0, 1.5])
    control = robot.start_torque_control()
    tau_prev, n, dq_f = np.zeros(7), 0, np.zeros(7)
    while True:
        state, _ = control.readOnce()
        q = np.array(state.q)
        dq_f += 0.05 * (np.array(state.dq) - dq_f)  # low-pass the joint velocity before using it
        dq = dq_f
        wall = 40.0 * (np.clip(Q_MIN + 0.25 - q, 0, None) - np.clip(q - (Q_MAX - 0.25), 0, None))
        tau = np.clip(-damping * dq + wall, -tau_max, tau_max)
        tau = tau_prev + np.clip(tau - tau_prev, -0.05, 0.05)
        tau_prev = tau
        command = pf.Torques(tau.tolist())
        command.motion_finished = stop.is_set()
        control.writeOnce(command)
        n += 1
        if n % 25 == 0:
            publish(state)
        if command.motion_finished:
            return


class RobotState:
    """Latest FR3 pose, read by a child process (read-only, or gravity-compensated free-drive)."""

    def __init__(self, ip, freedrive=False):
        self.shared = mp.Array("d", 40, lock=False)
        self.stop = mp.Event()
        self.process = mp.Process(target=_robot_worker, args=(ip, freedrive, self.shared, self.stop), daemon=True)
        self.process.start()
        try:  # keep the 1 kHz control loop on its own core (see fr_jenga.dual.DualArm._isolate_control_core)
            cores = sorted(os.sched_getaffinity(0))
            if len(cores) >= 4:
                os.sched_setaffinity(self.process.pid, {cores[-1]})
                os.sched_setaffinity(0, set(cores[:-1]))
        except (AttributeError, OSError):
            pass
        t0 = time.time()
        while self.shared[0] == 0:
            if not self.process.is_alive() or time.time() - t0 > 10:
                sys.exit("Could not read the robot state (is FCI active in Desk and the robot reachable?)")
            time.sleep(0.05)

    def latest(self):
        """Return ``(T_base_flange, T_base_ee, F_T_EE, q)``; the EE is whatever Desk has configured (the Franka Hand TCP)."""
        if not self.process.is_alive():
            raise RuntimeError("robot state process stopped (robot error or stop pressed?)")
        a = np.array(self.shared)
        T_ee = a[1:17].reshape(4, 4, order="F")
        F_T_EE = a[17:33].reshape(4, 4, order="F")
        from geometry import inv

        return T_ee @ inv(F_T_EE), T_ee, F_T_EE, a[33:40].copy()

    def close(self):
        self.stop.set()
        self.process.join(3)
