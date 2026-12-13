"""Record a whole extraction session with the Azure Kinect's colour camera, with a live window that shows it is recording (operator,
2026-12-13: "record the whole thing, keep recording forever in a popup window that I can see").

    python scripts/session_recorder.py --out results/recordings/SESSION [--device /dev/video8] [--fps 15] [--segment-min 30]

* The colour camera (UVC, "Azure Kinect 4K Camera") is read with OpenCV (MJPG 1280x720) and fed to ffmpeg, which encodes H.264 on the GPU
  (h264_nvenc; libx264 if NVENC is not there) into Matroska pieces of ``--segment-min`` minutes: a crash or power cut loses at most the
  piece being written, never the recording. ~1 GB per hour.
* The window shows the live picture with a red REC mark, the elapsed time, frames written and the size on disk (window only: the
  video itself is the plain camera picture, no date or timer). It is re-opened if it is
  closed. Recording only ends when this process is stopped (Ctrl-C or kill: ffmpeg then closes the current piece cleanly).
* Works on a USB 2 link too (MJPG 1280x720 ~27 fps); the Kinect SDK itself needs USB 3, so it is not used.
* If the camera drops off USB, the timeline goes on with "CAMERA LOST" frames while it reconnects every 2 s.
* A heartbeat line every minute in OUT/recorder.log.
"""
import argparse
import datetime as dt
import glob
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def find_device(name="Azure Kinect 4K Camera"):
    for d in sorted(glob.glob("/sys/class/video4linux/video*")):
        try:
            if Path(d, "name").read_text().strip() == name:
                dev = "/dev/" + Path(d).name
                # (2026-12-13) read only after switching to MJPG: the default (uncompressed) format times out on a USB 2 link
                cap = open_camera(dev, 1280, 720, 15)
                if cap is not None:
                    cap.release()
                    return dev
        except OSError:
            pass
    return None


def open_camera(dev, w, h, fps):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ok, _ = cap.read()
    return cap if ok else None


def start_ffmpeg(out, w, h, fps, seg_min, log):
    ffmpeg = shutil.which("ffmpeg") or "/snap/bin/ffmpeg"
    # (2026-12-13: the snap ffmpeg's NVENC does not know the newer preset names, p1..p7) fixed bitrate, ~0.9 GB per hour; the probe uses the
    # very options, so a mismatch falls back to the CPU encoder instead of an ffmpeg that dies on every start
    enc = ["-c:v", "h264_nvenc", "-preset", "fast", "-b:v", "2M", "-maxrate", "4M", "-bufsize", "4M"]
    probe = subprocess.run([ffmpeg, "-hide_banner", "-f", "lavfi", "-i", f"color=black:s={w}x{h}:d=0.3", *enc, "-pix_fmt", "yuv420p", "-f", "null", "-"],
                           capture_output=True, text=True)
    if probe.returncode != 0:
        enc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26"]
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           *enc, "-pix_fmt", "yuv420p", "-f", "segment", "-segment_time", str(60 * seg_min), "-reset_timestamps", "1",
           "-segment_format", "matroska", str(out / f"rec_{stamp}_%03d.mkv")]
    log(f"ffmpeg: {' '.join(enc[:2])}, {w}x{h} at {fps} fps, pieces of {seg_min} min -> {out}")
    return subprocess.Popen([*cmd[:3], "warning", *cmd[4:]], stdin=subprocess.PIPE, stderr=open(out / "ffmpeg.log", "a"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None, help="default: the 'Azure Kinect 4K Camera' video device")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--segment-min", type=int, default=30)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "recorder.log", "a")

    def log(msg):
        line = f"[{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    try:
        os.nice(5)  # below the robot's processes
    except OSError:
        pass
    dev = a.device or find_device()
    if dev is None:
        log("no 'Azure Kinect 4K Camera' video device found")
        sys.exit(1)
    W, H, fps = a.width, a.height, a.fps
    cap = open_camera(dev, W, H, fps)
    log(f"camera {dev}: {'open' if cap else 'not readable yet (retrying)'}")
    ff = start_ffmpeg(out, W, H, fps, a.segment_min, log)
    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))
    win = "Session recording - Azure Kinect (close: it re-opens; stop: Ctrl-C in its terminal)"
    t0 = time.time()
    frames, last_frame, lost_since, last_beat, last_try = 0, np.zeros((H, W, 3), np.uint8), None, 0.0, 0.0
    period = 1.0 / fps
    next_t = time.time()
    while not stop["now"]:
        frame = None
        if cap is not None:
            ok, img = cap.read()
            if ok and img is not None:
                frame = img if img.shape[:2] == (H, W) else cv2.resize(img, (W, H))
                lost_since = None
            else:
                cap.release()
                cap = None
                lost_since = lost_since or time.time()
                log("camera lost: reconnecting")
        if cap is None and time.time() - last_try > 2.0:
            last_try = time.time()
            d2 = find_device() or dev
            cap = open_camera(d2, W, H, fps)
            if cap is not None:
                dev = d2
                log(f"camera back on {dev}")
        if frame is None:
            frame = (last_frame * 0.3).astype(np.uint8)
            cv2.putText(frame, "CAMERA LOST - reconnecting", (40, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
        else:
            last_frame = frame
        stamped = frame  # (operator, 2026-12-13) the video carries the camera picture only: no date, no timer (those are in the window only)
        try:
            ff.stdin.write(stamped.tobytes())
            frames += 1
        except (BrokenPipeError, OSError):
            log("ffmpeg stopped: starting a new one")
            ff = start_ffmpeg(out, W, H, fps, a.segment_min, log)
        # the window: the picture, a blinking REC mark, elapsed time, frames, size on disk
        el = int(time.time() - t0)
        size = sum(f.stat().st_size for f in out.glob("rec_*.mkv")) / 1e9
        view = cv2.resize(stamped, (W * 3 // 4, H * 3 // 4))
        if int(time.time() * 2) % 2 == 0:
            cv2.circle(view, (30, 30), 12, (0, 0, 255), -1)
        cv2.putText(view, f"REC  {el // 3600:02d}:{el % 3600 // 60:02d}:{el % 60:02d}   {frames} frames   {size:.2f} GB",
                    (52, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow(win, view)
        cv2.waitKey(1)
        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:  # closed by hand: open it again
                cv2.destroyWindow(win)
        except cv2.error:
            pass
        if time.time() - last_beat > 60:
            last_beat = time.time()
            log(f"recording: {el // 60} min, {frames} frames, {size:.2f} GB, camera {'ok' if lost_since is None else 'LOST'}")
        next_t += period
        time.sleep(max(0.0, next_t - time.time()))
        if time.time() - next_t > 1.0:  # fell behind (a slow frame): no catching up in a burst
            next_t = time.time()
    log(f"stopping: {frames} frames in {int(time.time() - t0)} s")
    try:
        ff.stdin.close()
        ff.wait(timeout=20)
    except Exception:  # noqa: BLE001
        ff.kill()
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
