"""Scan every ArUco marker of the tower from the planned viewpoints and record a demo video.

    python franka/13_scan_demo.py                                   # twin only (no robot, no real camera)
    python franka/13_scan_demo.py --ip 172.16.0.2                   # real robot + real D405 + twin together

The video shows, side by side: the simulated robot and tower (third person), the REAL camera feed and the
SIMULATED camera feed, each with live ArUco detection, a coverage grid of all 108 markers (green = read by the real
camera, amber = read in the simulation only) and status. Output in results/scan-demo-<time>/: demo.mp4, per-view
snapshots, scan.json (which marker IDs each view read, real and simulated, against the prediction).

The physical tower is assumed to be standing (every leg is checked against it); pass --no-tower if it is not.
Same safety as 11_dual_view.py: low speed, OMPL paths re-checked sample by sample, abort on 0.08 rad tracking error,
keep the user stop in your hand.
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "camera"))

from fr_jenga.dual import DualArm, build_trajectory
from fr_jenga.scan import plan_tour
from fr_jenga.survey import SurveyConfig, SurveyWorld

DRY_RUN_START = np.array([-0.941, -0.628, 0.091, -2.49, 0.045, 1.85, -0.084])  # camera 45 cm up, looking down
W, H = 1920, 1080
GREEN, AMBER, GREY, WHITE = (60, 200, 60), (40, 170, 250), (55, 55, 55), (235, 235, 235)


def detector_for(config):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(config.marker.aruco_dictionary(), params)


def detect(detector, image, n_markers):
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    keep = [] if ids is None else [k for k, i in enumerate(ids.ravel()) if int(i) < n_markers]
    return [corners[k] for k in keep], [int(ids.ravel()[k]) for k in keep]


def label(img, text, org=(14, 34), color=WHITE, scale=0.9):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


class Recorder:
    """Renders the three panels, runs detection, keeps coverage state and writes the video."""

    def __init__(self, world, config, camera, out: Path, fps: int, window: bool):
        self.world, self.config, self.camera, self.window, self.fps = world, config, camera, window, fps
        self.n = len(world.markers)
        model = world.model
        model.vis.global_.offwidth, model.vis.global_.offheight = 1920, 1080
        self.r3p = mujoco.Renderer(model, 720, 1280)
        self.rcam = mujoco.Renderer(model, 540, 960)
        self.rsnap = mujoco.Renderer(model, config.camera.height, config.camera.width)
        self.free = mujoco.MjvCamera()
        self.free.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.free.lookat = world.base_position + np.array([0.33, -0.05, 0.22])
        self.free.distance, self.free.azimuth, self.free.elevation = 1.35, 128, -20
        self.detector = detector_for(config)
        self.seen_real, self.seen_sim = set(), set()
        self.status = dict(phase="starting", view="-", err=0.0)
        self.t0 = time.perf_counter()
        self.last_write = None
        self.video = cv2.VideoWriter(str(out / "demo_raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        self.frames = 0
        self.real_ok = camera is not None

    def render(self, renderer, camera):
        mujoco.mj_forward(self.world.model, self.world.data)
        renderer.update_scene(self.world.data, camera=camera)
        return cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

    def sim_camera_image(self, renderer=None):
        return self.render(renderer or self.rcam, "wrist_cam")

    def real_image(self):
        if self.camera is None:
            return None
        try:
            return self.camera.read_latest()
        except RuntimeError:
            return None

    def grid(self, w=1280, h=360):
        img = np.full((h, w, 3), 24, np.uint8)
        cols, rows = 18, 6
        cw, ch = w // cols, (h - 60) // rows
        for i in range(self.n):
            r, c = divmod(i, cols)
            x, y = c * cw, 60 + r * ch
            color = GREEN if i in self.seen_real else (AMBER if i in self.seen_sim else GREY)
            cv2.rectangle(img, (x + 2, y + 2), (x + cw - 3, y + ch - 3), color, -1)
            cv2.putText(img, str(i), (x + 8, y + ch // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0) if color != GREY else (170, 170, 170), 1, cv2.LINE_AA)
        label(img, "MARKER COVERAGE (108)", (14, 38), WHITE, 0.9)
        cv2.rectangle(img, (520, 16), (540, 36), GREEN, -1)
        label(img, "read by real camera", (548, 34), WHITE, 0.6)
        cv2.rectangle(img, (790, 16), (810, 36), AMBER, -1)
        label(img, "simulation only", (818, 34), WHITE, 0.6)
        return img

    def tick(self, q, err=0.0):
        sim3 = self.render(self.r3p, self.free)
        sim_cam = self.sim_camera_image()
        real = self.real_image()
        c_sim, ids_sim = detect(self.detector, sim_cam, self.n)
        self.seen_sim.update(ids_sim)
        cv2.aruco.drawDetectedMarkers(sim_cam, c_sim, np.array(ids_sim, dtype=np.int32).reshape(-1, 1) if ids_sim else None, (0, 255, 0))
        if real is not None:
            c_real, ids_real = detect(self.detector, real, self.n)
            self.seen_real.update(ids_real)
            cv2.aruco.drawDetectedMarkers(real, c_real, np.array(ids_real, dtype=np.int32).reshape(-1, 1) if ids_real else None, (0, 255, 0))
        else:
            ids_real = []
            real = np.full((720, 1280, 3), 30, np.uint8)
            label(real, "no real camera" if not self.real_ok else "camera frame lost", (480, 360), (150, 150, 255), 1.2)
        canvas = np.zeros((H, W, 3), np.uint8)
        canvas[0:720, 0:1280] = sim3
        label(canvas, "SIMULATION (digital twin, tower + robot)", (14, 34))
        canvas[0:360, 1280:1920] = cv2.resize(real, (640, 360))
        label(canvas, f"REAL D405: {len(ids_real)} markers in view", (1294, 34), (120, 255, 120), 0.75)
        canvas[360:720, 1280:1920] = cv2.resize(sim_cam, (640, 360))
        label(canvas, f"SIM CAMERA: {len(ids_sim)} markers in view", (1294, 394), AMBER, 0.75)
        canvas[720:1080, 0:1280] = self.grid()
        info = canvas[720:1080, 1280:1920]
        info[:] = 24
        blocks = {i // 2 for i in self.seen_real | self.seen_sim}
        lines = [("FR3 JENGA SCAN", WHITE, 1.0), (self.status["phase"], AMBER, 0.8), (f"view {self.status['view']}", WHITE, 0.8),
                 (f"real markers {len(self.seen_real)}/{self.n}", GREEN, 0.8), (f"sim markers  {len(self.seen_sim)}/{self.n}", AMBER, 0.8),
                 (f"blocks seen {len(blocks)}/{self.n // 2}", WHITE, 0.8), (f"tracking error {self.status.get('err', err):.4f} rad", WHITE, 0.7),
                 (f"t = {time.perf_counter() - self.t0:5.1f} s", WHITE, 0.7)]
        for k, (text, color, scale) in enumerate(lines):
            label(info, text, (16, 40 + 42 * k), color, scale)
        self.write(canvas)
        if self.window:
            cv2.imshow("scan demo (q to close the window)", cv2.resize(canvas, (1280, 720)))
            cv2.waitKey(1)

    def write(self, canvas):
        now = time.perf_counter()
        copies = 1 if self.last_write is None else max(1, round((now - self.last_write) * self.fps))
        self.last_write = now
        for _ in range(min(copies, 12)):
            self.video.write(canvas)
        self.frames += copies

    def snapshot(self, out: Path, view_number: int, view) -> dict:
        """Full-resolution detection at a viewpoint; saves both images and returns what each camera read."""
        sim_img = self.sim_camera_image(self.rsnap)
        c_s, ids_s = detect(self.detector, sim_img, self.n)
        cv2.imwrite(str(out / f"view_{view_number:02d}_sim.png"), sim_img)
        record = dict(view=view_number, predicted=sorted(view.visible), sim_read=sorted(ids_s))
        if self.camera is not None:
            real = None
            for _ in range(5):
                real = self.real_image()
            if real is not None:
                c_r, ids_r = detect(self.detector, real, self.n)
                cv2.imwrite(str(out / f"view_{view_number:02d}_real.png"), real)
                record["real_read"] = sorted(ids_r)
        return record

    def close(self):
        self.video.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(ROOT / "configs" / "survey-real.json"))
    parser.add_argument("--ip")
    parser.add_argument("--speed", type=float, default=0.15)
    parser.add_argument("--views", type=int, default=0)
    parser.add_argument("--hold", type=float, default=1.5, help="seconds to stay at each viewpoint")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--no-tower", action="store_true", help="the physical tower is NOT on the table")
    parser.add_argument("--return-start", action="store_true")
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("-y", "--yes", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()

    config = SurveyConfig.from_dict(json.loads(Path(args.config).read_text()))
    out = Path(args.output or ROOT / "results" / f"scan-demo-{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    world = SurveyWorld(config, Path(tempfile.mkdtemp()))
    arm = DualArm(world, ip=args.ip, viewer=False, speed=args.speed)
    q_start = arm.q if arm.q is not None else DRY_RUN_START.copy()
    arm.q = q_start
    world.set_q(q_start)
    print("planning the tour...")
    tour = plan_tour(world, config, q_start, tower_present=not args.no_tower, views_limit=args.views, return_start=args.return_start)
    total = sum(build_trajectory(leg.path, args.speed).duration for leg in tour.legs) + args.hold * len(tour.order)
    print(f"{len(tour.order)} viewpoints, {sum(len(l.path) - 1 for l in tour.legs)} path segments, about {total / 60:.1f} min")
    if args.ip and not args.yes:
        print("REAL ROBOT WILL MOVE through all viewpoints (tower " + ("absent!)" if args.no_tower else "present, checked)") + ".")
        if input("Type 'go' (user stop in hand): ").strip().lower() != "go":
            sys.exit("aborted")
    camera = None
    if args.ip:
        from hardware import D405

        camera = D405()
    rec = Recorder(world, config, camera, out, args.fps, not args.no_window)
    records, failure = [], None
    try:
        rec.status.update(phase="ready", view="-")
        arm.hold(1.0, rec.tick)
        for leg in tour.legs:
            n_view = leg.view
            rec.status.update(phase=f"moving: {leg.label}", view=f"{(n_view if n_view is not None else len(tour.order))}/{len(tour.order)}")
            stats = arm.run(leg.path, leg.label, tower=leg.tower_checked, on_tick=lambda q, e: (rec.status.update(err=e), rec.tick(q, e)))
            if n_view is None:
                continue
            rec.status.update(phase=f"scanning at viewpoint {n_view + 1}", err=stats["max_tracking_error_rad"])
            arm.hold(args.hold / 2, rec.tick)
            view = tour.views[tour.order[n_view]]
            record = rec.snapshot(out, n_view + 1, view)
            record.update(stats)
            records.append(record)
            real_txt = f", real read {len(record['real_read'])}" if "real_read" in record else ""
            print(f"view {n_view + 1}/{len(tour.order)}: predicted {len(record['predicted'])}, sim read {len(record['sim_read'])}{real_txt}")
            arm.hold(args.hold / 2, rec.tick)
        rec.status.update(phase="done")
        arm.hold(2.5, rec.tick)
    except Exception as exc:  # keep what was recorded: the video and the partial results are still useful
        failure = f"{type(exc).__name__}: {exc}"
        print("STOPPED:", failure)
    finally:
        rec.close()
        if camera is not None:
            camera.close()
        arm.close()
    summary = dict(stopped=failure, markers=rec.n, real_seen=sorted(rec.seen_real), sim_seen=sorted(rec.seen_sim), views=records,
                   real_missing=sorted(set(range(rec.n)) - rec.seen_real) if args.ip else None,
                   sim_missing=sorted(set(range(rec.n)) - rec.seen_sim))
    (out / "scan.json").write_text(json.dumps(summary, indent=1))
    raw = out / "demo_raw.mp4"
    final = out / "demo.mp4"
    code = __import__("subprocess").call(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(final)])
    if code == 0:
        raw.unlink()
    print(f"\nsim markers read: {len(rec.seen_sim)}/{rec.n}" + (f", real markers read: {len(rec.seen_real)}/{rec.n}" if args.ip else ""))
    print(f"video: {final if code == 0 else raw}\nresults: {out}")


if __name__ == "__main__":
    main()
