"""Capture a scan dataset for the tower reconstruction: frames + measured joint angles at every viewpoint.

    python franka/14_capture_scan.py --ip 172.16.0.2 -y

Runs the planned viewpoint tour on the real robot (tower assumed standing, every leg checked against it; same safety
as 11/13) and at each viewpoint, standing still, saves several D405 frames with the joint angles measured before and
after. Output: results/scan-data-<time>/{dataset.json, images/view_NN_F.png}. Reconstruct with
``python scripts/reconstruct_tower.py <that directory>``.
"""

import argparse
import json
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "camera"))

import tempfile

from fr_jenga.dual import DualArm, build_trajectory
from fr_jenga.scan import plan_tour
from fr_jenga.survey import SurveyConfig, SurveyWorld


def open_camera(announce=True):
    """Open the D405, waiting (arm standing still) until it is available at 1280x720, e.g. after a re-plug."""
    from hardware import D405

    told = False
    while True:
        try:
            return D405()
        except (SystemExit, RuntimeError):
            if announce and not told:
                print("\n>>> The camera is not available at 1280x720 (USB dropped?). Re-plug the D405 into a USB 3 port; "
                      "the arm stays where it is and the scan continues automatically. <<<", flush=True)
                told = True
            time.sleep(3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(ROOT / "configs" / "survey-real.json"))
    parser.add_argument("--ip", required=True)
    parser.add_argument("--speed", type=float, default=0.15)
    parser.add_argument("--views-per-marker", type=int, default=3, help="redundancy of the tour (more views = better reconstruction)")
    parser.add_argument("--frames", type=int, default=8, help="frames saved per viewpoint")
    parser.add_argument("--settle", type=float, default=1.0, help="seconds to stand still before imaging")
    parser.add_argument("--views", type=int, default=0, help="limit the tour (testing)")
    parser.add_argument("--no-tower", action="store_true", help="the physical tower is NOT on the table")
    parser.add_argument("--return-start", action="store_true")
    parser.add_argument("-y", "--yes", action="store_true")
    parser.add_argument("--output")
    parser.add_argument("--tower-pad", type=float, default=0.05, help="extra distance (m) the arm, hand and cable keep from the tower: the planner sees an oversized box around it (blocks protrude after pushes, the camera cable has slack)")
    parser.add_argument("--assume-ready", action="store_true", help="with --plan-only: plan as if the arm were above the tool socket (where the calibration cycles end)")
    parser.add_argument("--plan-only", action="store_true", help="plan the tour, print it and exit without moving")
    parser.add_argument("--from-state", action="store_true",
                        help="(2026-11-13) plan the viewpoints for the tower as the newest scan state has it, blocks stacked on top included: the "
                             "nominal 18-level tower of the config has no markers above level 18, so stacked blocks were seen only by chance "
                             "(marker 59's block on layer 19 was missed twice)")
    args = parser.parse_args()

    config = SurveyConfig.from_dict(json.loads(Path(args.config).read_text()))
    config = replace(config, planning=replace(config.planning, views_per_marker=args.views_per_marker))
    if args.tower_pad > 0 and not args.no_tower:
        from fr_jenga.padding import padded_tower_boxes

        sc = config.scene
        cx, cy = sc.tower_xy[0] - sc.robot_base_position[0], sc.tower_xy[1] - sc.robot_base_position[1]  # tower centre in the robot base frame
        # 5 cm padding (2026-11-12: with the tower 38-40 cm from the base, 10 cm left no scan tour); the plate under the tower counts in the height
        # as tall as the tower is now: the newest scan's top level (blocks stacked on top add levels; 2026-11-13: fixed at 18 before)
        n_layers = sc.num_layers
        states = sorted((ROOT / "results" / "calibration" / "states").glob("state_*.json"), key=lambda p: p.stat().st_mtime)
        if states:
            try:
                n_layers = max(n_layers, 1 + max(b["layer"] for b in json.loads(states[-1].read_text())["blocks"].values()))
            except (ValueError, KeyError):
                pass
        print(f"tower keep-out: {n_layers} levels high", flush=True)
        boxes = padded_tower_boxes(cx, cy, sc.tower_yaw, sc.block_dimensions[0] / 2, args.tower_pad,
                                   sc.tower_base + n_layers * sc.block_dimensions[2] + 0.06 + args.tower_pad / 2)
        config = replace(config, planning=replace(config.planning, keep_out=(*config.planning.keep_out, *boxes)))
    # the tool, its socket and what stands round it are obstacles for the whole tour (2026-11-12: a tour touched the tool)
    from fr_jenga.toolgrasp import tool_area_boxes

    D = np.array(json.loads((ROOT / "camera" / "calibration" / "reconstruction_globals.json").read_text())["globals"]["hand_eye_matrix"])
    config = replace(config, planning=replace(config.planning, keep_out=(*config.planning.keep_out, *tool_area_boxes(ROOT, D))))
    out = Path(args.output or ROOT / "results" / f"scan-data-{time.strftime('%Y%m%d-%H%M%S')}")
    (out / "images").mkdir(parents=True, exist_ok=True)
    world = None
    if args.from_state and not args.no_tower:
        states = sorted((ROOT / "results" / "calibration" / "states").glob("state_*.json"), key=lambda p: p.stat().st_mtime)
        if states:
            import math
            import runpy

            from fr_jenga.reconstruct import wrap_pi

            state = json.loads(states[-1].read_text())
            yaw0 = math.radians(state["tower"]["yaw_deg"])
            ids = {}  # sticker numbers by block identity (block n owns 2n and 2n+1; a block turned end for end swaps them)
            for n, b in state["blocks"].items():
                flipped = abs(wrap_pi(math.radians(b["yaw_deg"]) - (yaw0 + (b["layer"] % 2) * math.pi / 2))) > math.pi / 2
                ids[(b["scene_block"], "A")], ids[(b["scene_block"], "B")] = (2 * int(n) + 1, 2 * int(n)) if flipped else (2 * int(n), 2 * int(n) + 1)
            build_world = runpy.run_path(str(ROOT / "scripts" / "plan_tool_pick.py"), run_name="plan_tool_pick")["build_world"]
            world, _ = build_world(config, state, config.planning.keep_out, config.planning.clearance, hand=config.hand, marker_ids=ids)
            config = world.config
            print(f"viewpoints planned for the tower of {states[-1].name}: {len(state['blocks'])} blocks, top layer "
                  f"{max(b['layer'] for b in state['blocks'].values())}", flush=True)
    if world is None:
        world = SurveyWorld(config, Path(tempfile.mkdtemp()))
    arm = DualArm(world, ip=args.ip, viewer=False, speed=args.speed)
    q_start = arm.q
    if args.plan_only and args.assume_ready:
        q_start = np.array(json.loads((ROOT / "results" / "tool-view" / "pickup_pose_socket.json").read_text())["q_pre"])  # above the tool socket, where calibration runs end
    print("planning the tour...")
    tour = plan_tour(world, config, q_start, tower_present=not args.no_tower, views_limit=args.views, return_start=args.return_start)
    total = sum(build_trajectory(leg.path, args.speed).duration for leg in tour.legs) + (args.settle + 1.5) * len(tour.order)
    print(f"{len(tour.order)} viewpoints, about {total / 60:.1f} min")
    if args.plan_only:
        print({k: v for k, v in tour.summary.items() if not isinstance(v, (list, dict))})
        print("plan only: nothing moved")
        arm.close()
        return
    if not args.yes:
        print("REAL ROBOT WILL MOVE through all viewpoints (tower " + ("absent!)" if args.no_tower else "present, checked)") + ".")
        if input("Type 'go' (user stop in hand): ").strip().lower() != "go":
            sys.exit("aborted")
    camera = open_camera()
    views = []
    intrinsics = dict(K=camera.K.tolist(), dist=camera.dist.tolist(), width=camera.width, height=camera.height, serial=camera.serial)
    try:
        for leg in tour.legs:
            try:
                arm.run(leg.path, leg.label, tower=leg.tower_checked)
            except RuntimeError as exc:
                # the leg's smoothed trajectory grazes an obstacle (2026-11-12: view 14 -> 15 against the tower padding): nothing moved;
                # plan this leg again from where the arm stands, with other seeds, and go on
                if "trajectory rejected" not in str(exc):
                    raise
                from fr_jenga.dual import validate_trajectory
                from fr_jenga.planner import plan_path_ompl

                print(f"{leg.label}: {str(exc)[-90:]}; planning this leg again", flush=True)
                world.set_tower_collidable(leg.tower_checked)
                for seed in range(101, 113):
                    path = plan_path_ompl(world, arm.q, np.asarray(leg.path[-1]), timeout=10, seed=seed, check_resolution=0.005)
                    if path is not None and not validate_trajectory(world, build_trajectory(path, args.speed)):
                        break
                else:
                    raise
                arm.run(path, leg.label + " (re-planned)", tower=leg.tower_checked)
            if leg.view is None:
                continue
            n = leg.view + 1
            captured = False
            for attempt in range(8):
                arm.hold(args.settle)
                q_before = np.array(arm.real_state()["q"])
                files = []
                try:
                    for k in range(args.frames):
                        cv2.imwrite(str(out / "images" / f"view_{n:02d}_{k}.png"), camera.read())
                        files.append(f"images/view_{n:02d}_{k}.png")
                except (SystemExit, RuntimeError):
                    camera.close()
                    camera = open_camera()
                    continue
                q_after = np.array(arm.real_state()["q"])
                if np.max(np.abs(q_after - q_before)) < 5e-4:
                    captured = True
                    break
                print(f"view {n}: the arm moved by {np.max(np.abs(q_after - q_before)):.4f} rad while imaging, retaking")
            if not captured:
                raise RuntimeError(f"view {n}: could not get a clean capture")
            views.append(dict(index=n - 1, q_before=q_before.tolist(), q_after=q_after.tolist(), q_cmd=arm.q.tolist(), frames=files,
                              planned_visible=sorted(tour.views[tour.order[leg.view]].visible)))
            print(f"view {n}/{len(tour.order)} captured ({args.frames} frames, q drift {np.max(np.abs(q_after - q_before)):.5f} rad)")
    finally:
        try:
            camera.close()
        except Exception:
            pass
        arm.close()
        shutil.copy(ROOT / "camera" / "calibration" / "handeye.json", out / "handeye.json")
        (out / "dataset.json").write_text(json.dumps(dict(
            created=time.strftime("%Y-%m-%d %H:%M:%S"), config=json.loads(Path(args.config).read_text()), views_per_marker=args.views_per_marker,
            intrinsics=intrinsics, tower_present=not args.no_tower, views=views, complete=len(views) == len(tour.order)), indent=1))
        print(f"\n{len(views)}/{len(tour.order)} views saved to {out}")


if __name__ == "__main__":
    main()
