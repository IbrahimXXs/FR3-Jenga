"""Plan a survey of the (virtual) tower and run it on the MuJoCo twin and, optionally, the real FR3 together.

    python franka/11_dual_view.py                       # twin only: plan, show the viewer, move nothing real
    python franka/11_dual_view.py --ip 172.16.0.2       # twin AND real robot, same command stream
    python franka/11_dual_view.py --ip 172.16.0.2 --camera --views 6    # also save the D405 + simulated image at each view

By default the tower is assumed NOT on the table: the plan avoids it virtually (conservative), except the first
leg out of the arm's current pose, which may overlap the virtual tower and is planned without it. If the real
tower IS standing there, pass --tower-present: then every leg is checked against it. Planning: survey viewpoints with the Franka Hand modelled, OMPL RRTConnect for legs
that are not straight; every executed trajectory is re-checked sample by sample before it is sent.

Safety: low speed (--speed, fraction of the joint limits, default 0.15), conservative collision thresholds,
abort if the arm deviates 0.08 rad from the command, confirmation before the first motion and between legs
(use -y to skip). Keep the user stop in your hand. Obstacles the model does not know (cables, boxes, monitors)
go in configs/survey-real.json under planning.keep_out, in the robot base frame.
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
from fr_jenga.planner import plan_path_ompl
from fr_jenga.survey import SurveyConfig, SurveyWorld, evaluate_candidates, order_tour, select_viewpoints, summarize

DRY_RUN_START = np.array([-0.1106, -0.1469, 0.0341, -1.7525, 0.051, 1.5957, 0.8139])  # where the arm rested on 2026-10-18


def ask(prompt: str, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    return input(prompt).strip().lower() in ("", "go", "y", "yes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(ROOT / "configs" / "survey-real.json"))
    parser.add_argument("--ip", help="robot address; omit for a twin-only run")
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument("--speed", type=float, default=0.15, help="fraction of the joint velocity limits")
    parser.add_argument("--views", type=int, default=0, help="visit only the first N viewpoints of the tour")
    parser.add_argument("--gripper-width", type=float, help="set the finger opening first, metres (0 closed .. 0.08 open); real and twin")
    parser.add_argument("--camera", action="store_true", help="save the real D405 frame and the simulated frame at each view")
    parser.add_argument("--tower-present", action="store_true",
                        help="the physical tower is on the table: every leg, including the first and the return, is checked against it")
    parser.add_argument("--return-start", action="store_true", help="drive back to the starting pose at the end")
    parser.add_argument("--plan-only", action="store_true", help="plan and print, do not execute")
    parser.add_argument("-y", "--yes", action="store_true", help="no confirmation prompts")
    parser.add_argument("--output")
    args = parser.parse_args()

    config = SurveyConfig.from_dict(json.loads(Path(args.config).read_text()))
    out = Path(args.output or ROOT / "results" / f"dual-view-{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    print("building the world (tower, stickers, FR3, camera, Franka Hand)...")
    world = SurveyWorld(config, Path(tempfile.mkdtemp()))
    world.model.vis.global_.offwidth = max(world.model.vis.global_.offwidth, config.camera.width)
    world.model.vis.global_.offheight = max(world.model.vis.global_.offheight, config.camera.height)

    # Real connection first: its child process is spawned before the viewer and camera exist.
    arm = DualArm(world, ip=args.ip, viewer=False, speed=args.speed)
    if args.gripper_width is not None:
        world.set_gripper(args.gripper_width)  # planning uses this opening; the real fingers are moved after confirmation below
    q_start = arm.q if arm.q is not None else DRY_RUN_START.copy()
    if args.ip:
        print(f"real gripper opening: {arm.gripper_width * 1000:.1f} mm" if arm.gripper_width is not None else "real gripper: not reachable")
    print(f"twin gripper opening used for planning: {world.gripper_width * 1000:.0f} mm")
    print("start pose q =", np.round(q_start, 3).tolist(), "(real robot)" if args.ip else "(twin only; assumed rest pose)")

    print("planning viewpoints...")
    t0 = time.time()
    views = [v for v in evaluate_candidates(world, world.candidates(), config.planning.workers) if v]
    chosen = select_viewpoints(world, views)
    summary = summarize(world, views, chosen)
    first = min(chosen, key=lambda i: float(np.max(np.abs(views[i].q - q_start))))
    order, legs = order_tour(world, views, chosen, start=views[first].q, planner=plan_path_ompl)
    if args.views:
        order, legs = order[:args.views], legs[:args.views]
    print(f"{len(views)} reachable poses, {summary['selected_viewpoints']} viewpoints cover "
          f"{summary['markers_seen_at_least_k_times']}/{summary['markers']} markers at least {summary['k']}x ({time.time() - t0:.0f} s)")

    # Leg 0: out of the current pose, physically no tower => planned without the virtual tower.
    world.set_tower_collidable(args.tower_present)
    if args.tower_present and world.collisions(q_start):
        sys.exit(f"the current pose collides with the tower: {world.collisions(q_start)[:3]}; move the arm clear of it first")
    leg0 = plan_path_ompl(world, q_start, views[first].q, seed=1) if np.max(np.abs(q_start - views[first].q)) > 1e-6 else [q_start]
    world.set_tower_collidable(True)
    if leg0 is None:
        sys.exit("no collision-free path from the current pose to the first viewpoint")
    paths = [("start -> view 1", leg0, args.tower_present)]
    here = views[first].q
    for n, (i, leg) in enumerate(zip(order, legs)):
        if leg["route"] == "blocked":
            sys.exit(f"leg to viewpoint {n + 1} is blocked")
        if n == 0:
            continue
        paths.append((f"view {n} -> view {n + 1}", [here, *[np.array(w) for w in leg["waypoints"]], views[i].q], True))
        here = views[i].q
    if args.return_start:
        world.set_tower_collidable(args.tower_present)
        back = plan_path_ompl(world, here, q_start, seed=2)
        world.set_tower_collidable(True)
        if back is None:
            sys.exit("no path back to the start pose")
        paths.append(("last view -> start", back, args.tower_present))

    total = 0.0
    print("\nplan:")
    for label, path, tower in paths:
        duration = build_trajectory(path, args.speed).duration
        total += duration
        print(f"  {label:<22} {len(path) - 1} segment(s), max joint move {max(float(np.max(np.abs(b - a))) for a, b in zip(path, path[1:])) if len(path) > 1 else 0:.2f} rad, "
              f"{duration:5.1f} s{'' if tower else '   [virtual tower ignored]'}")
    print(f"  total about {total / 60:.1f} min at speed {args.speed}\n")
    (out / "plan.json").write_text(json.dumps(dict(
        start_q=q_start.tolist(), speed=args.speed, summary={k: v for k, v in summary.items() if k != "unreachable_markers"},
        viewpoints=[dict(q=views[i].q.tolist(), camera_position=views[i].position.tolist(), markers=sorted(views[i].visible)) for i in order],
        legs=[dict(label=l, waypoints=[w.tolist() for w in p], tower_checked=t) for l, p, t in paths]), indent=1))
    print(f"plan saved to {out / 'plan.json'}")
    if args.plan_only:
        return

    if args.ip:
        print("REAL ROBOT WILL MOVE. Tower assumed " + ("PRESENT on the table (all legs checked against it)." if args.tower_present else
              "ABSENT (the first leg ignores the virtual tower; do not use this if the tower is standing there!)."))
        print("The table must be clear of anything the model does not know.")
        if not ask("Type 'go' to start (user stop in hand): ", False) and not args.yes:
            sys.exit("aborted")
    camera = None
    if args.camera and args.ip:
        from hardware import D405

        camera = D405()
    arm.speed = args.speed
    if args.ip and args.gripper_width is not None:
        arm.set_gripper(args.gripper_width)
    # The viewer is created here, after the robot process exists.
    import mujoco.viewer

    if not args.no_viewer:
        arm.viewer = mujoco.viewer.launch_passive(world.model, world.data)
        arm._show(q_start)
    renderer = mujoco.Renderer(world.model, config.camera.height, config.camera.width)
    records = []
    try:
        for n, (label, path, tower) in enumerate(paths):
            if not ask(f"[{n + 1}/{len(paths)}] {label}: Enter to run, 'q' to stop: ", args.yes or n == 0 and not args.ip):
                break
            stats = arm.run(path, label, tower=tower)
            print(f"   done in {stats['wall_s']:.1f} s, max tracking error {stats['max_tracking_error_rad']:.4f} rad")
            if label.startswith("last view"):
                continue
            time.sleep(0.6)  # settle before imaging
            view_id = n + 1
            record = dict(stats, view=view_id, q_cmd=arm.q.tolist())
            if args.ip:
                record["q_real"] = arm.real_state()["q"]
            mujoco.mj_forward(world.model, world.data)
            renderer.update_scene(world.data, camera="wrist_cam")
            cv2.imwrite(str(out / f"view_{view_id:02d}_sim.png"), cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
            if camera is not None:
                cv2.imwrite(str(out / f"view_{view_id:02d}_real.png"), camera.read())
            records.append(record)
    finally:
        (out / "run.json").write_text(json.dumps(records, indent=1))
        if camera is not None:
            camera.close()
        arm.close()
        renderer.close()
    print(f"results in {out}")


if __name__ == "__main__":
    main()
