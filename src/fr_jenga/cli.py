"""Command line entry points for running and replaying contact experiments."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from .config import ActionConfig, SceneConfig
from .experiment import run_experiment


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run approach, probe, push, withdrawal, and settling")
    run.add_argument("--config", type=Path, help="JSON with scene, action, and optional robot sections")
    run.add_argument("--scene", choices=["single", "stack", "tower"])
    run.add_argument("--layers", type=int)
    run.add_argument("--target")
    run.add_argument("--side", choices=["-x", "+x", "-y", "+y"], help="Approached face, e.g. --side=-x")
    run.add_argument("--speed", type=float, help="m/s")
    run.add_argument("--max-travel", type=float, help="m after contact")
    run.add_argument("--force-limit", type=float, help="N")
    run.add_argument("--probe-travel", type=float, help="m after contact")
    run.add_argument("--probe-only", action="store_true", default=None)
    run.add_argument("--timeout", type=float, help="Active approach/probe/push budget in seconds")
    run.add_argument("--settle-time", type=float, help="Post-withdrawal seconds")
    run.add_argument("--timestep", type=float, help="Physics timestep in seconds")
    run.add_argument("--seed", type=int)
    run.add_argument("--robot", action="store_true", default=None, help="Attach tool to dynamic Menagerie FR3")
    run.add_argument("--viewer", action="store_true", help="Open live MuJoCo desktop viewer")
    run.add_argument("--output", type=Path, help="Fresh output directory; defaults to timestamped results/")
    episode = commands.add_parser("episode", help="Execute an explicit primitive sequence in one persistent world")
    episode.add_argument("--config", type=Path, required=True, help="JSON containing scene, robot, and primitives")
    episode.add_argument("--output", type=Path, help="Fresh episode artifact directory")
    survey = commands.add_parser("survey", help="Plan wrist-camera viewpoints that read the tower's ArUco markers")
    survey.add_argument("--config", type=Path, help="JSON with scene, camera, marker and planning sections")
    survey.add_argument("--distance", type=float, help="Tower centre distance in front of the robot base, m")
    survey.add_argument("--lateral", type=float, help="Tower offset to the base's left, m")
    survey.add_argument("--yaw", type=float, help="Tower rotation about its axis, degrees")
    survey.add_argument("--views-per-marker", type=int, help="Required readings per marker")
    survey.add_argument("--workers", type=int, help="Worker processes (0 = all cores)")
    survey.add_argument("--no-verify", action="store_true", help="Skip rendering and OpenCV detection of each viewpoint")
    survey.add_argument("--sweep", action="store_true", help="Compare coverage over --distances x --yaws instead of planning")
    survey.add_argument("--distances", type=float, nargs="+", default=[0.45, 0.55, 0.65, 0.75])
    survey.add_argument("--yaws", type=float, nargs="+", default=[0.0, 20.0, 45.0])
    survey.add_argument("--output", type=Path, help="Fresh output directory; defaults to timestamped results/")
    study = commands.add_parser("push-study", help="Test every full push (reach, manipulability, physics) and find the best tower placement")
    study.add_argument("--placement", type=float, nargs=3, metavar=("DISTANCE", "LATERAL", "YAW_DEG"),
                       help="Skip the placement search and study this tower pose relative to the robot base")
    study.add_argument("--shaft-length", type=float, default=0.20, help="Pusher shaft length in m (must exceed the stroke)")
    study.add_argument("--force-limit", type=float, default=30.0, help="Commanded push force limit in N for the physical trials")
    study.add_argument("--workers", type=int, default=0, help="Worker processes (0 = all cores)")
    study.add_argument("--output", type=Path, default=Path("results/push-study"))
    replay = commands.add_parser("replay", help="View logged poses; this is playback, not a new experiment")
    replay.add_argument("directory", type=Path)
    replay.add_argument("--speed", type=float, default=1.0)
    render = commands.add_parser("render", help="Save a PNG of a logged experiment")
    render.add_argument("directory", type=Path)
    render.add_argument("--time", type=float, default=0.0, help="Simulation time in seconds")
    render.add_argument("--output", type=Path)
    return parser


def _load_replay(directory):
    model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    data = mujoco.MjData(model)
    states = np.load(directory / "states.npz")
    summary = json.loads((directory / "summary.json").read_text())
    return model, data, states, summary


def _camera(model, data, states, robot):
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = model.stat.center if robot else states["block_position"][0].mean(axis=0)
    camera.distance = 2.0 if robot else 0.65
    camera.azimuth, camera.elevation = 135, -25
    return camera


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "episode":
            from .world import World, Primitive
            settings = json.loads(args.config.read_text())
            unknown = set(settings) - {"scene", "robot", "primitives"}
            if unknown or not isinstance(settings.get("primitives"), list):
                raise ValueError("Episode config requires primitives list and only scene/robot/primitives sections")
            primitives = []
            for entry in settings["primitives"]:
                if set(entry) - {"kind", "action"}:
                    raise ValueError("Each primitive accepts kind and optional action")
                primitives.append(Primitive(entry["kind"], ActionConfig(**entry["action"]) if "action" in entry else None))
            output = args.output or Path("results") / ("episode-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
            if output.exists() and any(output.iterdir()):
                raise FileExistsError(f"Episode artifacts already exist in {output}")
            output.mkdir(parents=True, exist_ok=True)
            world = World(robot=settings.get("robot", True))
            initialization = world.reset(SceneConfig(**settings.get("scene", {})))
            (output / "initialization.json").write_text(json.dumps(initialization, indent=2) + "\n")
            if initialization["accepted"]:
                for index, primitive in enumerate(primitives):
                    result = world.execute(primitive, output=output / f"{index:02d}-{primitive.kind}")
                    print(f"{index:02d} {primitive.kind}: {result['termination_reason']}")
                    if world.status != "ready":
                        break
            (output / "episode.json").write_text(json.dumps({"status": world.status,
                "initialization": initialization, "actions": world.history,
                "remaining_blocks": sorted(world.remaining_blocks)}, indent=2) + "\n")
            print(f"Artifacts: {output.resolve()}")
            return 0 if world.status == "ready" else 2
        if args.command == "push-study":
            from .push_study import run_final, search_placements
            from .pushability import PushStudyConfig
            from .survey import SurveyConfig, real_tower_scene
            scene = real_tower_scene(pusher_shaft_length=args.shaft_length)
            study = PushStudyConfig(force_limit=args.force_limit)
            coarse = fine = best = None
            if args.placement:
                placement = tuple(args.placement)
            else:
                coarse, fine, best = search_placements(scene, SurveyConfig(scene=scene), args.output, workers=args.workers)
                placement = tuple(best["placement"].values())
            summary = run_final(scene, placement, study, args.output, workers=args.workers, coarse=coarse, fine=fine, best=best)
            print(json.dumps(summary, indent=1))
            print(f"Report: {(args.output / 'report.html').resolve()}")
            return 0
        if args.command == "survey":
            from dataclasses import replace
            import math
            from .survey import SurveyConfig, sweep_placements
            from .survey_report import run_survey
            config = SurveyConfig.from_dict(json.loads(args.config.read_text()) if args.config else {})
            scene = config.scene
            if args.distance is not None or args.lateral is not None:
                base = scene.robot_base_position
                scene = replace(scene, tower_xy=(0.0, 0.0), robot_base_position=(
                    -args.distance if args.distance is not None else base[0],
                    -args.lateral if args.lateral is not None else base[1], base[2]))
            if args.yaw is not None:
                scene = replace(scene, tower_yaw=math.radians(args.yaw))
            planning = config.planning
            if args.views_per_marker is not None:
                planning = replace(planning, views_per_marker=args.views_per_marker)
            if args.workers is not None:
                planning = replace(planning, workers=args.workers)
            config = replace(config, scene=scene, planning=planning)
            if args.sweep:
                output = args.output or Path("results") / ("survey-sweep-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
                if output.exists() and any(output.iterdir()):
                    raise FileExistsError(f"Sweep artifacts already exist in {output}")
                output.mkdir(parents=True, exist_ok=True)
                rows = sweep_placements(config, args.distances, args.yaws, [config.scene.robot_base_position[1] * -1], output / "textures")
                (output / "sweep.json").write_text(json.dumps(rows, indent=1) + "\n")
                print(f"Artifacts: {output.resolve()}")
                return 0
            result = run_survey(config, args.output, verify=not args.no_verify)
            print(json.dumps({k: v for k, v in result["summary"].items() if k != "unreachable_markers"}, indent=1))
            check = result.get("render_check")
            if check:
                print(f"Render check: {check['predicted_and_read']}/{check['predicted_reads']} predicted readings decoded; "
                      f"marker position error median {check['position_error_mm']['median']:.2f} mm")
            print(f"Artifacts: {result['output']}")
            return 0
        if args.command == "run":
            settings = json.loads(args.config.read_text()) if args.config else {}
            unknown = set(settings) - {"scene", "action", "robot"}
            if unknown:
                raise ValueError(f"Unknown configuration sections: {sorted(unknown)}")
            scene_args, action_args = settings.get("scene", {}).copy(), settings.get("action", {}).copy()
            for name in asdict(SceneConfig()):
                value = getattr(args, name, None)
                if value is not None:
                    scene_args[name] = value
            for name in asdict(ActionConfig()):
                value = getattr(args, name, None)
                if value is not None:
                    action_args[name] = value
            robot = args.robot if args.robot is not None else settings.get("robot", False)
            output = args.output or Path("results") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            result = run_experiment(SceneConfig(**scene_args), ActionConfig(**action_args),
                                    output=output, robot=robot, viewer=args.viewer)
            print(json.dumps({k: result[k] for k in ["termination_reason", "target_displacement_m",
                  "peak_contact_force_N", "peak_neighbor_displacement_m", "settled"]}, indent=2))
            print(f"Artifacts: {output.resolve()}")
            return 2 if result["termination_reason"] == "numerical_failure" else 0
        model, data, states, summary = _load_replay(args.directory)
        if args.command == "render":
            from PIL import Image
            index = int(np.argmin(np.abs(states["time_s"] - args.time)))
            data.qpos[:] = states["qpos"][index]
            data.qvel[:] = states["qvel"][index]
            data.time = float(states["time_s"][index])
            mujoco.mj_forward(model, data)
            camera = _camera(model, data, states, summary["robot"])
            with mujoco.Renderer(model, height=960, width=1280) as renderer:
                renderer.update_scene(data, camera=camera)
                destination = args.output or args.directory / "preview.png"
                Image.fromarray(renderer.render()).save(destination)
            print(destination.resolve())
            return 0
        if args.speed <= 0:
            raise ValueError("Replay speed must be positive")
        from mujoco import viewer as viewer_module
        with viewer_module.launch_passive(model, data) as view:
            camera = _camera(model, data, states, summary["robot"])
            view.cam.lookat[:], view.cam.distance = camera.lookat, camera.distance
            view.cam.azimuth, view.cam.elevation = camera.azimuth, camera.elevation
            start = time.monotonic()
            for i, timestamp in enumerate(states["time_s"]):
                if not view.is_running():
                    break
                data.qpos[:], data.qvel[:] = states["qpos"][i], states["qvel"][i]
                data.time = float(timestamp)
                mujoco.mj_forward(model, data)
                view.sync()
                delay = start + float(timestamp) / args.speed - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
        return 0
    except (ValueError, TypeError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
