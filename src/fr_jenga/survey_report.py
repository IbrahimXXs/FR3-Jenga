"""Run a survey end to end and write its artifacts: viewpoints, coverage, renders, plots."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from .survey import (SurveyConfig, SurveyWorld, Viewpoint, evaluate_candidates, order_tour,
                     rotation_to_quaternion_xyzw, select_viewpoints, summarize, transform)

FACES = ("-x", "+x", "-y", "+y")


def _base_rotation(world: SurveyWorld) -> np.ndarray:
    w, x, y, z = world.config.scene.robot_base_quaternion
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.array([w, x, y, z]) / np.linalg.norm([w, x, y, z]))
    return matrix.reshape(3, 3)


def to_base(world: SurveyWorld, position: np.ndarray, rotation: np.ndarray | None = None):
    """World -> robot-base frame, the frame the real FR3 reports poses in."""
    base_rotation = _base_rotation(world)
    p = base_rotation.T @ (np.asarray(position) - world.base_position)
    return p if rotation is None else (p, base_rotation.T @ rotation)


def viewpoint_record(world: SurveyWorld, index: int, view: Viewpoint, route: dict[str, Any]) -> dict[str, Any]:
    cam_p, cam_r = to_base(world, view.position, view.rotation)
    flange_p, flange_r = world.flange_pose(view.q)
    flange_p, flange_r = to_base(world, flange_p, flange_r)
    markers = {m.id: m for m in world.markers}
    return dict(
        index=index, q=view.q.tolist(), aimed_at_marker=view.source, route=route["route"],
        approach_waypoints_q=route["waypoints"],
        max_joint_delta_from_previous_rad=route["max_joint_delta_rad"],
        joint_limit_margin_rad=float(np.min(np.minimum(view.q - world.lo, world.hi - view.q))),
        camera_in_base=dict(position=cam_p.tolist(), quaternion_xyzw=rotation_to_quaternion_xyzw(cam_r),
                            matrix=transform(cam_r, cam_p)),
        flange_in_base=dict(position=flange_p.tolist(), quaternion_xyzw=rotation_to_quaternion_xyzw(flange_r),
                            matrix=transform(flange_r, flange_p)),
        visible_markers=[dict(id=i, block=markers[i].block, end=markers[i].end, face=markers[i].face,
                              distance_m=round(d, 4), incidence_deg=round(a, 1), side_px=round(s, 1))
                         for i, (d, a, s) in sorted(view.visible.items())])


def marker_records(world: SurveyWorld) -> list[dict[str, Any]]:
    out = []
    for m in world.markers:
        p, r = to_base(world, m.center, m.rotation)
        out.append(dict(id=m.id, block=m.block, end=m.end, layer=m.layer, face=m.face, size_m=2 * m.half,
                        in_base=dict(position=p.tolist(), quaternion_xyzw=rotation_to_quaternion_xyzw(r))))
    return out


def verify_renders(world: SurveyWorld, views: list[Viewpoint], order: list[int], output: Path) -> dict[str, Any]:
    """Render each viewpoint, read the markers with OpenCV and compare with the prediction and truth."""
    cam = world.config.camera
    detector = cv2.aruco.ArucoDetector(world.config.marker.aruco_dictionary(), _detector_parameters())
    markers = {m.id: m for m in world.markers}
    half = world.config.marker.size / 2
    object_points = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], dtype=np.float32)
    renderer = mujoco.Renderer(world.model, cam.height, cam.width)
    output.mkdir(parents=True, exist_ok=True)
    rows, position_errors, rotation_errors = [], [], []
    try:
        for rank, i in enumerate(order):
            view = views[i]
            world.set_q(view.q)
            mujoco.mj_forward(world.model, world.data)
            renderer.update_scene(world.data, camera="wrist_cam")
            image = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            corners, ids, _ = detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            detected = {} if ids is None else {int(k): c.reshape(4, 2) for k, c in zip(ids.ravel(), corners)}
            for marker_id, uv in detected.items():
                if marker_id not in markers:
                    continue
                ok, rvec, tvec = cv2.solvePnP(object_points, uv.astype(np.float32), cam.matrix, np.zeros(5),
                                              flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok:
                    continue
                rotation = view.rotation @ cv2.Rodrigues(rvec)[0]
                position = view.position + view.rotation @ tvec.ravel()
                truth = markers[marker_id]
                position_errors.append(1000 * float(np.linalg.norm(position - truth.center)))
                cos = (np.trace(rotation.T @ truth.rotation) - 1) / 2
                rotation_errors.append(math.degrees(math.acos(max(-1.0, min(1.0, cos)))))
            predicted = set(view.visible)
            found = set(detected) & set(markers)
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(image, corners, ids)
            cv2.putText(image, f"viewpoint {rank}: predicted {len(predicted)}, read {len(found & predicted)}",
                        (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imwrite(str(output / f"view_{rank:02d}.png"), image)
            rows.append(dict(viewpoint=rank, predicted=len(predicted), predicted_and_read=len(found & predicted),
                             missed=sorted(predicted - found), read_but_not_predicted=len(found - predicted)))
    finally:
        renderer.close()
    total = sum(r["predicted"] for r in rows)
    read = sum(r["predicted_and_read"] for r in rows)
    return dict(viewpoints=rows, predicted_reads=total, predicted_and_read=read,
                read_fraction=read / total if total else None, poses_estimated=len(position_errors),
                position_error_mm=_stats(position_errors), rotation_error_deg=_stats(rotation_errors),
                note="Ideal pinhole render of the sticker textures: no sensor noise, blur or lighting variation.")


def _detector_parameters():
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return parameters


def _stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return dict(median=float(np.median(values)), p95=float(np.percentile(values, 95)), max=float(np.max(values)))


def plot_survey(world: SurveyWorld, views: list[Viewpoint], order: list[int], counts: dict[int, int],
                reachable: set[int], path: Path) -> None:
    k = world.config.planning.views_per_marker
    scene = world.config.scene
    fig = plt.figure(figsize=(17, 9))
    grid = fig.add_gridspec(2, 5, width_ratios=[2.2, 1, 1, 1, 1], height_ratios=[1, 0.06])
    ax = fig.add_subplot(grid[0, 0])
    yaw = scene.tower_yaw
    half = np.array([scene.block_dimensions[0], scene.block_dimensions[0]]) / 2
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    base = world.base_position
    tower = (corners @ rot.T + np.array(scene.tower_xy)) - base[:2]
    ax.add_patch(Polygon(tower, closed=True, color="#b98b52", zorder=2))
    ax.add_patch(Circle((0, 0), 0.855, fill=False, ls="--", color="gray", zorder=1))
    ax.add_patch(Circle((0, 0), 0.06, color="#333", zorder=3))
    for rank, i in enumerate(order):
        p = to_base(world, views[i].position)
        z = (views[i].rotation[:, 2])[:2]
        z = z / (np.linalg.norm(z) + 1e-9) * 0.05
        ax.annotate("", xy=p[:2] + z, xytext=p[:2], arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.8), zorder=4)
        ax.plot(*p[:2], "o", ms=3, color="#1f77b4", zorder=4)
        ax.text(*(p[:2] - z * 0.4), str(rank), fontsize=6, ha="center", va="center")
    ax.set_aspect("equal")
    ax.set_xlim(-0.2, 1.0)
    ax.set_ylim(-0.7, 0.7)
    ax.set_xlabel("robot base x [m]")
    ax.set_ylabel("robot base y [m]")
    ax.set_title(f"Top view: {len(order)} camera positions (dashed: 855 mm reach)")
    for column, face in enumerate(FACES, start=1):
        a = fig.add_subplot(grid[0, column])
        members = [m for m in world.markers if m.face == face]
        for m in members:
            right = m.right[:2]
            across = float((m.center[:2] - np.array(scene.tower_xy)) @ right)
            slot = int(round(across / (scene.block_dimensions[1] + scene.spacing)))
            n = counts.get(m.id, 0)
            color = "#4caf50" if n >= k else ("#c5e1a5" if n > 0 else ("#ffb74d" if m.id in reachable else "#e57373"))
            a.add_patch(Rectangle((slot + 1 - 0.45, m.layer - 0.45), 0.9, 0.9, color=color))
            a.text(slot + 1, m.layer, str(m.id), ha="center", va="center", fontsize=5.5)
        a.set_xlim(-0.6, 2.6)
        a.set_ylim(-0.6, scene.num_layers - 0.4)
        a.set_xticks([])
        a.set_yticks(range(0, scene.num_layers, 2))
        a.set_title(f"{face} face\n{sum(counts.get(m.id, 0) > 0 for m in members)}/{len(members)} read", fontsize=9)
        if column > 1:
            a.set_yticklabels([])
        else:
            a.set_ylabel("layer (0 = bottom)")
    legend = fig.add_subplot(grid[1, :])
    legend.axis("off")
    for x, (color, label) in enumerate((("#4caf50", f"read in >= {k} viewpoints"), ("#c5e1a5", "read in fewer"),
                                         ("#ffb74d", "readable from a reachable pose, not selected"),
                                         ("#e57373", "not readable from any reachable pose"))):
        legend.add_patch(Rectangle((x * 0.25, 0.2), 0.02, 0.5, color=color))
        legend.text(x * 0.25 + 0.03, 0.45, label, va="center", fontsize=8)
    fig.suptitle(f"Wrist-camera survey: tower {world.config.scene.block_dimensions[0] * 1000:.0f} x "
                 f"{world.config.scene.block_dimensions[1] * 1000:.0f} x {world.config.scene.block_dimensions[2] * 1000:.0f} mm blocks, "
                 f"{abs(base[0] - scene.tower_xy[0]):.2f} m from the base, yaw {math.degrees(yaw):.0f} deg")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_survey(config: SurveyConfig, output: Path | None = None, *, verify: bool = True, progress=print) -> dict[str, Any]:
    output = output or Path("results") / ("survey-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Survey artifacts already exist in {output}")
    output.mkdir(parents=True, exist_ok=True)
    world = SurveyWorld(config, output / "textures")
    (output / "scene.xml").write_text(world.xml)
    poses = world.candidates()
    progress(f"Evaluating {len(poses)} aimed camera poses (IK, collisions, visibility)...")
    found = [v for v in evaluate_candidates(world, poses, config.planning.workers) if v]
    if not found:
        raise RuntimeError("no reachable, collision-free camera pose; move the tower closer to the robot")
    chosen = select_viewpoints(world, found)
    order, legs = order_tour(world, found, chosen)
    summary = summarize(world, found, chosen)
    summary["candidate_poses"], summary["reachable_poses"] = len(poses), len(found)
    summary["blocked_legs"] = sum(leg["route"] == "blocked" for leg in legs)
    reachable = {m for v in found for m in v.visible}
    counts = {m.id: sum(m.id in found[i].visible for i in chosen) for m in world.markers}
    plot_survey(world, found, order, counts, reachable, output / "coverage.png")
    records = [viewpoint_record(world, rank, found[i], leg) for rank, (i, leg) in enumerate(zip(order, legs))]
    tower_in_base = to_base(world, np.array([*config.scene.tower_xy, config.scene.table_top]))
    result: dict[str, Any] = dict(summary=summary)
    if verify:
        progress("Rendering each viewpoint and reading the stickers with OpenCV...")
        result["render_check"] = verify_renders(world, found, order, output / "renders")
    document = dict(
        description="Wrist-camera viewpoints for the ArUco-marked tower. Joint angles are FR3 joints 1-7 in radians; "
                    "poses are in the robot base frame (x forward, y left, z up), metres.",
        scene=dict(asdict(config.scene), tower_base_in_robot_frame=tower_in_base.tolist()),
        camera=dict(asdict(config.camera), intrinsics=config.camera.matrix.tolist()),
        marker=asdict(config.marker), planning=asdict(config.planning), hand=asdict(config.hand), summary=summary,
        tour_start_q=[float(x) for x in __import__("fr_jenga.fr3", fromlist=["HOME"]).HOME],
        viewpoints=records, markers=marker_records(world), render_check=result.get("render_check"))
    (output / "viewpoints.json").write_text(json.dumps(document, indent=1) + "\n")
    (output / "report.md").write_text(render_markdown(config, summary, records, result.get("render_check"), tower_in_base))
    result["output"] = str(output.resolve())
    return result


def render_markdown(config: SurveyConfig, summary: dict[str, Any], records: list[dict[str, Any]],
                    check: dict[str, Any] | None, tower_in_base: np.ndarray) -> str:
    s, scene, cam = summary, config.scene, config.camera
    lines = [
        "# Wrist-camera survey", "",
        f"Tower: {scene.block_dimensions[0] * 1000:.0f} x {scene.block_dimensions[1] * 1000:.0f} x {scene.block_dimensions[2] * 1000:.0f} mm blocks, "
        f"54 blocks, 108 markers ({config.marker.size * 1000:.0f} mm, {config.marker.dictionary}).",
        f"Tower base centre in the robot base frame: x = {tower_in_base[0]:.3f} m, y = {tower_in_base[1]:.3f} m, "
        f"z = {tower_in_base[2]:.3f} m; yaw {math.degrees(scene.tower_yaw):.0f} deg.",
        f"Camera: {cam.width}x{cam.height}, {cam.fovy_deg:g} deg vertical FOV, range {cam.min_range:.2f}-{cam.max_range:.2f} m, "
        f"incidence <= {cam.max_incidence_deg:g} deg, marker >= {cam.min_marker_px:g} px.", "",
        "## Reachability", "",
        f"* Candidate camera poses tried: {s['candidate_poses']}; reachable and collision-free: {s['reachable_poses']}.",
        f"* Markers readable from at least one reachable pose: **{s['markers_readable_from_some_reachable_pose']} / {s['markers']}**.",
        f"* Blocks with at least one readable marker: **{s['blocks_with_a_readable_marker']} / {s['blocks']}**.",
        f"* Selected viewpoints: **{s['selected_viewpoints']}**; markers read at least once: {s['markers_seen_by_selection']}, "
        f"at least {s['k']} times: {s['markers_seen_at_least_k_times']}; blocks covered: {s['blocks_seen_by_selection']}.",
        f"* Tour legs needing an intermediate waypoint that is also blocked: {s['blocked_legs']}.", "",
        "| Face | markers | readable from a reachable pose | read by selection |", "| --- | --- | --- | --- |"]
    for face, row in s["per_face"].items():
        lines.append(f"| {face} | {row['total']} | {row['readable']} | {row['selected']} |")
    if s["unreachable_markers"]:
        lines += ["", f"Unreadable marker IDs: {', '.join(map(str, s['unreachable_markers']))}"]
    if check:
        pe, re_ = check["position_error_mm"], check["rotation_error_deg"]
        lines += ["", "## Render check (OpenCV on MuJoCo renders)", "",
                  f"* Predicted readable markers actually decoded: {check['predicted_and_read']} / {check['predicted_reads']}.",
                  f"* Marker pose from `solvePnP` vs truth: position median {pe['median']:.2f} mm, 95th pct {pe['p95']:.2f} mm; "
                  f"rotation median {re_['median']:.2f} deg, 95th pct {re_['p95']:.2f} deg." if pe and re_ else "",
                  f"* {check['note']}"]
    lines += ["", "## Viewpoints (tour order from the HOME posture)", "",
              "| # | route | camera x, y, z in base [m] | markers | q1..q7 [rad] |", "| --- | --- | --- | --- | --- |"]
    for r in records:
        p = r["camera_in_base"]["position"]
        lines.append(f"| {r['index']} | {r['route']} | {p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f} | {len(r['visible_markers'])} | "
                     + " ".join(f"{x:+.3f}" for x in r["q"]) + " |")
    return "\n".join(lines) + "\n"
