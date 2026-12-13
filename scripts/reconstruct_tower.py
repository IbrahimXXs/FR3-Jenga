"""Reconstruct the tower from a scan dataset (``franka/14_capture_scan.py``) and build its MuJoCo twin.

    python scripts/reconstruct_tower.py results/scan-data-real

Writes ``<dataset>/reconstruction/``: tower_state.json (every block: sticker numbers, layer, slot, pose with
uncertainty), report.md, overlay_*.png (detected corners vs reprojected reconstruction on real frames), twin_*.png
(the MuJoCo tower at the recorded viewpoints next to the real frames, and an overview) and the settle-test result.
No block order is assumed: every block's place comes from where its two stickers are seen.
"""

import argparse
import json
import math
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from fr_jenga.reconstruct import Calibration, View, block_of, end_of, inv_T, make_T, project, reconstruct, rot_z, wrap_pi
from fr_jenga.reconstruct_export import settle_test, to_survey_config
from fr_jenga.reconstruct_sim import flange_T_base
from fr_jenga.survey import SurveyConfig, SurveyWorld


def detect_view(frames, detector, n_markers=108, min_fraction=0.5):
    """Median corners per marker over the frames of one view; a marker must be seen in at least half of them."""
    seen: dict[int, list[np.ndarray]] = {}
    for image in frames:
        corners, ids, _ = detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        if ids is None:
            continue
        for c, i in zip(corners, ids.ravel()):
            if int(i) < n_markers:
                seen.setdefault(int(i), []).append(c.reshape(4, 2))
    out = {}
    for mid, lst in seen.items():
        if len(lst) >= max(2, min_fraction * len(frames)):
            arr = np.array(lst)
            if np.max(np.std(arr, axis=0)) < 1.0:  # a stable decode, not a flickering false positive
                out[mid] = np.median(arr, axis=0)
    return out


def load(directory: Path, world: SurveyWorld, detector):
    data = json.loads((directory / "dataset.json").read_text())
    hand_eye = json.loads((directory / "handeye.json").read_text())
    K, dist = np.array(data["intrinsics"]["K"]), np.array(data["intrinsics"]["dist"])
    T_fc = np.array(hand_eye["T_flange_cam"])
    table_z = float(np.array(hand_eye["T_base_board"])[2, 3])
    # the tower may stand on a plate (configs/survey-real.json scene.tower_base, m): its bottom layer stands on the plate, not the table
    tower_base = float(json.loads((ROOT / "configs" / "survey-real.json").read_text())["scene"].get("tower_base", 0.0))
    table_z += tower_base
    cal = Calibration(K=K, dist=dist, T_flange_cam=T_fc, table_z=table_z)
    views, images = [], {}
    for v in data["views"]:
        frames = [cv2.imread(str(directory / f)) for f in v["frames"]]
        q = 0.5 * (np.array(v["q_before"]) + np.array(v["q_after"]))
        views.append(View(v["index"], flange_T_base(world, q) @ T_fc, detect_view(frames, detector)))
        images[v["index"]] = (frames[len(frames) // 2], q)
    return data, cal, views, images


def twin_fidelity(twin, renderer, detector, views, images) -> dict:
    """Does the twin show the same stickers in the same places? Render every recorded viewpoint, detect markers in
    the render and compare with the real detections (the render uses the uncorrected camera mount, so allow 25 px)."""
    same = wrong = missing = 0
    shifts = []
    for v in views:
        twin.set_q(images[v.index][1])
        mujoco.mj_forward(twin.model, twin.data)
        renderer.update_scene(twin.data, camera="wrist_cam")
        gray = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)
        sim = {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}
        for mid, real in v.corners.items():
            centre = real.mean(axis=0)
            if mid in sim and np.linalg.norm(sim[mid].mean(axis=0) - centre) < 25:
                same += 1
                shifts.append(float(np.linalg.norm(sim[mid].mean(axis=0) - centre)))
            elif any(np.linalg.norm(c.mean(axis=0) - centre) < 25 for c in sim.values()):
                wrong += 1
            else:
                missing += 1
    total = same + wrong + missing
    return dict(real_detections=total, same_id_same_place=same, wrong_id_there=wrong, not_found_in_twin=missing,
                fraction_correct=same / max(total, 1), median_centre_shift_px=float(np.median(shifts)) if shifts else None)


def overlay(rec, view, cal, image, path):
    img = image.copy()
    T_CB = inv_T(view.T_base_cam)
    from fr_jenga.reconstruct import R_K_M, marker_corners_local
    obj = marker_corners_local(cal.marker_size)
    for mid, corners in view.corners.items():
        b = rec.blocks.get(block_of(mid))
        if b is None:
            continue
        phi = b.markers.get(mid, 0.0)
        s = -1.0 if end_of(mid) == "A" else 1.0
        R = b.R()
        X = obj @ (R @ R_K_M(end_of(mid), phi)).T + R @ np.array([s * cal.block[0] / 2, 0, 0]) + np.array([b.x, b.y, b.z])
        uv = project(X, T_CB, cal.K, cal.dist)
        cv2.polylines(img, [corners.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.polylines(img, [uv.astype(np.int32).reshape(-1, 1, 2)], True, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(img, str(mid), tuple(corners[0].astype(int) + [0, -6]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "green: detected   red: reprojected reconstruction", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", nargs="+", help="scan dataset(s); several are merged in the order given (the last one wins "
                                                     "for blocks that moved between them)")
    parser.add_argument("--fix-globals", help="tower_state.json of an earlier fit: reuse its hand-eye correction, sticker size, "
                                              "block length and layer pitch instead of re-estimating them")
    parser.add_argument("--output", help="output directory (default: <last dataset>/reconstruction)")
    parser.add_argument("--no-self-calibration", action="store_true")
    parser.add_argument("--layer-height-mm", type=float,
                        help="impose a measured layer pitch (default: estimated from the data). Imposing a wrong value pushes the twin away from what the camera sees")
    args = parser.parse_args()
    dirs = [Path(d) for d in args.directory]
    out = Path(args.output) if args.output else dirs[-1] / "reconstruction"
    out.mkdir(exist_ok=True, parents=True)

    data = json.loads((dirs[-1] / "dataset.json").read_text())
    config = SurveyConfig.from_dict(data["config"])
    world = SurveyWorld(config, Path(tempfile.mkdtemp()))
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(config.marker.aruco_dictionary(), params)
    views, images, cal = [], {}, None
    for d in dirs:
        data_d, cal_d, views_d, images_d = load(d, world, detector)
        cal = cal or cal_d
        for v in views_d:  # one running index across datasets: later views are later in time
            new = len(views)
            views.append(View(new, v.T_base_cam, v.corners))
            images[new] = images_d[v.index]
    directory = dirs[-1]
    fixed = None
    if args.fix_globals:
        g = json.loads(Path(args.fix_globals).read_text())["globals"]
        fixed = dict(hand_eye_matrix=g["hand_eye_matrix"], sticker_size_m=g["sticker_size_m"], block_length_m=g["block_length_m"],
                     layer_height_m=g["layer_height_m"])
    print(f"{len(views)} views, markers per view: {[len(v.corners) for v in views]}")
    t0 = time.time()
    layer_height = args.layer_height_mm / 1000 if args.layer_height_mm else None  # default: estimated from the data
    rec = reconstruct(views, cal, self_calibrate=not args.no_self_calibration, progress=print, layer_height=layer_height, fixed_globals=fixed)
    print(f"reconstructed {len(rec.blocks)}/54 blocks in {time.time() - t0:.1f} s; missing blocks {rec.missing}")

    # repeatability: reconstruct from two disjoint halves of the views and compare
    half = {}
    try:  # a check only: a half of a short scan can be too thin to reconstruct (2026-11-13), which must not lose the full reconstruction
        for name, sel in (("even", views[0::2]), ("odd", views[1::2])):
            half[name] = reconstruct([replace(v, index=i) for i, v in enumerate(sel)], cal, self_calibrate=not args.no_self_calibration, layer_height=layer_height, fixed_globals=fixed)
    except Exception as e:
        print(f"split-half check skipped: {type(e).__name__}: {e}")
        half = {k: replace(rec, blocks={}) for k in ("even", "odd")}
    common = sorted(set(half["even"].blocks) & set(half["odd"].blocks))
    diffs = [1000 * math.hypot(half["even"].blocks[n].x - half["odd"].blocks[n].x, half["even"].blocks[n].y - half["odd"].blocks[n].y) for n in common]
    yaw_diffs = []
    for n in common:
        d = (half["even"].blocks[n].yaw - half["odd"].blocks[n].yaw) % math.pi
        yaw_diffs.append(math.degrees(min(d, math.pi - d)))
    rec.metrics["split_half_repeatability"] = dict(
        blocks=len(common), xy_median_mm=float(np.median(diffs)) if diffs else None, xy_p90_mm=float(np.percentile(diffs, 90)) if diffs else None,
        xy_max_mm=float(np.max(diffs)) if diffs else None, yaw_median_deg=float(np.median(yaw_diffs)) if yaw_diffs else None,
        over_5mm=[int(n) for n, d in zip(common, diffs) if d > 5.0],
        hand_eye_correction_halves_mm=[np.round(half[k].metrics["hand_eye_correction"]["translation_mm"], 2).tolist() for k in ("even", "odd")] if (fixed is None and not args.no_self_calibration) else None)

    # MuJoCo twin of the reconstruction + physical check
    twin_config, marker_ids, block_names = to_survey_config(rec, config)
    twin_config = replace(twin_config, marker=replace(twin_config.marker, size=rec.cal.marker_size))  # the stickers' measured size
    he = rec.metrics.get("hand_eye_correction")
    if he:  # the twin's camera is the corrected one the reconstruction found
        T_fc = cal.T_flange_cam @ np.array(he["matrix"])
        R = T_fc[:3, :3]
        pitch = -math.asin(np.clip(R[2, 0], -1, 1))
        rpy = [math.degrees(math.atan2(R[2, 1], R[2, 2])), math.degrees(pitch), math.degrees(math.atan2(R[1, 0], R[0, 0]))]
        twin_config = replace(twin_config, camera=replace(twin_config.camera, mount_position=tuple(float(x) for x in T_fc[:3, 3]),
                                                          mount_rpy_deg=tuple(rpy)))
    rec.metrics["physical_projection"] = to_survey_config.last_projection
    rec.metrics["settle_test"] = settle_test(twin_config)
    twin = SurveyWorld(twin_config, Path(tempfile.mkdtemp()), marker_ids=marker_ids)

    state = dict(
        dataset=[str(d) for d in dirs], globals=dict(hand_eye_matrix=(rec.metrics.get("hand_eye_correction") or {}).get("matrix"),
                                                   sticker_size_m=rec.cal.marker_size, block_length_m=rec.cal.block[0], layer_height_m=rec.layer_height),
        tower=dict(yaw_deg=math.degrees(rec.tower_yaw), center_base_xy_m=rec.tower_center, table_z_m=rec.z0,
                   riser_m=float(json.loads((ROOT / "configs" / "survey-real.json").read_text())["scene"].get("tower_base", 0.0)),
                                           layer_height_m=rec.layer_height),
        missing_blocks=rec.missing, metrics=rec.metrics,
        blocks={str(n): dict(sticker_ids=[2 * n, 2 * n + 1], scene_block=block_names.get(n), layer=b.layer, slot=b.slot,
                             position_base_m=[b.x, b.y, b.z], yaw_deg=math.degrees(b.yaw), roll_deg=math.degrees(b.roll),
                             pitch_deg=math.degrees(b.pitch), sigma_xy_mm=b.sigma_xy_mm, sigma_yaw_deg=b.sigma_yaw_deg, rms_px=b.rms_px,
                             confidence=b.confidence,
                             observations=b.n_obs, markers_seen=sorted(b.markers)) for n, b in sorted(rec.blocks.items())})
    (out / "tower_state.json").write_text(json.dumps(state, indent=1, default=float))
    (out / "twin_scene.xml").write_text(twin.xml)

    # overlays on real frames and twin renders at the recorded viewpoints
    twin.model.vis.global_.offwidth, twin.model.vis.global_.offheight = 1920, 1080
    renderer = mujoco.Renderer(twin.model, int(data["intrinsics"]["height"]), int(data["intrinsics"]["width"]))
    rec.metrics["twin_fidelity"] = twin_fidelity(twin, renderer, detector, views, images)
    shown = np.linspace(0, len(views) - 1, 6).astype(int)
    for i in shown:
        overlay(rec, getattr(rec, "views_corrected", views)[i], rec.cal, images[i][0], out / f"overlay_view_{i + 1:02d}.png")
        twin.set_q(images[i][1])
        mujoco.mj_forward(twin.model, twin.data)
        renderer.update_scene(twin.data, camera="wrist_cam")
        sim = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
        side = np.hstack([cv2.resize(images[i][0], (640, 360)), cv2.resize(sim, (640, 360))])
        cv2.putText(side, "real", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(side, "reconstructed twin", (652, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imwrite(str(out / f"twin_view_{i + 1:02d}.png"), side)
    overview = mujoco.Renderer(twin.model, 720, 1280)
    free = mujoco.MjvCamera()
    free.type = mujoco.mjtCamera.mjCAMERA_FREE
    free.lookat = np.array([*rec_xy(rec, twin), 0.4 + 0.27])
    free.distance, free.elevation = 1.1, -12
    for k, az in enumerate((20, 110, 200, 290)):
        free.azimuth = az
        twin.set_q(images[shown[0]][1])
        mujoco.mj_forward(twin.model, twin.data)
        overview.update_scene(twin.data, camera=free)
        cv2.imwrite(str(out / f"twin_overview_{k}.png"), cv2.cvtColor(overview.render(), cv2.COLOR_RGB2BGR))
    write_report(out, state, rec)
    print(json.dumps(rec.metrics, indent=1, default=float))
    print(f"\nresults in {out}")


def rec_xy(rec, twin):
    return (rec.tower_center[0] + twin.config.scene.robot_base_position[0], rec.tower_center[1] + twin.config.scene.robot_base_position[1])


def write_report(out: Path, state: dict, rec) -> None:
    m = rec.metrics
    lines = [f"# Tower reconstruction", "",
             f"Tower yaw {state['tower']['yaw_deg']:.2f} deg, centre ({1000 * rec.tower_center[0]:.1f}, {1000 * rec.tower_center[1]:.1f}) mm in the robot base frame.",
             f"{len(rec.blocks)}/54 blocks reconstructed; missing: {rec.missing or 'none'}.", "", "## Self-consistency (no ground truth needed)", ""]
    pair = m.get("marker_pair_distance_error_mm")
    if pair:
        lines.append(f"* distance between a block's two sticker centres minus 152 mm: mean {pair['mean']:+.2f} mm, std {pair['std']:.2f} mm, max {pair['max_abs']:.2f} mm ({pair['n']} blocks)")
    lines += [f"* reprojection error per block (px): median {m['reprojection_rms_px']['median']:.2f}, max {m['reprojection_rms_px']['max']:.2f}",
              f"* height residual to the 30 mm layer lattice: {m['height_residual_mm']:.2f} mm rms; max tilt {m['tilt_deg']['max']:.2f} deg",
              f"* neighbour gap inside layers: {m.get('neighbour_gap_mm')}",
              f"* layer parity agreement (alternating directions): {m['parity_agreement']:.2f}"]
    sh = m.get("split_half_repeatability")
    if sh and sh["xy_median_mm"] is not None:
        lines.append(f"* repeatability, two disjoint halves of the views: median {sh['xy_median_mm']:.2f} mm, 90th percentile {sh['xy_p90_mm']:.2f} mm, "
                     f"yaw median {sh['yaw_median_deg']:.2f} deg ({sh['blocks']} blocks); blocks differing by more than 5 mm: {sh['over_5mm'] or 'none'}")
    lines.append(f"* block confidence (high: both stickers, >= 4 observations; low: one observation): {m['block_confidence']}")
    if "sticker_size_mm" in m:
        lines.append(f"* printed sticker size from the fit: {m['sticker_size_mm']:.2f} mm (assumed {20.0:.1f} mm, scale {m['sticker_size_scale']:.3f}); block length {m['block_length_mm']:.2f} mm")
    he = m.get("hand_eye_correction")
    if he:
        lines.append(f"* hand-eye correction found by the joint fit: {np.round(he['translation_mm'], 2).tolist()} mm, {he['rotation_deg']:.2f} deg")
    moved = m.get("moved_during_scan")
    if moved:
        lines += ["", "## Blocks that moved during the scan", "",
                  "Their observations from earlier views disagreed with later ones (a block was bumped or false detections); "
                  "each is reconstructed from its latest consistent views only:", ""]
        for n, info in moved.items():
            lines.append(f"* sticker block {n} (ids {2 * int(n)}, {2 * int(n) + 1}): fits from view {info['first_consistent_view'] + 1} on "
                         f"({info['rms_before_px']:.0f} -> {info['rms_after_px']:.1f} px rms), ignored views {[v + 1 for v in info['dropped_views']]}")
    lines += [f"* layer height from the fit: {m['layer_height_mm']:.2f} mm; lattice offset from the table: {m['lattice_offset_from_table_mm']:+.2f} mm"]
    pp = m.get("physical_projection")
    if pp:
        lines.append(f"* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median {pp['z_shift_mm']['median']:.2f} / max {pp['z_shift_mm']['max']:.2f} mm, "
                     f"{pp['xy_shift_mm']['blocks_moved']} blocks pushed apart by up to {pp['xy_shift_mm']['max']:.2f} mm")
    tf = m.get("twin_fidelity")
    if tf:
        lines.append(f"* twin fidelity: of {tf['real_detections']} real marker detections (all views) the twin shows the same ID in the same place for "
                     f"{100 * tf['fraction_correct']:.1f} % (wrong ID there: {tf['wrong_id_there']}, not found: {tf['not_found_in_twin']}), median centre shift {tf['median_centre_shift_px']:.1f} px")
    st = m["settle_test"]
    lines += ["", "## Physical check", "",
              f"MuJoCo, {st['seconds']} s under gravity: max block drift {st['max_drift_mm']:.2f} mm, max rotation {st['max_rotation_deg']:.2f} deg "
              f"-> {'stable' if st['stable'] else 'NOT stable (worst: ' + st['worst_block'] + ')'}."]
    (out / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
