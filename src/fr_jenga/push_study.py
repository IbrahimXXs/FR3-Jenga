"""End-to-end push study: pick the tower placement, test every push, report it all visually."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Any, Callable

import cv2

from . import push_report as rep
from . import pushability
from .placement import Placement, key, score, sweep
from .push_render import render_push
from .pushability import PushStudyConfig, with_tower
from .config import SceneConfig
from .survey import SurveyConfig, real_tower_scene

# name -> (block-block/table friction, extra SceneConfig settings)
SCENARIOS = {
    "nominal (mu 0.4, arm 450 N/m)": (0.4, {}),
    "low friction (mu 0.2, arm 450 N/m)": (0.2, {}),
    "stiff arm and friction (mu 0.4, arm 2000 N/m, impratio 100)": (
        0.4, dict(arm_axial_stiffness=2000.0, arm_transverse_stiffness=2000.0, arm_translation_damping=90.0, contact_impratio=100.0)),
}


def with_friction(scene: SceneConfig, mu: float) -> SceneConfig:
    """Scale every contact pair: block-block and block-table at ``mu``, tool at 0.75 mu (nominal 0.4 / 0.3)."""
    torsion, rolling = scene.block_block_friction[1:]
    return replace(scene, block_block_friction=(mu, torsion, rolling), block_table_friction=(mu, torsion, rolling),
                   block_tool_friction=(0.75 * mu, *scene.block_tool_friction[1:]))


def search_placements(scene: SceneConfig, survey: SurveyConfig, output: Path, *, workers: int = 0,
                      progress: Callable[[str], None] = print) -> tuple[list[dict], list[dict], dict]:
    """Coarse distance x yaw sweep on the robot's axis, then lateral/yaw refinement around the best three."""
    study = PushStudyConfig(extra_ik_seeds=0)
    coarse = [(d, 0.0, float(y)) for d in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75) for y in (0, 15, 30, 45, 60, 75)]
    first = sweep(scene, coarse, study, survey, output / "coarse.jsonl", workers=workers, progress=progress)
    top = sorted(first, key=lambda r: -r["score"])[:3]
    fine: list[Placement] = []
    for record in top:
        p = record["placement"]
        for lateral in (-0.2, -0.1, 0.1, 0.2):
            fine.append((p["distance"], lateral, p["yaw_deg"]))
        for dyaw in (-7.5, 7.5):
            fine.append((p["distance"], 0.0, (p["yaw_deg"] + dyaw) % 90))
    second = sweep(scene, fine, study, survey, output / "fine.jsonl", workers=workers, progress=progress)
    best = max(first + second, key=lambda r: r["score"])
    return first, second, best


def run_final(scene: SceneConfig, placement: Placement, study: PushStudyConfig, output: Path, *,
              workers: int = 0, coarse: list[dict] | None = None, fine: list[dict] | None = None,
              best: dict | None = None, progress: Callable[[str], None] = print) -> dict[str, Any]:
    """Full kinematic study (extra IK seeds) and physical pushes of every feasible push at two friction levels."""
    output.mkdir(parents=True, exist_ok=True)
    placed = with_tower(scene, distance=placement[0], lateral=placement[1], yaw_deg=placement[2])
    if (output / "kinematic.json").exists():
        progress("Reusing kinematic.json")
        kinematic = json.loads((output / "kinematic.json").read_text())
    else:
        progress("Kinematic check of all 108 pushes...")
        kinematic = pushability.evaluate(placed, study, workers=workers)
        (output / "kinematic.json").write_text(json.dumps(kinematic, indent=1))
    feasible = [(r["block"], r["side"]) for r in kinematic if r["feasible"]]
    progress(f"{len(feasible)} pushes are kinematically feasible; running them physically...")
    physical: dict[str, dict[str, dict[str, Any]]] = {}
    if (output / "physical.json").exists():
        physical = json.loads((output / "physical.json").read_text())
        progress("Reusing physical.json")
    for name, (mu, extra) in SCENARIOS.items():
        if name in physical:
            continue
        rows = pushability.evaluate(replace(with_friction(placed, mu), **extra), study, feasible, mode="physical", workers=workers)
        physical[name] = {f"{r['block']}:{r['side']}": r for r in rows}
        (output / "physical.json").write_text(json.dumps(physical, indent=1))
        done = sum(bool(r.get("success")) for r in rows)
        progress(f"  {name}: {done}/{len(rows)} pushes removed the block")
    (output / "physical.json").write_text(json.dumps(physical, indent=1))
    rep.write_csv(output / "pushes.csv", kinematic, physical)

    sections: list[tuple[str, str, str | None]] = []
    placement_text = f"tower centre {placement[0]:.2f} m in front of the robot base, {placement[1]:+.2f} m lateral, yaw {placement[2]:g} deg"
    sections.append(("Recommended layout", "", rep.layout_figure(placed, placement, kinematic, output / "layout.png")))
    if coarse:
        image = rep.placement_heatmaps(coarse, best or max(coarse, key=lambda r: r["score"]), output / "placement_sweep.png")
        sections.append(("Where to put the tower", "<p>Every placement was scored on three things: how many of the 54 blocks the "
                         "arm can push fully out from at least one end, how many of the 108 end-face pushes are feasible, and how many "
                         "of the 108 ArUco markers the wrist camera can read. The best placement is boxed in red.</p>", image))
    if fine:
        sections.append(("Refinement around the best three", "<p>Lateral offset and yaw refinement of the three best coarse placements.</p>",
                         rep.refinement_figure(fine, best or max(fine, key=lambda r: r["score"]), output / "placement_refinement.png")))
    map_title = f"Push outcomes for every block and end face - {placement_text}"
    sections.append(("Which blocks, from which side", "<p>Each cell is one block; the left half is the push from its negative end and the right "
                     "half from its positive end (sides named in the tower frame: even layers lie along x, odd layers along y).</p>",
                     rep.outcome_map(kinematic, physical, output / "push_outcomes.png", map_title)))
    sections.append(("Manipulability", "<p>Worst case along the whole stroke. Yoshikawa w is the volume of the 6-D velocity ellipsoid at the tool; "
                     "the push force is the largest force along the stroke direction the arm can produce before a joint torque limit "
                     "(gravity included) - compare it with the friction force needed.</p>", rep.manipulability_map(kinematic, output / "manipulability.png")))
    sections.append(("Distributions", "", rep.distribution_figure(kinematic, output / "distributions.png")))

    examples = _examples(kinematic, physical)
    gallery = []
    for label, row in examples:
        image = render_push(placed, row, study)
        cv2.imwrite(str(output / f"example_{row['block']}_{row['side']}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        ok, buffer = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        import base64
        gallery.append(f"<h3>{label}: {row['block']} pushed from {row['side']} "
                       f"(manipulability {row['yoshikawa_min']:.3f}, max push force {row['max_push_force_N']:.0f} N)</h3>"
                       f"<img src='data:image/png;base64,{base64.b64encode(buffer).decode()}'>")
    sections.append(("Arm at the start and the end of a push", "".join(gallery), None))
    sections.append(("Per-block result", rep.success_table(kinematic, physical), None))
    summary = dict(placement=dict(distance=placement[0], lateral=placement[1], yaw_deg=placement[2]),
                   kinematic=pushability.summarize(kinematic),
                   physical={name: dict(removed=sum(bool(r.get("success")) for r in rows.values()), tried=len(rows),
                                        blocks=len({k.split(":")[0] for k, r in rows.items() if r.get("success")}))
                             for name, rows in physical.items()})
    (output / "summary.json").write_text(json.dumps(summary, indent=1))
    rep.html_report(output / "report.html", "FR3 push reachability and tower placement", [
        ("Summary", _summary_html(summary, placed, study, placement_text), None), *sections])
    return summary


def _examples(kinematic: list[dict], physical: dict) -> list[tuple[str, dict]]:
    feasible = [r for r in kinematic if r["feasible"]]
    if not feasible:
        return []
    picks = [("Best manipulability", max(feasible, key=lambda r: r["yoshikawa_min"])),
             ("Worst manipulability", min(feasible, key=lambda r: r["yoshikawa_min"])),
             ("Lowest layer reachable", min(feasible, key=lambda r: (r["layer"], -r["yoshikawa_min"]))),
             ("Highest layer reachable", max(feasible, key=lambda r: (r["layer"], r["yoshikawa_min"])))]
    names = list(physical)
    if names:
        succeeded = [r for r in feasible if physical[names[0]].get(f"{r['block']}:{r['side']}", {}).get("success")]
        if succeeded:
            picks.append(("A successful push (nominal friction)", max(succeeded, key=lambda r: r["force_margin"] and -r["layer"])))
    seen, out = set(), []
    for label, row in picks:
        if (row["block"], row["side"]) not in seen:
            seen.add((row["block"], row["side"]))
            out.append((label, row))
    return out


def _summary_html(summary: dict, scene: SceneConfig, study: PushStudyConfig, placement_text: str) -> str:
    k = summary["kinematic"]
    lines = [f"<p><b>Best placement:</b> {placement_text}.</p>",
             f"<p>Kinematically, {k['feasible_pushes']}/108 end-face pushes ({k['blocks_pushable']}/54 blocks) can be pushed all the way "
             f"out without arm or tool collisions; {k['both_sides']} blocks can be pushed from either end. Median ratio of the arm's "
             f"torque-limited push force to the friction force needed: {k['median_force_margin']:.1f}x (worst {k['min_force_margin']:.1f}x).</p>",
             "<table><tr><th>friction scenario</th><th>pushes that removed the block</th><th>blocks removable</th></tr>"]
    for name, p in summary["physical"].items():
        lines.append(f"<tr><td>{html_escape(name)}</td><td>{p['removed']} of {p['tried']} tried</td><td>{p['blocks']}/54</td></tr>")
    lines.append("</table>")
    lines.append(f"<p>Tool: horizontal shaft {scene.pusher_shaft_length * 1000:.0f} mm long (radius {scene.pusher_radius * 1000:.1f} mm) on a 100 mm drop "
                 f"fixture; push speed {study.speed * 1000:.0f} mm/s, force limit {study.force_limit:.0f} N, stroke = full removal distance + "
                 f"{study.travel_margin * 1000:.0f} mm. A push counts as a success only if the target clears the tower without any other block "
                 "moving more than 25 mm, tilting over 25 degrees or falling, and the arm withdraws. Contact parameters are nominal and not "
                 "calibrated to your blocks.</p>")
    return "".join(lines)


def html_escape(text: str) -> str:
    import html
    return html.escape(text)
