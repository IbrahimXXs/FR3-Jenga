"""Where should the tower stand relative to the FR3?  Sweep placements, score pushes and camera views.

A placement is ``(distance, lateral, yaw)``: the tower centre ``distance`` in front of and ``lateral``
to the left of the (fixed) robot base, rotated ``yaw`` degrees about its own axis.  Each one is scored by

* ``blocks_pushable`` / ``feasible_pushes``: how many of the 54 blocks (108 end-face pushes) the arm can push
  all the way out without a collision (see :mod:`fr_jenga.pushability`), and
* ``markers_readable``: how many of the 108 ArUco markers the wrist camera can read (see :mod:`fr_jenga.survey`).
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Callable

from . import pushability
from .config import SceneConfig
from .pushability import PushStudyConfig, with_tower
from .survey import SurveyConfig, SurveyWorld, evaluate_candidates, select_viewpoints, summarize as survey_summary

Placement = tuple[float, float, float]  # distance m, lateral m, yaw deg


def key(placement: Placement) -> str:
    return "d{:.3f}_l{:+.3f}_y{:.1f}".format(*placement)


def evaluate_placement(scene: SceneConfig, placement: Placement, study: PushStudyConfig, survey: SurveyConfig,
                       texture_dir: Path, workers: int = 0, camera: bool = True) -> dict[str, Any]:
    distance, lateral, yaw = placement
    placed = with_tower(scene, distance=distance, lateral=lateral, yaw_deg=yaw)
    rows = pushability.evaluate(placed, study, workers=workers)
    summary = pushability.summarize(rows)
    compact = [{k: v for k, v in r.items() if k not in ("q_start", "q_end", "detail")} for r in rows]
    result: dict[str, Any] = dict(placement=dict(distance=distance, lateral=lateral, yaw_deg=yaw), push=summary, pushes=compact)
    if camera:
        world = SurveyWorld(replace(survey, scene=with_tower(survey.scene, distance=distance, lateral=lateral, yaw_deg=yaw)),
                            texture_dir)
        found = [v for v in evaluate_candidates(world, world.candidates(), workers) if v]
        chosen = select_viewpoints(world, found)
        camera_summary = survey_summary(world, found, chosen)
        camera_summary.pop("unreachable_markers", None)
        result["camera"] = camera_summary
    return result


def score(result: dict[str, Any]) -> float:
    """Mean of three coverage fractions: blocks pushable, pushes feasible, markers readable."""
    push, camera = result["push"], result.get("camera")
    parts = [push["blocks_pushable"] / push["blocks_total"], push["feasible_pushes"] / push["pushes"]]
    if camera:
        parts.append(camera["markers_readable_from_some_reachable_pose"] / camera["markers"])
    return sum(parts) / len(parts)


def sweep(scene: SceneConfig, placements: list[Placement], study: PushStudyConfig, survey: SurveyConfig,
          output: Path, *, workers: int = 0, camera: bool = True, progress: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """Evaluate placements, appending one JSON line each; already-recorded ones are skipped (resume)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if output.exists():
        for line in output.read_text().splitlines():
            record = json.loads(line)
            done[key(tuple(record["placement"].values()))] = record
    texture_dir = output.parent / "textures"
    results = []
    for placement in placements:
        name = key(placement)
        if name not in done:
            record = evaluate_placement(scene, placement, study, survey, texture_dir, workers, camera)
            record["score"] = score(record)
            with output.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            done[name] = record
            p, c = record["push"], record.get("camera", {})
            progress(f"d={placement[0]:.2f} l={placement[1]:+.2f} yaw={placement[2]:4.0f}: blocks {p['blocks_pushable']:2d}/54, "
                     f"pushes {p['feasible_pushes']:3d}/108, markers {c.get('markers_readable_from_some_reachable_pose', '-')}/108, "
                     f"score {record['score']:.3f}")
        results.append(done[name])
    return results
