"""Plan a collision-free tour of survey viewpoints from a start pose (shared by the dual-run scripts)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .planner import plan_path_ompl
from .survey import (SurveyConfig, SurveyWorld, Viewpoint, evaluate_candidates, order_tour, select_viewpoints,
                     summarize)


@dataclass
class Leg:
    label: str
    path: list[np.ndarray]
    tower_checked: bool  # False only for a first/return leg planned while the physical tower is absent
    view: int | None  # index into Tour.order of the viewpoint this leg ends at, None for the return leg


@dataclass
class Tour:
    views: list[Viewpoint]  # all reachable candidate viewpoints
    order: list[int]  # chosen viewpoints in visiting order (indices into views)
    legs: list[Leg]
    summary: dict[str, Any]


def plan_tour(world: SurveyWorld, config: SurveyConfig, q_start: np.ndarray, *, tower_present: bool,
              views_limit: int = 0, return_start: bool = False) -> Tour:
    """Viewpoints covering every marker, ordered from ``q_start``; every leg is OMPL-planned and collision checked.

    The first and the return leg are checked against the tower only if ``tower_present`` (otherwise the virtual
    tower is ignored there, because the arm may rest inside it). Raises RuntimeError if a leg is blocked.
    """
    views = [v for v in evaluate_candidates(world, world.candidates(), config.planning.workers) if v]
    chosen = select_viewpoints(world, views)
    summary = summarize(world, views, chosen)
    first = min(chosen, key=lambda i: float(np.max(np.abs(views[i].q - q_start))))
    order, tour_legs = order_tour(world, views, chosen, start=views[first].q, planner=plan_path_ompl)
    if views_limit:
        order, tour_legs = order[:views_limit], tour_legs[:views_limit]

    world.set_tower_collidable(tower_present)
    if tower_present and world.collisions(q_start):
        raise RuntimeError(f"the current pose collides with the tower: {world.collisions(q_start)[:3]}")
    leg0 = plan_path_ompl(world, q_start, views[first].q, seed=1) if np.max(np.abs(q_start - views[first].q)) > 1e-6 else [q_start]
    world.set_tower_collidable(True)
    if leg0 is None:
        raise RuntimeError("no collision-free path from the current pose to the first viewpoint")
    legs = [Leg("start -> view 1", leg0, tower_present, 0)]
    here = views[first].q
    for n, (i, leg) in enumerate(zip(order, tour_legs)):
        if leg["route"] == "blocked":
            raise RuntimeError(f"the leg to viewpoint {n + 1} is blocked")
        if n:
            legs.append(Leg(f"view {n} -> view {n + 1}", [here, *[np.array(w) for w in leg["waypoints"]], views[i].q], True, n))
        here = views[i].q
    if return_start:
        world.set_tower_collidable(tower_present)
        back = plan_path_ompl(world, here, q_start, seed=2)
        world.set_tower_collidable(True)
        if back is None:
            raise RuntimeError("no path back to the start pose")
        legs.append(Leg("last view -> start", back, tower_present, None))
    return Tour(views, order, legs, summary)
