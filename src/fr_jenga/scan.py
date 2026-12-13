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
    world.set_tower_collidable(tower_present)
    if tower_present and world.collisions(q_start):
        world.set_tower_collidable(True)
        raise RuntimeError(f"the current pose collides with the tower: {world.collisions(q_start)[:3]}")
    # (2026-11-14) the first leg had one OMPL try to the nearest view only: after marker 97's no-go, from above the socket, three scan attempts
    # failed on it and the loop stopped ("no scan") with the tower intact. Now the six nearest views, four seeds each; the first one reached
    # starts the tour
    first, leg0 = None, None
    for i in sorted(chosen, key=lambda i: float(np.max(np.abs(views[i].q - q_start))))[:6]:
        if np.max(np.abs(q_start - views[i].q)) <= 1e-6:
            first, leg0 = i, [q_start]
            break
        for seed in range(1, 5):
            leg0 = plan_path_ompl(world, q_start, views[i].q, timeout=10, seed=seed)
            if leg0 is not None:
                break
        if leg0 is not None:
            first = i
            break
        print(f"  no path from the current pose to viewpoint {i}: trying the next nearest", flush=True)
    world.set_tower_collidable(True)
    if leg0 is None:
        raise RuntimeError("no collision-free path from the current pose to the first viewpoint")
    order, tour_legs = order_tour(world, views, chosen, start=views[first].q, planner=plan_path_ompl)
    if views_limit:
        order, tour_legs = order[:views_limit], tour_legs[:views_limit]
    legs = [Leg("start -> view 1", leg0, tower_present, 0)]
    here = views[first].q
    kept = []
    for n, (i, leg) in enumerate(zip(order, tour_legs)):
        waypoints = [np.array(w) for w in leg["waypoints"]] if leg["route"] != "blocked" else None
        if n and (waypoints is None or np.max(np.abs(here - views[order[n - 1]].q)) > 1e-9):
            # the leg was planned from the previous view; re-plan from where the tour really is (a view was skipped) or when it was blocked
            path = None
            for seed in range(5):
                path = plan_path_ompl(world, here, views[i].q, timeout=10, seed=40 + seed)
                if path is not None:
                    break
            waypoints = None if path is None else [np.asarray(w) for w in path[1:-1]]
        if waypoints is None:
            # (2026-11-13) with the self-clearance rule a leg can be blocked: skip that one viewpoint (every marker is seen ~3 times)
            print(f"  viewpoint {n + 1}: no path to it, skipped", flush=True)
            continue
        if kept:
            legs.append(Leg(f"view {len(kept)} -> view {len(kept) + 1}", [here, *waypoints, views[i].q], True, len(kept)))
        else:
            legs[0] = Leg("start -> view 1", plan_path_ompl(world, q_start, views[i].q, seed=1) if i != first else leg0, tower_present, 0)
        kept.append(i)
        here = views[i].q
    order = kept
    if return_start:
        world.set_tower_collidable(tower_present)
        back = plan_path_ompl(world, here, q_start, seed=2)
        world.set_tower_collidable(True)
        if back is None:
            raise RuntimeError("no path back to the start pose")
        legs.append(Leg("last view -> start", back, tower_present, None))
    return Tour(views, order, legs, summary)
