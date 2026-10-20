"""OMPL RRTConnect for the FR3 in the survey world (MuJoCo collision queries as the validity checker).

``plan_path_ompl`` has the same call signature as ``survey.plan_path`` so it can be passed to
``survey.order_tour(..., planner=plan_path_ompl)``. Requires the ``ompl`` wheel (``pip install ompl``).
"""

from __future__ import annotations

import numpy as np

from .survey import SurveyWorld

_SEEDED = False


def plan_path_ompl(world: SurveyWorld, start: np.ndarray, goal: np.ndarray, *, timeout: float = 5.0,
                   seed: int = 0, step: float = 0.3, check_resolution: float = 0.02, tree: list | None = None,
                   stats: dict | None = None) -> list[np.ndarray] | None:
    """RRTConnect from ``start`` to ``goal`` (both must be collision free); waypoints incl. both ends.

    If a list is passed as ``tree`` it is filled with the search tree's edges as ``(q_from, q_to)`` pairs (for drawing the
    search); ``stats`` receives ``nodes``, ``edges``, ``solve_s`` and the path length in joint space.

    ``step`` is RRTConnect's maximum extension [rad]; every motion is validated at ``check_resolution`` rad
    of the largest joint, the same resolution the executor re-checks. The path is shortened by OMPL and
    re-verified with ``world.segment_free`` before it is returned (None if planning times out).
    """
    from ompl import base as ob
    from ompl import geometric as og
    from ompl import util as ou

    ou.setLogLevel(ou.LOG_WARN)
    global _SEEDED
    if not _SEEDED:  # OMPL's generator can only be seeded before first use; later seeds are ignored with an error
        ou.RNG.setSeed(int(seed) % (2 ** 31))
        _SEEDED = True

    margin = world.config.planning.joint_margin
    lo, hi = world.lo + margin, world.hi - margin
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    if np.any(start < world.lo) or np.any(start > world.hi):
        raise ValueError("start is outside the joint limits")

    space = ob.RealVectorStateSpace(7)
    bounds = ob.RealVectorBounds(7)
    for i in range(7):
        # The start may sit inside the safety margin (the real arm does); never shrink the box past it.
        bounds.setLow(i, float(min(lo[i], start[i], goal[i])))
        bounds.setHigh(i, float(max(hi[i], start[i], goal[i])))
    space.setBounds(bounds)
    info = ob.SpaceInformation(space)

    def valid(state) -> bool:
        return not world.collisions(np.array([state[i] for i in range(7)]))

    info.setStateValidityChecker(valid)
    extent = float(space.getMaximumExtent())
    info.setStateValidityCheckingResolution(check_resolution / extent)
    info.setup()

    problem = ob.ProblemDefinition(info)
    s, g = space.allocState(), space.allocState()
    for i in range(7):
        s[i], g[i] = float(start[i]), float(goal[i])
    problem.setStartAndGoalStates(s, g)
    planner = og.RRTConnect(info)
    planner.setRange(step)
    planner.setProblemDefinition(problem)
    planner.setup()
    import time as _time

    t0 = _time.perf_counter()
    solved = planner.solve(float(timeout))
    if tree is not None or stats is not None:
        data = ob.PlannerData(info)
        planner.getPlannerData(data)
        nodes = data.numVertices()
        if tree is not None:
            qs = [np.array([data.getVertex(i).getState()[k] for k in range(7)]) for i in range(nodes)]
            for i in range(nodes):
                for j in data.getEdges(i):
                    tree.append((qs[i], qs[j]))
        if stats is not None:
            stats.update(nodes=nodes, edges=data.numEdges(), solve_s=_time.perf_counter() - t0)
    if not solved:
        return None
    path = problem.getSolutionPath()
    simplifier = og.PathSimplifier(info)
    simplifier.simplifyMax(path)
    waypoints = [np.array([path.getState(k)[i] for i in range(7)]) for k in range(path.getStateCount())]
    waypoints[0], waypoints[-1] = start, goal
    if not all(world.segment_free(a, b, step=check_resolution) for a, b in zip(waypoints, waypoints[1:])):
        return None
    if stats is not None:
        stats["path_rad"] = float(sum(np.max(np.abs(b - a)) for a, b in zip(waypoints, waypoints[1:])))
        stats["waypoints"] = len(waypoints)
    return waypoints
