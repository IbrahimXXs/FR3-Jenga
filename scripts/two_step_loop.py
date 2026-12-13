"""The two-step extraction loop on the real tower (operator's approach, 2026-11-12):

    python scripts/two_step_loop.py --session ts1                 # full scan first, then extract and stack until the tower falls or Stop
    python scripts/two_step_loop.py --session ts1 --state STATE   # start from this scan instead (it must be fresh)

Round: [scan + reconstruct] -> which candidate blocks the robot can do at all (40 % push line + clean far-side grasp and full pull; layers
3 .. two below the top) -> imagine each one in the twin (franka/23_two_step.py's sequence: push 40 %, pull, stack on top) under the belief's
particles -> the lowest-risk block that passes the go rule -> the robot probes it 10 mm, holding the tool -> belief update -> imagine it
again -> go: push to 40 %, tool back, look at the tower top, grasp the far end, pull, stack, confirm / no go: tool back -> full rescan.
A block whose forecast collapses the tower is never taken: if nothing passes, the run stops and says why (2026-11-12: a fallback that
took the lowest-risk block anyway pulled a block forecast to collapse the tower with certainty).
The dashboard (scripts/jenga_live.py) reads <session>/status.json, run.log and log.jsonl.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import extract_loop as EL  # noqa: E402  (log, record, status, scans, robot processes, belief, replay)
from fr_jenga import extraction as X  # noqa: E402

BASE_MODEL = ROOT / "results" / "calibration" / "base_model" / "belief.json"  # (operator, 2026-11-18) the fixed model every session starts from
LIVE_MODEL = ROOT / "results" / "calibration" / "live_model" / "belief.json"  # the living model (see main); the original fit is EL.FIT
NO_GO_FILE = LIVE_MODEL.parent / "no_go.json"  # no-go markers of this tower build, across sessions
from fr_jenga import twostep as T  # noqa: E402

PY = sys.executable


def _imagine2(a):
    state, marker, particle = a[:3]
    try:
        r = T.imagine_two_step(state, marker, particle, EL.BASE, place_options=bool(a[3]) if len(a) > 3 else False)
        r.pop("poses", None)
        return r
    except Exception as exc:  # noqa: BLE001
        print(f"  imagination failed for marker {marker}: {type(exc).__name__}: {exc}", flush=True)
        return None


def _place_task(a):
    state, block, particle = a[:3]
    try:
        return T.imagine_place(state, block, particle, EL.BASE, only_slots=a[3] if len(a) > 3 else None)
    except Exception as exc:  # noqa: BLE001
        print(f"  placing forecast failed: {type(exc).__name__}: {exc}", flush=True)
        return None


def start_placement(pool, state, block, belief, k, rng):
    """The placement twin started in the background on ``pool`` (one task per particle and free slot): (AsyncResult, weights)."""
    idx = belief.pick(k, rng)
    others = [b for n, b in state["blocks"].items() if int(n) != int(block)]
    top = max(b["layer"] for b in others)
    have = {b["slot"] for b in others if b["layer"] == top}
    free = [1] if len(have) >= 3 else [sl for sl in (1, 0, 2) if sl not in have]
    tasks = [(state, block, belief.particles[i], [sl]) for i in idx for sl in free]
    return pool.map_async(_place_task, tasks, chunksize=1), np.repeat(belief.weights[idx], len(free))


def finish_placement(started):
    """The placement twin's choice from start_placement (waits for it); sets FR_JENGA_PLACE for every robot run after it."""
    res, weights = started
    pc = T.summarize_place(res.get(), weights)
    if pc is None:
        os.environ.pop("FR_JENGA_PLACE", None)
        return None
    os.environ["FR_JENGA_PLACE"] = json.dumps(dict(layer=int(pc["layer"]), slot=int(pc["slot"]), gap_mm=float(pc["gap_mm"]), push_mm=float(pc["push_mm"])))
    return pc


def plan_placement(pool, state, block, belief, k, rng):
    """(operator, 2026-11-17: "it should get the best motion and placement from the simulation") Once per round, before the robot moves:
    the twin sets the block down on each free slot on top, at 0/8/11/15 mm from a single neighbour, slid onto it and 0-12 mm on (the row
    pushed), each also 4 mm off in both directions (the robot's aim); the best worst-case set-down over ``k`` particles. Every robot run
    started after this gets it (environment FR_JENGA_PLACE); the robot follows it where its own look of the top agrees."""
    idx = belief.pick(k, rng)
    # (2026-12-13: 86 s with two free slots) one process per (particle, free slot); the twin merges them by (slot, gap, push), same choice
    others = [b for n, b in state["blocks"].items() if int(n) != int(block)]
    top = max(b["layer"] for b in others)
    have = {b["slot"] for b in others if b["layer"] == top}
    free = [1] if len(have) >= 3 else [sl for sl in (1, 0, 2) if sl not in have]
    tasks = [(state, block, belief.particles[i], [sl]) for i in idx for sl in free]
    out = pool.map(_place_task, tasks, chunksize=1)
    weights = np.repeat(belief.weights[idx], len(free))
    pc = T.summarize_place(out, weights)
    if pc is None:
        os.environ.pop("FR_JENGA_PLACE", None)
        return None
    os.environ["FR_JENGA_PLACE"] = json.dumps(dict(layer=int(pc["layer"]), slot=int(pc["slot"]), gap_mm=float(pc["gap_mm"]), push_mm=float(pc["push_mm"])))
    return pc


def imagine(pool, state, markers, belief, k, rng, top=5, place_options=False):
    """Every block under the belief's most likely particle first (a screen), then the ``top`` best of them under ``k`` particles; only those
    can be chosen (2026-11-13: 42 blocks x 4 particles took 6.5 minutes before every round; screen + top five takes about 3)."""
    def run(ms, idx):
        out = pool.map(_imagine2, [(state, m, belief.particles[i], place_options) for m in ms for i in idx], chunksize=1)
        return {m: T.summarize_two_step(out[j * len(idx):(j + 1) * len(idx)], belief.weights[idx]) for j, m in enumerate(ms)}

    if len(markers) <= top:
        return run(markers, belief.pick(k, rng))
    screen = run(markers, np.array([int(np.argmax(belief.weights))]))
    best = sorted((m for m in screen if screen[m].get("valid")), key=lambda m: screen[m]["risk"])[:top]
    table = {m: dict(screen[m], valid=False, screened_out=True) for m in screen if m not in best}
    table.update(run(best, belief.pick(k, rng)))
    return table


STATE_CACHE: dict = {}


def reach(state_path, markers, procs=16, staged=True):
    """{marker: (ok, why)} from franka/23_two_step.py --reach, the markers split over ``procs`` processes. Cached per scan and planner code
    version (2026-11-13: every restart on an unchanged tower re-ran it for 90 s)."""
    code = max((ROOT / p).stat().st_mtime for p in ("franka/23_two_step.py", "franka/21_calibrate.py", "src/fr_jenga/survey.py",
                                                    "scripts/plan_tool_pick.py", "src/fr_jenga/toolgrasp.py",
                                                    "configs/survey-real.json"))  # (2026-11-14) the wall is in the config
    key = f"{Path(state_path).name}|{code:.0f}|side{int(SIDE_GRIP)}|fingers{int(FINGER_PUSH)}"
    cache_file = EL.SESSION / "reach_cache.json"
    try:
        cache = json.loads(cache_file.read_text())
    except (OSError, ValueError):
        cache = {}
    known = cache.get(key, {})
    STATE_CACHE.clear()
    STATE_CACHE.update(json.loads(Path(state_path).read_text()))
    if all(str(m) in known for m in markers):
        EL.log(f"  reach: the same scan and planner were checked already: using that result")
        return {m: tuple(known[str(m)]) for m in markers}
    # (2026-11-14) staged: the 26-minute check of every face with both grasps would come after every scan. First the end facing the robot (the
    # side grasp only where the usual one has no push line, inside 23_two_step --reach), then the back end of the blocks whose front failed
    todo = [m for m in markers if str(m) not in known]
    by_block = {}
    for m in todo:
        by_block.setdefault(m // 2, []).append(m)
    fronts, backs = [], []
    if not staged:  # (2026-12-13, layer-first: 6 faces) every face at once, one process each: the slowest single face, not two stages
        by_block = {}
        fronts = list(todo)
    for blk, ms in by_block.items():
        b = STATE_CACHE.get("blocks", {}).get(str(blk))
        f = X.front_marker(b) if b is not None else None
        if f in ms and len(ms) > 1:
            fronts.append(f)
            backs.extend(m for m in ms if m != f)
        else:
            fronts.extend(ms)
    out = _reach(state_path, fronts, procs) if fronts else {}
    retry = [m for m in backs if not out.get(m ^ 1, (False,))[0]]
    if retry:
        out.update(_reach(state_path, retry, procs))
    for m in backs:
        out.setdefault(m, (False, "not checked: the other end is reachable"))
    merged = {**known, **{str(m): list(v) for m, v in out.items()}}
    cache = {key: merged}  # only the newest key is kept
    cache_file.write_text(json.dumps(cache))
    # (2026-11-14 15:05) all asked markers, the cached ones too: returning only the newly checked ones made the round see 1 of 68
    return {m: tuple(merged[str(m)]) for m in markers if str(m) in merged}


def reach_thorough(state_path, markers):
    """(2026-11-18, marker 19: its free path to the push start was found on the 10th 20 s try; the reach check gives 2 x 4 s) the operator's
    block whose ends both failed the fast check: checked again with the long free-path search (one process per end)."""
    ps = [subprocess.Popen([PY, "franka/23_two_step.py", "--dry-run", "--state", str(state_path), "--reach", str(m), "--reach-side", "--reach-thorough"],
                           cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for m in markers]
    out = {}
    for p in ps:
        for line in p.communicate()[0].splitlines():
            m = re.match(r"REACH (\d+) (yes|no) (.*)", line)
            if m:
                out[int(m.group(1))] = (m.group(2) == "yes", m.group(3))
    return out


def reach_first_go(state_path, markers, judge, passes, log):
    """(operator, 2026-12-13: "the moment we have a reachable go, we directly use it instead of trying multiple others") every face of the
    drawn layer checked at once, one process each; each face that comes back reachable is judged at once (``judge(marker)`` -> forecast
    row or None); the first that passes ends the search and the other checks are stopped. Returns ({marker: (ok, why)}, chosen marker,
    {marker: forecast row}) - the reach results of the faces that finished."""
    ps = {m: subprocess.Popen([PY, "franka/23_two_step.py", "--dry-run", "--state", str(state_path), "--reach", str(m)] +
                              (["--reach-side"] if SIDE_GRIP else []) + (["--reach-fingers"] if FINGER_PUSH else []),
                              cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for m in markers}
    out, table, chosen = {}, {}, None
    try:
        while ps and chosen is None:
            done = [m for m, p in ps.items() if p.poll() is not None]
            if not done:
                time.sleep(0.5)
                continue
            for m in done:
                p = ps.pop(m)
                res = (False, "no answer")
                for line in (p.stdout.read() or "").splitlines():
                    mm = re.match(r"REACH (\d+) (yes|no) (.*)", line)
                    if mm and int(mm.group(1)) == m:
                        res = (mm.group(2) == "yes", mm.group(3))
                out[m] = res
                if res[0]:
                    row = judge(m)
                    if row is not None:
                        table[m] = row
                        if passes(row):
                            chosen = m
                            break
    finally:
        for m, p in ps.items():  # the faces still being checked are not needed any more
            p.kill()
            p.wait()
            out.setdefault(m, (False, "not checked: a block of this layer was taken first"))
    return out, chosen, table


def _reach(state_path, markers, procs=16):
    chunks = [markers[i::procs] for i in range(procs) if markers[i::procs]]
    ps = [subprocess.Popen([PY, "franka/23_two_step.py", "--dry-run", "--state", str(state_path), "--reach", ",".join(map(str, c))] +
                           (["--reach-side"] if SIDE_GRIP else []) + (["--reach-fingers"] if FINGER_PUSH else []),
                           cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for c in chunks]
    out = {}
    for p in ps:
        for line in p.communicate()[0].splitlines():
            m = re.match(r"REACH (\d+) (yes|no) (.*)", line)
            if m:
                out[int(m.group(1))] = (m.group(2) == "yes", m.group(3))
    return out


def cached_forecast(state_path, doable):
    """The session's last two-step forecast of this very state file, if the belief has not changed since (2026-11-13: a restart after a
    failure before the probe re-imagined the same tower for 6 minutes). None when there is none or it does not cover every doable block."""
    f = EL.SESSION / "log.jsonl"
    if not f.exists():
        return None
    last = None
    for line in f.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("event") == "forecast" and r.get("mode") == "two-step" and r.get("state") == Path(state_path).name:
            last = r
    if last is None or not EL.BELIEF_FILE.exists():
        return None
    if EL.BELIEF_FILE.stat().st_mtime > time.mktime(time.strptime(last["time"], "%Y-%m-%d %H:%M:%S")) + 1:
        return None
    table = {int(k): v for k, v in last["table"].items()}
    if any(v.get("valid") and "p_tip" not in v for v in table.values()):  # imagined before the tip check existed (2026-11-17)
        return None
    return {m: table[m] for m in doable} if all(m in table for m in doable) else None


PUSH_FRACTION = T.PUSH_FRACTION
BOTH_ENDS = True  # (2026-11-14) push from either end of a block (--front-only: the end facing the robot only, as before)
SIDE_GRIP = False
FINGER_PUSH = False  # (2026-11-16) the push with the closed fingers for outer-slot blocks: --finger-push, after its first watched real probe  # (2026-11-14) the side grasp of the tool for blocks whose push line plans only that way: --side-grip, after its first real test
ORIGINAL_LAYERS = 18  # the tower as built by the operator; layers above it were stacked by the robot

# failures of the setup, not of the block: the same block is tried once more after the tool is back in its socket
SETUP_FAILURES = ("the tool has turned in the hand", "the rod sits too far off in the hand", "re-planning with the tip seen here",
                  "camera delivered no new frame",
                  "Frame didn't arrive", "No RealSense camera", "communication_constraints", "discontinuity")


def setup_failure(text):
    return any(k in text for k in SETUP_FAILURES)


def candidates(state, rejected):
    """Front faces of blocks in layers 2 .. top-1 (operator, 2026-11-12: the first two levels and the very top level are never touched;
    with an incomplete top level, the one below it is not touched either)."""
    layers = {}
    for b in state["blocks"].values():
        layers.setdefault(b["layer"], []).append(b)
    top = max(layers)
    hi = top - 1 if len(layers[top]) == 3 else top - 2
    # (operator, 2026-11-13: "it shouldn't do that") blocks the robot stacked on top are never taken out again: only the original tower's
    # layers 2..16 (your levels 3..17; its top level 18 = layer 17 stays untouched as before). Marker 91 in stacked layer 18 was chosen
    # once layer 19 was complete.
    hi = min(hi, ORIGINAL_LAYERS - 2)
    out = []
    for n, b in state["blocks"].items():
        if not (2 <= b["layer"] <= hi and int(n) not in rejected):
            continue
        # (operator, 2026-11-14: "I want all reachable") either end may be pushed: from the back the block comes out towards the robot, where
        # the gripper reaches it; before, only the end facing the robot was a candidate
        ends = [int(x) for x in b.get("sticker_ids", [2 * int(n), 2 * int(n) + 1])] if BOTH_ENDS else [X.front_marker(b)]
        out.extend(m for m in ends if m is not None)
    return sorted(out)


def _drag_task(a):
    state, block, d, particle, then = a
    try:
        return T.imagine_drag(state, block, d, particle, EL.BASE, then_marker=then)
    except Exception as exc:  # noqa: BLE001
        return dict(error=f"{type(exc).__name__}: {exc}")


DRAG_FAN_DEG = range(-75, 76, 15)  # drag directions around "away from the tower centre" (2026-11-13, 76/77: all 11 were safe in the twin)


def dragged_plan(pool, before, after, marker, belief, k, rng):
    """(operator, 2026-11-13) After a push, a neighbour that came out a lot and would drop when the target is pulled is taken out first, in
    any direction; never pushed back. ``before``: the scan the push was planned on, ``after``: the rescan after the push. Returns
    dict(action "pull" | "drag" | "stop", moved, p_as_is, danger, plans=[(block, [(dx, dy, travel_m) best first])], why)."""
    from fr_jenga import neighbours as NB

    tb = marker // 2
    L = before["blocks"][str(tb)]["layer"]
    moved = [m for m in NB.moved(before, after, range(L - 1, L + 3)) if m["block"] != tb]
    idx = belief.pick(k, rng)
    parts = [belief.particles[i] for i in idx]
    w = belief.weights[idx] / belief.weights[idx].sum()
    rs = pool.map(_drag_task, [(after, None, (1.0, 0.0), p, marker) for p in parts], chunksize=1)
    ok = [(wi, r) for wi, r in zip(w, rs) if "error" not in r]
    p_as_is = float(sum(wi * r["after2"]["collapsed"] for wi, r in ok) / max(1e-9, sum(wi for wi, _ in ok))) if ok else 1.0
    for m in moved:
        m["support_mm"] = round(1000 * NB.support_margin(after, m["block"], without=[tb]), 1)
    danger = [m for m in moved if m["support_mm"] < 1000 * NB.SUPPORT_MARGIN or p_as_is >= 0.2]
    if not danger:
        return dict(action="pull", moved=moved, p_as_is=p_as_is, danger=[], plans=[],
                    why="no neighbour out a lot" if not moved else "the moved neighbour(s) stay supported without the target")
    # the highest first: a block riding on another dragged one comes off before it
    danger.sort(key=lambda m: -m["layer"])
    c = np.array(after["tower"]["center_base_xy_m"])
    plans = []
    for m in danger:
        p = np.array(after["blocks"][str(m["block"])]["position_base_m"][:2])
        u = (p - c) / (np.linalg.norm(p - c) or 1.0)
        dirs = []
        for ang in DRAG_FAN_DEG:
            r = np.radians(ang)
            dirs.append((ang, np.array([u[0] * np.cos(r) - u[1] * np.sin(r), u[0] * np.sin(r) + u[1] * np.cos(r)])))
        out = pool.map(_drag_task, [(after, m["block"], d, pt, marker) for _, d in dirs for pt in parts], chunksize=1)
        rows = []
        for j, (ang, d) in enumerate(dirs):
            rr = out[j * len(parts):(j + 1) * len(parts)]
            if any("error" in r for r in rr):
                continue
            pc1 = float(sum(wi * r["after1"]["collapsed"] for wi, r in zip(w, rr)))
            pc2 = float(sum(wi * r["after2"]["collapsed"] for wi, r in zip(w, rr)))
            mv = float(sum(wi * (r["after1"]["disturbance"] + r["after2"]["disturbance"]) for wi, r in zip(w, rr)))
            if all(r["clear1"] for r in rr) and pc1 == 0.0 and pc2 <= 0.2:
                rows.append((pc1 + pc2, mv, ang, d, max(r["travel1_mm"] for r in rr) / 1000))
        rows.sort(key=lambda x: (x[0], x[1]))
        if not rows:
            return dict(action="stop", moved=moved, p_as_is=p_as_is, danger=danger, plans=plans,
                        why=f"no drag direction of block {m['block']} is safe in the twin")
        plans.append((m["block"], [(float(d[0]), float(d[1]), float(t)) for _, _, _, d, t in rows],
                      [dict(angle=a, p_collapse=pc, moves=mv) for pc, mv, a, _, _ in rows]))
    return dict(action="drag", moved=moved, p_as_is=p_as_is, danger=danger, plans=plans, why="neighbour(s) would drop when the target is pulled")


PLACED_RE = re.compile(r"place: layer (\d+) slot (\d)[^\n]*centre \[([-\d.]+), ([-\d.]+), ([-\d.]+)\] mm")


def record_placed(state, bid, text, note):
    """The block's entry moved to where the robot set it down (the last 'place:' line of its log). False if there is none."""
    placed = PLACED_RE.findall(text)
    if not placed:
        return False
    L, S, x, y, z = placed[-1]
    L, S = int(L), int(S)
    mates = [b for b in state["blocks"].values() if b["layer"] == L] or [b for b in state["blocks"].values() if b["layer"] % 2 == L % 2]
    old = state["blocks"][str(bid)]
    state["blocks"][str(bid)] = {**mates[0], "sticker_ids": old.get("sticker_ids", [2 * bid, 2 * bid + 1]), "scene_block": f"block_{L:02d}_{S}",
                                 "layer": L, "slot": S, "position_base_m": [float(x) / 1000, float(y) / 1000, float(z) / 1000], "roll_deg": 0.0,
                                 "pitch_deg": 0.0, "confidence": "placed", "observations": 0, "markers_seen": [], "note": note}
    return True


def carry_missed(prev_path, new_path):
    """(2026-11-13) stacked blocks (layers >= ORIGINAL_LAYERS) the scan missed are kept from the previous state; returns (kept, other missing)."""
    prev, new = json.loads(Path(prev_path).read_text()), json.loads(Path(new_path).read_text())
    missing = {k: v for k, v in prev["blocks"].items() if k not in new["blocks"]}
    kept = {k: v for k, v in missing.items() if v["layer"] >= ORIGINAL_LAYERS}
    if kept and len(kept) == len(missing):
        new["blocks"].update(kept)
        Path(new_path).write_text(json.dumps(new, indent=1))
    return sorted(int(k) for k in kept), sorted(int(k) for k in missing if k not in kept)


import resource as _resource

# 1-minute load average (24 cores) above which the robot does not start a motion phase; with real-time priority (2026-11-16, group
# 'realtime') other users' jobs cannot starve the control loop, so only an extreme load waits
LOAD_MAX = 40.0 if _resource.getrlimit(_resource.RLIMIT_RTPRIO)[0] > 0 else 10.0


try:  # markers the operator vouches for (live_model/operator_go.json)
    OPERATOR_GO = set(json.loads((Path(__file__).resolve().parents[1] / "results/calibration/live_model/operator_go.json").read_text()).get("markers", []))
except (OSError, ValueError):
    OPERATOR_GO = set()
OPERATOR_BLOCKS = {m // 2 for m in OPERATOR_GO}
LOOSE_DEFICIT_MM = 0.55  # (2026-11-18, marker 27's probe: deficits >= 0.5 mm reproduce 0.74 N, residual ~1; the belief had 0.03-0.21: 411)
LOOSE_FIT_MM = (0.35, 0.5, 0.7, 1.0, 1.5)  # deficits tried when no particle explains a vouched block's probe
OPERATOR_LOOSE_N = 3.0  # N: a vouched block goes on the operator's word when its probe confirms it loose (at most this)
PULL_GRIP = "side"  # (2026-11-17) the hand model the grasp is planned with in pull-only runs: the reach check plans every grasp this way
HAND_START_MAX_C = 50.0  # (2026-11-18: 47-50 C starts and 50 N block grips ran all day without a drop-off; 42 needed a power-off every block)  # (2026-11-17) a block (tool phase or grasp) starts only with the hand at or below this


def hand_temp():
    """The gripper's temperature (C), or None when it does not answer (powered off, not connected)."""
    r = subprocess.run([PY, "-c", "import pylibfranka as pf; print(pf.Gripper('172.16.0.2').read_once().temperature)"], cwd=ROOT,
                       capture_output=True, text=True, timeout=30)
    try:
        return float(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None


def wait_cool_hand(log, limit=HAND_START_MAX_C, max_wait=3600):
    """(2026-11-17) The Franka Hand heats while it holds (tool cycle 40 -> 57 C, a 60 N block hold too), does not cool while powered, and
    drops off the controller at ~56-58 C. Before a block: at or below ``limit``, else ask the operator for the Desk power-off and wait (the
    hand may be off for a while) until it is back, homed and cool. Returns False if it never comes back."""
    t = hand_temp()
    if t is not None and t <= limit:
        log(f"  hand {t:.0f} C: ok")
        return True
    log(f"  hand {'not answering' if t is None else f'{t:.0f} C'} (a block starts at {limit:.0f} C or less; it cools only unpowered): OPERATOR: "
        "in Franka Desk switch End Effector power OFF for ~10 min, then ON and Franka Hand -> Reinitialize. Waiting.")
    EL.status("waiting", f"hand {'off' if t is None else f'{t:.0f} C'}: End Effector power off ~10 min in Desk, then on + Reinitialize")
    t0, seen_off = time.time(), t is None
    while time.time() - t0 < max_wait:
        time.sleep(30)
        t = hand_temp()
        seen_off = seen_off or t is None
        if t is not None and t <= limit:
            log(f"  hand back at {t:.0f} C after {(time.time() - t0) / 60:.0f} min: going on")
            if seen_off:  # after a power cycle the fingers must be homed before anything trusts their width
                subprocess.run([PY, "franka/25_hand_status.py", "--ip", "172.16.0.2", "--home"], cwd=ROOT, capture_output=True, text=True, timeout=120)
            return True
    log("  the hand did not come back cool within an hour: stopping")
    return False


def home_place(state, bid):
    """(layer, slot) of block ``bid`` in the calibration build (state_170): the belief's deficits belong to the physical block's home place,
    whatever layer or slot label it has in this scan (extraction.block_deficits / calib_slot)."""
    X.calib_slot(state, 0, -1)  # loads the reference
    h = (X._CALIB_REF or {}).get(str(int(bid)))
    return (int(h["layer"]), int(h["slot"])) if h else None


def build_order_check(state):
    """(operator, 2026-11-18: "we will always be stacking and placing the tower in the same ordering ... the same calibration for the exact
    numbered blocks") Every block of a new build against its home in the calibration build (state_170): the blocks whose layer or slot
    differ, as [(block, markers, (layer, slot) now, (layer, slot) home)]. Slots are compared through calib_slot (a scan may number them
    the other way round)."""
    X.calib_slot(state, 0, -1)
    ref = X._CALIB_REF or {}
    flip = X.calib_slot(state, 0) == 2  # this scan numbers the outer slots the other way round
    off = []
    for n, b in state["blocks"].items():
        h = ref.get(str(n))
        if h is None:
            continue
        slot = 2 - int(b["slot"]) if flip else int(b["slot"])
        if int(b["layer"]) != int(h["layer"]) or slot != int(h["slot"]):
            off.append((int(n), b.get("sticker_ids"), (int(b["layer"]), int(b["slot"])), (int(h["layer"]), int(h["slot"]))))
    return sorted(off)


def full_layers(state, cand):
    """{layer: [candidate markers]} of the layers extraction is allowed in (the candidates come from them) that still hold all 3 blocks."""
    count = {}
    for b in state["blocks"].values():
        count[b["layer"]] = count.get(b["layer"], 0) + 1
    out = {}
    for m in cand:
        L = state["blocks"][str(m // 2)]["layer"]
        if count.get(L) == 3:
            out.setdefault(L, []).append(m)
    return out


def layer_first_choice(pool, state, state_path, cand, belief, args, rng, layer_rng, skip, log, place_pool=None):
    """(operator, 2026-12-13: "to save time and computation, it should choose a random layer ... where the layer still has the 3 blocks and
    then extract one of them based on the model and imagination") A full allowed layer drawn at random; reach and imagination for its
    blocks only (both ends); the first drawn layer with a block that passes the go rule is used. Layers none of whose blocks is reachable
    are skipped for the rest of the session (the normal search covers them later). Returns (layer, reach, doable, raw table) or None."""
    full = full_layers(state, cand)
    layers = [L for L in sorted(full) if L not in skip]
    if not layers:
        return None
    abnormal = X.abnormal_blocks(state)

    def judge(m):
        """The twin's forecast of one reachable face (with the misplaced-block hazard), or None."""
        row = imagine(pool, state, [m], belief, args.forecast_particles, rng).get(m)
        if not row or not row.get("valid"):
            return row
        hz = X.hazards(state, m, abnormal)
        return dict(row, risk=row["risk"] + 100.0, hazard=hz) if hz else row

    placing = None
    for L in [int(x) for x in layer_rng.permutation(layers)]:
        ms = full[L]
        t0 = time.time()
        if place_pool is not None and placing is None:
            # (2026-12-13) where to set the block down depends on the top, not on which block of this layer goes: the placement twin runs
            # while the faces are checked (a block of this layer as the one placed)
            placing = start_placement(place_pool, state, ms[0] // 2, belief, args.forecast_particles, rng)
        r, chosen, table = reach_first_go(state_path, ms, judge, lambda row: bool(go_ok(row, args)), log)
        doable = [m for m in ms if r.get(m, (False,))[0]]
        if chosen is not None:
            log(f"  layer-first: layer {L} drawn at random from {len(layers)} full layers {sorted(layers)}: marker {chosen} is the first "
                f"reachable face that passes the go rule ({time.time() - t0:.0f} s; {len(doable)} reachable faces seen)")
            return L, r, [chosen], {chosen: table[chosen]}, placing
        if not doable:
            log(f"  layer-first: layer {L} drawn: none of its faces {ms} is within reach for both steps ({time.time() - t0:.0f} s); left to the "
                "normal search later")
            skip.add(L)
            continue
        log(f"  layer-first: layer {L} drawn: no reachable block passes the go rule ({time.time() - t0:.0f} s): another full layer")
    return None


def session_stacked():
    """Blocks stacked in this session so far, by every run of the loop in it (the 'stacked' events of log.jsonl)."""
    n = 0
    try:
        for line in (EL.SESSION / "log.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r.get("event") == "stacked":
                n += len(r.get("blocks", []))
    except (OSError, ValueError):
        pass
    return n


def operator_loose_prior(belief, state, log):
    """(operator, 2026-11-18: "update the belief as well for later on trials") The blocks the operator vouches loose start with a deficit of at
    least LOOSE_DEFICIT_MM in every particle, so the twin forecasts them as loose (it had every particle thinking 27 load-bearing)."""
    changed = []
    for m in sorted(OPERATOR_GO):
        b = state["blocks"].get(str(m // 2))
        hp = home_place(state, m // 2)
        if b is None or b["layer"] >= ORIGINAL_LAYERS or hp is None:
            continue
        L, sl = str(hp[0]), hp[1]
        for p in belief.particles:
            if L in p.deficits and p.deficits[L][sl] < LOOSE_DEFICIT_MM:
                p.deficits[L][sl] = LOOSE_DEFICIT_MM
                changed.append(m)
    if changed:
        log(f"  belief: the operator's loose blocks {sorted(set(changed))} start with a deficit of {LOOSE_DEFICIT_MM} mm in every particle")
    return bool(changed)


def fit_block_deficit(pool, belief, run, layer, slot, log):
    """No particle explains a vouched block's probe: replay it under the most likely particle with that block's deficit set to each of
    LOOSE_FIT_MM; the best value goes into every particle. Returns (value, residual) or None."""
    import copy as _copy

    i = int(np.argmax(belief.weights))
    ps = []
    for v in LOOSE_FIT_MM:
        p = _copy.deepcopy(belief.particles[i])
        p.deficits[str(layer)][int(slot)] = v
        ps.append(p)
    out = pool.map(EL._replay_task, [(str(run), p) for p in ps], chunksize=1)
    res = [o[0] for o in out]
    k = int(np.argmin(res))
    if res[k] >= 100.0:
        log(f"  belief: no deficit in {LOOSE_FIT_MM} mm explains the probe either (best residual {res[k]:.0f}): left as it is")
        return None
    for p in belief.particles:
        p.deficits[str(layer)][int(slot)] = LOOSE_FIT_MM[k]
    log(f"  belief: layer {layer} slot {slot} fitted to the probe: deficit {LOOSE_FIT_MM[k]} mm (residual {res[k]:.1f}), set in every particle")
    return LOOSE_FIT_MM[k], res[k]


def wait_for_quiet(log=None, limit=LOAD_MAX):
    """(2026-11-14) Another user's 8 processes at 100 % (load ~20) made every scan leg stop on a timing reflex: our control process may not
    run at real-time priority on this account. Before a robot phase, wait until the machine is quiet; a note every 10 minutes."""
    import os

    t0, said = time.time(), -1
    while os.getloadavg()[0] > limit:
        k = int((time.time() - t0) // 600)
        if k != said:
            said = k
            msg = (f"machine load {os.getloadavg()[0]:.1f} (limit {limit:.0f}; other users' jobs): the robot waits so its control is not starved "
                   f"(timing reflexes); {int(time.time() - t0) // 60} min so far")
            (log or print)(msg)
            try:
                EL.status("waiting", msg)
            except Exception:  # noqa: BLE001
                pass
        time.sleep(30)


PLACING_ONLY_NO_GO = {84}  # (2026-11-14) no go recorded before the block/placing distinction: only P(not placed) failed (0.52)
ALREADY_OUT_PULL = 0.20  # a block standing out this fraction of its length (an earlier attempt) is finished first


def already_out(state, marker):
    """How far (m) the block stands out on the far side when pushed from ``marker``'s face (as franka/23_two_step.py already_out)."""
    _, n, blk = X.face_geometry(state, marker)[:3]
    c = np.array(state["tower"]["center_base_xy_m"])
    return float(-(np.array(blk["position_base_m"][:2]) - c) @ np.asarray(n, float)[:2])


def has_line(text, key):
    """(2026-11-14) A robot step's own line starts with ``key`` (a traceback quotes source lines like 'print(f"lowered: ...' and was taken
    for the step: the loop thought the block was let go and tried to send the hand home with the block in it)."""
    return re.search(r"^" + re.escape(key), text, re.M) is not None


TIPPED_DEG = 5.0  # (2026-11-17) a pushed-out block tilted more than this in the scan has tipped over the edge below it


def tipped(state, bid):
    """The block's tilt in the scan (deg) if it has tipped (more than TIPPED_DEG), else None."""
    b = state["blocks"].get(str(bid))
    if b is None:
        return None
    t = max(abs(float(b.get("pitch_deg", 0.0))), abs(float(b.get("roll_deg", 0.0))))
    return t if t > TIPPED_DEG else None


def others_moved_mm(before, after, skip):
    """The largest move (mm, horizontal) of any block but ``skip`` between two scans (blocks in both)."""
    mv = [1000 * float(np.linalg.norm(np.asarray(b["position_base_m"][:2]) - np.asarray(after["blocks"][k]["position_base_m"][:2])))
          for k, b in before["blocks"].items() if int(k) != skip and k in after["blocks"]]
    return max(mv) if mv else 0.0


def finish_place_cmd(text, state_path, marker):
    """(2026-11-17) The block was set down on top and let go, then the run stopped: the command that pushes it in, aligns it, pushes it
    onto its neighbour and confirms (from the run's 'place:' line), else the plain recovery home."""
    m = re.search(r"^place: layer (\d+) slot (\d+).*centre \[([-\d.]+), ([-\d.]+), ([-\d.]+)\] mm", text, re.M)
    if m is None:
        return [PY, "-u", "franka/23_two_step.py", "--ip", "172.16.0.2", "--state", str(state_path), "--marker", str(marker), "--recover-home"]
    L, S, x, y, z = m.groups()
    return [PY, "-u", "franka/23_two_step.py", "--ip", "172.16.0.2", "--state", str(state_path),
            f"--finish-place={L},{S},{float(x):.0f},{float(y):.0f},{float(z):.0f},{marker // 2}"]


OUT_OF_PLACE_MM = 20.0  # an end of an original-tower block sticking out this much: out of place
TURNED_DEG = 10.0  # turned this much against the rest of its layer (or since the last scan): out of place


def previous_state(path):
    """The state file numbered one before ``path`` (the scan before it), or None."""
    m = re.search(r"state_(\d+)", Path(path).name)
    if not m:
        return None
    prev = Path(path).parent / f"state_{int(m.group(1)) - 1:03d}.json"
    return json.loads(prev.read_text()) if prev.exists() else None


def out_of_place(state, prev, cand):
    """(operator, 2026-11-14: "one of the blocks got dragged out during extraction, in the new scan, it should notice it and extract it directly
    without check for candidates") Candidate blocks out of place: [(kind, block, marker of the end it sticks out from the far side of, mm out,
    deg turned)], turned ones first, then the farthest out. 'turned': more than TURNED_DEG against its layer or since ``prev``; 'out': an end
    OUT_OF_PLACE_MM out, or moved more than 15 mm since ``prev``."""
    from fr_jenga import neighbours as NB

    moved = {m["block"]: m for m in NB.moved(prev, state, range(0, ORIGINAL_LAYERS))} if prev else {}
    res = []
    for bid in sorted({m // 2 for m in cand}):
        b = state["blocks"][str(bid)]
        mates = [x for k, x in state["blocks"].items() if x["layer"] == b["layer"] and int(k) != bid]
        dev = 0.0
        if mates:
            ref = math.degrees(np.angle(np.mean([np.exp(2j * math.radians(x["yaw_deg"])) for x in mates]))) / 2  # mean heading (mod 180)
            dev = abs((b["yaw_deg"] - ref + 90.0) % 180.0 - 90.0)
        turned = max(dev, moved.get(bid, {}).get("turned_deg", 0.0))
        out, m_out = max((already_out(state, int(m)), int(m)) for m in b.get("sticker_ids", [2 * bid, 2 * bid + 1]))
        if turned > TURNED_DEG:
            res.append(("turned", bid, m_out, 1000 * out, turned))
        elif 1000 * out >= OUT_OF_PLACE_MM or moved.get(bid, {}).get("moved_mm", 0.0) > NB.MOVED_MM:
            res.append(("out", bid, m_out, 1000 * out, turned))
    res.sort(key=lambda r: (r[0] != "turned", -r[3]))
    return res


def drag_directions(pool, state, bid, belief, k, rng):
    """[(dx, dy, travel m)] safest first for dragging block ``bid`` out (twin fan, no target pulled after), or []."""
    idx = belief.pick(k, rng)
    parts = [belief.particles[i] for i in idx]
    w = belief.weights[idx] / belief.weights[idx].sum()
    c = np.array(state["tower"]["center_base_xy_m"])
    p = np.array(state["blocks"][str(bid)]["position_base_m"][:2])
    u = (p - c) / (np.linalg.norm(p - c) or 1.0)
    dirs = [(ang, np.array([u[0] * math.cos(math.radians(ang)) - u[1] * math.sin(math.radians(ang)),
                            u[0] * math.sin(math.radians(ang)) + u[1] * math.cos(math.radians(ang))])) for ang in DRAG_FAN_DEG]
    out = pool.map(_drag_task, [(state, bid, d, pt, None) for _, d in dirs for pt in parts], chunksize=1)
    rows = []
    for j, (ang, d) in enumerate(dirs):
        rr = out[j * len(parts):(j + 1) * len(parts)]
        if any("error" in r for r in rr) or not all(r["clear1"] for r in rr):
            continue
        pc = float(sum(wi * r["after1"]["collapsed"] for wi, r in zip(w, rr)))
        mv = float(sum(wi * r["after1"]["disturbance"] for wi, r in zip(w, rr)))
        if pc <= 0.2:
            rows.append((pc, mv, float(d[0]), float(d[1]), max(r["travel1_mm"] for r in rr) / 1000))
    rows.sort()
    return [(x, y, t) for _, _, x, y, t in rows]


def scan_hiccup():
    """The last scan attempt in the session's robot log ended on a timing reflex (late control packets), not on the tower."""
    try:
        tail = (EL.SESSION / "robot.log").read_text()[-6000:]
    except OSError:
        return False
    last = tail[tail.rfind("re-scan ->"):] if "re-scan ->" in tail else tail
    return any(k in last for k in ("discontinuity", "communication_constraints"))


def go_ok(s, args):
    """Operator, 2026-11-13: also no go when the twin moves the rest of the tower a lot (disturbance over ``--go-move``)."""
    return s.get("valid") and not s.get("hazard") and s["p_collapse"] <= args.go_collapse and s["p_place_fail"] <= args.go_place \
        and s["p_slip"] <= args.go_slip and s.get("disturbance_mm", 0.0) <= args.go_move and s.get("p_tip", 0.0) <= args.go_tip


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--state", help="start from this (fresh) scan instead of scanning first")
    ap.add_argument("--scan-tag", type=int, default=910)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--forecast-particles", type=int, default=4)
    ap.add_argument("--hand-max", type=float, default=HAND_START_MAX_C, help="a block starts only with the hand at or below this (C)")
    ap.add_argument("--layer-first", action="store_true",
                    help="(2026-12-13) while allowed layers still hold 3 blocks: each round draws one of them at random and chooses among its "
                         "blocks only (reach and imagination of that layer); then every block as usual")
    ap.add_argument("--layer-seed", type=int, default=None, help="seed of the random layer draw (default: from the clock; logged)")
    ap.add_argument("--order", default="", help="comma-separated markers the operator vouches for, taken in this order before the twin's choice")
    ap.add_argument("--go-tip", type=float, default=0.2, help="(2026-11-17, marker 45 tipped 21 deg after the 40 %% push) no go above this "
                    "chance that the pushed block tips over the edge of the layer below")
    ap.add_argument("--probe-mm", type=float, default=10.0)
    ap.add_argument("--go-collapse", type=float, default=0.2)
    ap.add_argument("--go-place", type=float, default=0.35)
    ap.add_argument("--go-slip", type=float, default=0.35)
    ap.add_argument("--go-move", type=float, default=25.0,
                    help="largest forecast movement of the rest of the tower (mm + 2 x deg) for a go (operator, 2026-11-16: 15 -> 25; the twin "
                         "forecast 5-12 where the scans measured 0-8 mm, and every candidate of the taller tower read 17-20)")
    ap.add_argument("--new-tower", action="store_true",
                    help="a rebuilt tower (same blocks, same order): the last build's no-go and vouched lists are archived under "
                         "live_model/archive_<time>/; the living per-block belief carries over")
    ap.add_argument("--model", choices=["base", "live", "original"], default="base",
                    help="base (default): a copy of the fixed base model (results/calibration/base_model), updated by this session's probes only; "
                         "live: the living model, updated across sessions; original: the calibration fit (backup)")
    ap.add_argument("--surprise", type=float, default=25.0)
    ap.add_argument("--min-twist", type=float, default=30.0)
    ap.add_argument("--max-blocks", type=int, default=54)
    ap.add_argument("--side-grip", action="store_true", default=True,
                    help="also do blocks whose push line plans only with the tool gripped from its side (default since 2026-11-16, tested on the "
                         "robot on 2026-11-14)")
    ap.add_argument("--no-side-grip", dest="side_grip", action="store_false", help="the usual grasp of the tool only")
    ap.add_argument("--finger-push", action="store_true", help="also push outer-slot blocks with the closed fingers (no tool) where neither "
                                                                "grasp of the tool has a push line (2026-11-16)")
    ap.add_argument("--front-only", action="store_true", help="only push from the end facing the robot (before 2026-11-14)")
    args = ap.parse_args()
    global SIDE_GRIP, BOTH_ENDS, FINGER_PUSH
    SIDE_GRIP = args.side_grip
    FINGER_PUSH = args.finger_push
    BOTH_ENDS = not args.front_only
    EL.SESSION = ROOT / "results" / "extraction" / args.session
    EL.SESSION.mkdir(parents=True, exist_ok=True)
    # (operator, 2026-11-13) the twin's model keeps learning across sessions: the LIVING model (results/calibration/live_model/belief.json)
    # is loaded and every probe updates and saves it; the ORIGINAL calibration (EL.FIT) is never written and stays the backup
    # (--model original: a session from it, the living model untouched). Each session keeps a snapshot at its start and its own copy.
    import shutil

    if args.new_tower:  # (operator, 2026-11-18: "when I run it on a new tower, it should be able to do everything autonomously")
        arch = LIVE_MODEL.parent / f"archive_{time.strftime('%Y%m%d-%H%M%S')}"
        moved = []
        # (operator, 2026-11-18) the living belief belongs to the PHYSICAL blocks (rebuilt in the same order, each block keeps its calibrated
        # values wherever it stands): it carries over. The no-go and the operator's vouched lists judged this build: archived, fresh start
        for f in ("no_go.json", "operator_go.json"):
            if (LIVE_MODEL.parent / f).exists():
                arch.mkdir(parents=True, exist_ok=True)
                shutil.move(str(LIVE_MODEL.parent / f), str(arch / f))
                moved.append(f)
        if LIVE_MODEL.exists():
            arch.mkdir(parents=True, exist_ok=True)
            shutil.copy(LIVE_MODEL, arch / "belief.json")  # a copy for reference
        global OPERATOR_GO, OPERATOR_BLOCKS
        OPERATOR_GO, OPERATOR_BLOCKS = set(), set()
        EL.log(f"new tower: this build's lists {moved} archived in {arch.name}; the per-block model carries over (base model)")
    if args.model == "base":
        # (operator, 2026-11-18: "save it as the model that we will be using always in the new sessions ... the belief will be updated but
        # only for that run") the session's own copy of the fixed base model; a restart in the same session goes on with it
        EL.BELIEF_FILE = EL.SESSION / "belief.json"
        if not EL.BELIEF_FILE.exists():
            shutil.copy(BASE_MODEL, EL.BELIEF_FILE)
            EL.log(f"belief: this session starts from the base model ({BASE_MODEL.relative_to(ROOT)}); its probes update only this session's copy")
        else:
            EL.log("belief: going on with this session's copy of the base model")
        belief = X.Belief.load(EL.BELIEF_FILE)
        shutil.copy(EL.BELIEF_FILE, EL.SESSION / f"belief_at_start_{time.strftime('%H%M%S')}.json")
    elif args.model == "original":
        EL.BELIEF_FILE = EL.SESSION / "belief_original.json"
        belief = X.Belief.from_fit(EL.FIT, n=16, seed=1)
        belief.save(EL.BELIEF_FILE)
    else:
        EL.BELIEF_FILE = LIVE_MODEL
        if not LIVE_MODEL.exists():
            LIVE_MODEL.parent.mkdir(parents=True, exist_ok=True)
            if (EL.SESSION / "belief.json").exists():  # first use: seeded from this session's belief (2026-11-13: ts2, 5 probes)
                shutil.copy(EL.SESSION / "belief.json", LIVE_MODEL)
        belief = EL.Belief_load_or_new(argparse.Namespace(particles=16))
        shutil.copy(LIVE_MODEL, EL.SESSION / f"belief_at_start_{time.strftime('%H%M%S')}.json")
    rng = np.random.default_rng(1)
    auto = EL.real_modules()
    try:  # (2026-11-18) the operator's loose blocks, on the newest scan
        if operator_loose_prior(belief, json.loads((Path(args.state) if args.state else auto.latest_state()).read_text()), EL.log):
            belief.save(EL.BELIEF_FILE)
    except Exception as exc:  # noqa: BLE001
        EL.log(f"  belief: the operator's loose prior was not applied ({type(exc).__name__}: {exc})")
    tag = args.scan_tag
    log = EL.log
    EL.status("starting", "two-step extraction", session=args.session, extracted=[])
    log(f"start: TWO-STEP on the REAL ROBOT, session {args.session}")
    # ---- the tower as it is now
    if args.state:
        state_path = Path(args.state)
    else:
        tag += 1
        prev_path = auto.latest_state()
        state_path, problems = EL.real_scan(auto, prev_path, tag, args.min_twist, pushed=range(54))
        if state_path is None:
            log(f"first scan failed: {problems}")
            outcome = "robot stopped (timing reflex in the scan)" if scan_hiccup() else "no scan"  # (2026-11-14) for the wrapper
            (EL.SESSION / "summary.json").write_text(json.dumps(dict(session=args.session, mode="two-step", stacked=[], count=0, outcome=outcome), indent=1))
            return
        # (2026-11-13) a block stacked on top by the robot that the scan misses (marker 59 on layer 19 was missed once) would leave its slot
        # looking free for the next carry: when only such blocks are missing, keep them from the previous state
        prev, new = json.loads(prev_path.read_text()), json.loads(state_path.read_text())
        missing = {k: v for k, v in prev["blocks"].items() if k not in new["blocks"]}
        if missing and all(v["layer"] >= ORIGINAL_LAYERS for v in missing.values()):
            new["blocks"].update(missing)
            state_path.write_text(json.dumps(new, indent=1))
            log(f"  the scan missed stacked block(s) {sorted(int(k) for k in missing)} on top: kept from {prev_path.name}")
    state = json.loads(state_path.read_text())
    stacked, rejected, outcome = [], set(), "stopped"
    op_order = [int(x) for x in args.order.split(",") if x.strip()]
    no_go_markers = set()
    setup_retries = {}  # marker -> setup failures retried
    # (operator, 2026-11-13) a block the twin said no go to after its probe stays out for the whole session, also across restarts: its probe
    # showed it is held (marker 97: no go at 12:30, chosen again after a restart at 12:57, no go again)
    try:
        failed_replay = set()
        for line in (EL.SESSION / "log.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r.get("event") == "probe" and r.get("marker") is not None:  # a probe whose replay failed for every particle says nothing
                # (2026-11-16, marker 17 at 17:13: the robot's force estimate was dead, 0.00 N exactly) a probe that read exactly zero says
                # nothing either; a live reading is never exactly zero
                silent = min(r.get("residual") or [800.0]) >= 800.0 or r.get("observed_force_N") == 0.0
                (failed_replay.add if silent else failed_replay.discard)(int(r["marker"]))
            if r.get("event") == "no_go_lifted" and r.get("marker") is not None:  # (2026-12-13) a session no-go taken back
                rejected.discard(int(r["marker"]) // 2)
                no_go_markers.discard(int(r["marker"]))
                continue
            if r.get("event") == "decision" and not r.get("go") and r.get("marker") is not None and int(r["marker"]) not in failed_replay \
                    and int(r["marker"]) // 2 not in OPERATOR_BLOCKS \
                    and r.get("block_no_go", True) and int(r["marker"]) not in PLACING_ONLY_NO_GO:
                rejected.add(int(r["marker"]) // 2)
                no_go_markers.add(int(r["marker"]))
    except (OSError, ValueError):
        pass
    # (2026-11-14: marker 97, no go twice on 2026-11-13 in ts2, was chosen first again in the new session ts3) no-go blocks are also kept
    # next to the living model, which belongs to this tower build: every session on it leaves them out (a rebuilt tower starts both afresh)
    if args.model in ("live", "base"):  # the no-go list belongs to the tower build, not to the belief
        try:
            for mk in json.loads(NO_GO_FILE.read_text()).get("markers", []):
                if int(mk) // 2 in OPERATOR_BLOCKS:  # (2026-11-18) the operator vouches for this block (e.g. 18, the other end of no-go 19)
                    continue
                rejected.add(int(mk) // 2)
                no_go_markers.add(int(mk))
        except (OSError, ValueError):
            pass
    if rejected:
        log(f"blocks with a no go earlier in this session (left out): markers {sorted(no_go_markers)}")
    log(f"tower: {len(state['blocks'])} blocks seen, top layer {max(b['layer'] for b in state['blocks'].values())}")
    if args.new_tower:
        off = build_order_check(state)
        if not off:
            log("new tower: every block is in its calibration place: each numbered block keeps its own calibrated values")
        else:
            log(f"new tower: {len(off)} block(s) not in their calibration place (block, markers, now, home): {off[:8]}")
            if len(off) > 2:
                log("STOPPING: the tower is not built in the calibration order; each block's calibrated values would go to the wrong "
                    "place. Please rebuild it in the same order and start again (nothing was moved)")
                EL.status("finished", "new tower not in the calibration order", outcome="stopped by the operator")
                return
    pool = get_context("spawn").Pool(args.workers)
    place_pool = get_context("spawn").Pool(8) if args.layer_first else None  # (2026-12-13) the placement twin alongside the face checks
    # the scan before (blocks moved since then are out of place). (2026-12-13) A new tower has none: the newest earlier state is the OLD
    # tower's last scan (block 9 tipped there), against which every block of the rebuild looks moved
    prev_state = None if args.new_tower else previous_state(state_path)

    def neighbours_out(marker, text, state_path, state):
        """The robot saw a neighbour out of place after the push (NEIGHBOUR OUT; the tool is in its socket, the hand empty, the arm home).
        Rescan; take out first every neighbour that came out a lot and would drop when the target is pulled (twin + support), each along the
        safest drag direction that plans; then grasp, pull and stack the target. Returns (text, rc, state_path, state, dragged blocks stacked,
        stop outcome or None); text/rc are those of the target's pull, for the retries after it."""
        nonlocal tag
        flagged = json.loads(text.split("NEIGHBOUR OUT:")[-1].splitlines()[0])
        log(f"  after the push: neighbour(s) out of place {[(f['block'], f['markers'], f['out_mm']) for f in flagged]}: rescanning")
        EL.record("neighbour_seen", marker=marker, flagged=flagged)
        tag += 1
        s1_path, problems = EL.real_scan(auto, state_path, tag, args.min_twist, pushed={marker // 2})
        if s1_path is None:
            return text, 0, state_path, state, [], "no scan"
        kept, lost = carry_missed(state_path, s1_path)
        if kept:
            log(f"  the scan missed stacked block(s) {kept} on top: kept from {state_path.name}")
        if lost:
            log(f"  blocks missing after the push ({lost}): the tower may have collapsed; stopping")
            return text, 0, s1_path, json.loads(s1_path.read_text()), [], "collapse"
        s1 = json.loads(s1_path.read_text())
        tilt, moved = tipped(s1, marker // 2), others_moved_mm(state, s1, marker // 2)
        if tilt is not None and moved < 10.0:
            # (2026-11-17, marker 45) the look flagged both neighbours 33 mm out; the scan showed them in place (< 1 mm) and the pushed block
            # tipped 21 deg over the edge below it: its own points had landed in the neighbours' boxes. Take it out as it lies.
            log(f"  rescan: the pushed block has tipped {tilt:.0f} deg and no other block moved more than {moved:.0f} mm (the look saw the "
                f"tipped block itself): grasping it as it lies, pulling it along itself, levelling it, stacking")
            plog = EL.SESSION / f"two_step_m{marker}_tipped_{time.strftime('%H%M%S')}.log"
            EL.status("extracting", f"marker {marker}: the tipped block: grasp, pull along it, level, stack", marker=marker, last_phase="extracting")
            proc = subprocess.Popen([PY, "-u", "franka/23_two_step.py", "--ip", "172.16.0.2", "--state", str(s1_path), "--marker", str(marker),
                                     "--pull-only", "--tipped", "--no-neighbour-check"], cwd=ROOT, stdout=open(plog, "w"), stderr=subprocess.STDOUT)
            EL.watch_camera(proc, plog)
            return "tool returned\nplace: (the tool is back after the push)\n" + plog.read_text(), proc.returncode, s1_path, s1, [], None
        EL.status("imagining", f"marker {marker}: neighbour out after the push; twin: pull as is, or take it out first", marker=marker)
        t0 = time.time()
        plan = dragged_plan(pool, state, s1, marker, belief, args.forecast_particles, rng)
        log(f"  rescan: moved a lot {plan['moved']}; pulling marker {marker} as it is: P(collapse) {plan['p_as_is']:.2f} -> {plan['action']} "
            f"({plan['why']}; {time.time() - t0:.0f} s)")
        EL.record("neighbour_plan", marker=marker, state=s1_path.name, **{k: v for k, v in plan.items() if k != "plans"},
                  plans=[(b, d[:3], info[:3]) for b, d, info in plan["plans"]])
        if plan["action"] == "stop":
            log("  STOPPING: no safe way to take the dragged neighbour out; the target stays pushed out (operator)")
            return text, 0, s1_path, s1, [], "dragged neighbour: no safe way"
        done = []
        cur_path, cur = s1_path, s1
        for bid, dirs, info in plan["plans"]:
            b = cur["blocks"][str(bid)]
            log(f"  taking out block {bid} (markers {'/'.join(map(str, b.get('sticker_ids', [])))}, layer {b['layer']}) first: "
                f"best drag directions {[i['angle'] for i in info[:4]]} deg from 'away from the tower'")
            EL.status("extracting", f"dragged block {bid} out first, then marker {marker}", marker=marker, last_phase="dragging")
            dlog = EL.SESSION / f"drag_b{bid}_{time.strftime('%H%M%S')}.log"
            proc = subprocess.Popen([PY, "-u", "franka/23_two_step.py", "--ip", "172.16.0.2", "--state", str(cur_path), "--drag", str(bid),
                                     "--drag-dirs=" + ";".join(f"{x:.4f},{y:.4f},{t:.3f}" for x, y, t in dirs[:6])],
                                    cwd=ROOT, stdout=open(dlog, "w"), stderr=subprocess.STDOUT)
            EL.watch_camera(proc, dlog)
            dtext = dlog.read_text()
            if proc.returncode != 0 or "DRAG DONE" not in dtext:
                err = next((ln.strip() for ln in reversed(dtext.splitlines()) if "Error" in ln), "see " + dlog.name)
                log(f"  the drag of block {bid} failed: {err[-200:]}")
                if not has_line(dtext, "grasped:") or has_line(dtext, "lowered:"):  # the hand is empty: above the socket for the operator
                    EL.robot_sh([PY, "franka/21_calibrate.py", "--ip", "172.16.0.2", "--state", str(cur_path), "--go-pre"])
                return dtext, 1 if has_line(dtext, "grasped:") and not has_line(dtext, "lowered:") else 0, cur_path, cur, done, "dragged neighbour: drag failed"
            k = int(re.search(r"(\d+)", auto.latest_state().name).group(1)) + 1
            nxt = auto.STATES / f"state_{k:03d}.json"
            if not record_placed(cur, bid, dtext, f"dragged out with marker {marker} and stacked by the robot"):
                log(f"  block {bid} stacked, but its log has no place line: rescanning before the target's pull")
                tag += 1
                np_, _ = EL.real_scan(auto, cur_path, tag, args.min_twist, pushed={marker // 2})
                if np_ is None:
                    return dtext, 0, cur_path, cur, done, "no scan"
                carry_missed(cur_path, np_)
                cur_path, cur = np_, json.loads(np_.read_text())
            else:
                cur["notes"] = [*cur.get("notes", []), f"block {bid} dragged out and stacked at its placed pose (no rescan)"]
                nxt.write_text(json.dumps(cur, indent=1))
                cur_path = nxt
            done.append(bid)
            log(f"  block {bid} out and stacked ({'confirmed' if 'not confirmed' not in dtext else 'not confirmed'}); state {cur_path.name}")
            EL.record("dragged_out", marker=marker, block=bid, state=cur_path.name)
        # the target: grasp, pull, stack from the fresh scan (it shows the block pushed out); no second look
        plog = EL.SESSION / f"two_step_m{marker}_after_drag_{time.strftime('%H%M%S')}.log"
        EL.status("extracting", f"marker {marker}: grasp, pull and stack (after the dragged block)", marker=marker, last_phase="extracting")
        proc = subprocess.Popen([PY, "-u", "franka/23_two_step.py", "--ip", "172.16.0.2", "--state", str(cur_path), "--marker", str(marker),
                                 "--pull-only", "--no-neighbour-check", "--tool-grip", PULL_GRIP], cwd=ROOT, stdout=open(plog, "w"), stderr=subprocess.STDOUT)
        EL.watch_camera(proc, plog)
        ptext = plog.read_text()
        return "tool returned\nplace: (the tool is back after the push)\n" + ptext, proc.returncode, cur_path, cur, done, None

    before_run = session_stacked()  # (2026-12-13) --max-blocks counts the whole session, across restarts of the loop
    if before_run:
        log(f"session so far: {before_run} block(s) stacked; this run stops at {args.max_blocks} in all")
    layer_rng = np.random.default_rng(args.layer_seed if args.layer_seed is not None else int(time.time()))
    if args.layer_first:
        log(f"layer-first: while allowed layers hold 3 blocks, one of them is drawn at random each round (seed "
            f"{args.layer_seed if args.layer_seed is not None else 'from the clock'})")
    lf_skip, lf_done_logged = set(), False
    while before_run + len(stacked) < args.max_blocks:
        if EL.stop_requested():
            log("stop requested by the operator")
            outcome = "stopped by the operator"
            break
        rnd = len(stacked) + 1
        cand = candidates(state, rejected)
        forced = None
        oop = out_of_place(state, prev_state, candidates(state, set()))  # (a no-go block that came out is taken out too)
        if oop:
            kind, bid, m_out, mm, deg = oop[0]
            bb = state["blocks"][str(bid)]
            log(f"block {bid} (markers {'/'.join(map(str, bb.get('sticker_ids', [])))}, layer {bb['layer']}) is out of place: {mm:.0f} mm out, "
                f"turned {deg:.0f} deg: taking it out first, no choosing")
            EL.record("out_of_place", items=[list(o) for o in oop])
            drag_ok = False
            if kind == "turned":
                dirs = drag_directions(pool, state, bid, belief, args.forecast_particles, rng)
                if not dirs:
                    log("  no drag direction is safe in the twin: stopping for the operator")
                    outcome = "dragged neighbour: no safe way"
                    break
                dlog = EL.SESSION / f"drag_b{bid}_{time.strftime('%H%M%S')}.log"
                wait_for_quiet(log)
                proc = subprocess.Popen([PY, "-u", "franka/23_two_step.py", "--ip", "172.16.0.2", "--state", str(state_path), "--drag", str(bid),
                                         "--drag-dirs=" + ";".join(f"{x:.4f},{y:.4f},{t:.3f}" for x, y, t in dirs[:6])],
                                        cwd=ROOT, stdout=open(dlog, "w"), stderr=subprocess.STDOUT)
                EL.watch_camera(proc, dlog)
                dtext = dlog.read_text()
                drag_ok = proc.returncode == 0 and "DRAG DONE" in dtext
                if not drag_ok:
                    err = next((ln.strip() for ln in reversed(dtext.splitlines()) if "Error" in ln), "see " + dlog.name)
                    log(f"  the drag of block {bid} failed: {err[-200:]}")
                    if not has_line(dtext, "grasped:") or has_line(dtext, "lowered:"):
                        EL.robot_sh([PY, "franka/21_calibrate.py", "--ip", "172.16.0.2", "--state", str(state_path), "--go-pre"])
                    if "not touching it" in dtext and not has_line(dtext, "grasped:"):
                        # (2026-11-14, block 20 on layer 6: its exposed corner lies under layer 7, no grasp fits) nothing was touched: the
                        # two-step for this block instead (probe, go rule, push along its own axis, far-end grasp from outside)
                        log(f"  no drag plans for block {bid}: taking it out with the two-step instead (marker {m_out})")
                        forced = m_out
                    else:
                        outcome = "dragged neighbour: drag failed"
                        break
            if kind == "turned" and drag_ok:
                prev_state = state
                k = int(re.search(r"(\d+)", auto.latest_state().name).group(1)) + 1
                nxt = auto.STATES / f"state_{k:03d}.json"
                if record_placed(state, bid, dtext, "out of place, dragged out and stacked by the robot"):
                    state["notes"] = [*state.get("notes", []), f"block {bid} dragged out and stacked at its placed pose (no rescan)"]
                    nxt.write_text(json.dumps(state, indent=1))
                    state_path = nxt
                stacked.append(bid)
                EL.record("stacked", blocks=[int(bid)], how="out of place, dragged")
                log(f"STACKED: block {bid} (out of place) dragged out and stacked; {len(stacked)} so far; state {state_path.name}")
                continue
            if kind == "out" and mm < ALREADY_OUT_PULL * 1000 * X.BLOCK_LENGTH:
                forced = m_out
        # (2026-11-14, marker 51) a block that already stands out (an attempt stopped after its push) is finished first: grasp, pull, stack,
        # no tool, no probe, no push (the push options would add 12 mm and the probe 10 more: ~55 % out, past tipping; and the forecast pushes
        # it 40 % further, so it would never be chosen and stay half out)
        lf_placing = None  # the placement twin started by layer-first, if any
        pending = [] if forced is not None else \
            sorted(((already_out(state, m), m) for m in cand if already_out(state, m) >= ALREADY_OUT_PULL * X.BLOCK_LENGTH), reverse=True)
        if pending:
            marker = pending[0][1]
            b = state["blocks"][str(marker // 2)]
            grip = "axial"
            log(f"marker {marker} (layer {b['layer']}) already stands {1000 * pending[0][0]:.0f} mm out: finishing it first (grasp, pull, stack; "
                "no tool, no probe, no push)")
        else:
            qres = None
            if args.layer_first and forced is None and not op_order:
                if full_layers(state, cand).keys() - lf_skip:
                    EL.status("planning", f"round {rnd}: layer-first: a random full layer, its blocks only", round=rnd, extracted=stacked)
                    qres = layer_first_choice(pool, state, state_path, cand, belief, args, rng, layer_rng, lf_skip, log, place_pool=place_pool)
                    if qres is None:
                        log("  layer-first: no full layer has a reachable block that passes the go rule: this round looks at every block")
                elif not lf_done_logged:
                    log("layer-first: no allowed layer holds 3 blocks any more" + (f" (left to the normal search: {sorted(lf_skip)})" if lf_skip else "")
                        + ": from now on every block is imagined, as usual")
                    lf_done_logged = True
            if qres is not None:
                _, r, doable, table, lf_placing = qres
                t0 = time.time()
            else:
                EL.status("planning", f"round {rnd}: which of {len(cand)} blocks the robot can push and pull", round=rnd, extracted=stacked)
                t0 = time.time()
                # (2026-12-13, block 42 knocked out of place: its sticking-out end 84 had no push line, its other end 85 had one) a forced block
                # is taken from either end, the thorough reach if neither passes the quick one
                fends = [forced, forced ^ 1] if forced is not None else None
                r = reach(state_path, fends if fends else cand)
                doable = [m for m in (fends if fends else cand) if r.get(m, (False,))[0]]
                if fends and not doable:
                    EL.status("planning", f"block {forced // 2} (out of place): both ends, the free path searched longer")
                    t1 = time.time()
                    r2 = reach_thorough(state_path, fends)
                    r.update(r2)
                    doable = [m for m in fends if r2.get(m, (False,))[0]]
                    log(f"  out of place: block {forced // 2}: thorough reach {({m: r2.get(m, (False, '?'))[0] for m in fends})} ({time.time() - t1:.0f} s)")
                if forced is None and op_order:
                    w0 = op_order[0]
                    ends = [m for m in (w0, w0 ^ 1) if m in cand]
                    if ends and not any(m in doable for m in ends):
                        EL.status("planning", f"marker {w0}: the operator's block, its free path searched longer")
                        t1 = time.time()
                        r2 = reach_thorough(state_path, ends)
                        r.update(r2)
                        doable += [m for m in ends if r2.get(m, (False,))[0]]
                        log(f"  operator's order: marker {w0}: thorough reach {({m: r2.get(m, (False, '?'))[0] for m in ends})} ({time.time() - t1:.0f} s)")
                if forced is not None and not doable:
                    log(f"  block {forced // 2} (out of place) is not within reach for the two-step from either end ({forced}, {forced ^ 1}): stopping for the operator")
                    outcome = "dragged neighbour: the out-of-place block cannot be taken out"
                    break
                log(f"round {rnd}: {len(doable)} of {len(cand)} candidate blocks are within the robot's reach for both steps ({time.time() - t0:.0f} s)")
                if not doable:
                    log("no block the robot can push and pull: stopping")
                    outcome = "nothing reachable"
                    break
                EL.status("imagining", f"round {rnd}: push 40 %, pull and stack, {len(doable)} blocks x {args.forecast_particles} particles", round=rnd)
                t0 = time.time()
                table = cached_forecast(state_path, doable)
                if table is not None:
                    log(f"round {rnd}: the same tower state and belief were imagined already in this session: using that forecast")
                else:
                    table = imagine(pool, state, doable, belief, args.forecast_particles, rng)
            abnormal = X.abnormal_blocks(state)
            for m in table:
                hz = X.hazards(state, m, abnormal)
                if hz and table[m].get("valid"):
                    table[m] = dict(table[m], risk=table[m]["risk"] + 100.0, hazard=hz)
            order = sorted((m for m in table if table[m].get("valid")), key=lambda m: table[m]["risk"])
            log(f"round {rnd}: imagined in {time.time() - t0:.0f} s; best five:")
            for m in order[:5]:
                s = table[m]
                log(f"   marker {m:3d} layer {state['blocks'][str(m // 2)]['layer']:2d}: risk {s['risk']:6.1f}  P(collapse) {s['p_collapse']:.2f}  "
                    f"P(not placed) {s['p_place_fail']:.2f}  P(slip) {s['p_slip']:.2f}  P(tip) {s.get('p_tip', 0):.2f}  tower moves {s.get('disturbance_mm', 0):.1f}  "
                    f"push {s['peak_force_N']:.1f} N  pull {s['pull_force_N']:.1f} N"
                    + ("  touches a misplaced block" if s.get("hazard") else ""))
            EL.record("forecast", round=rnd, extracted=stacked, table={str(m): v for m, v in table.items()}, state=state_path.name, mode="two-step")
            ok = [m for m in order if go_ok(table[m], args)]
            while forced is None and op_order:
                # (operator, 2026-11-18: "I can guarantee that the following are safe ... start with order") the operator's next block,
                # by the marker named or the other end of its block, whatever the twin's ranking; the probe still has to confirm it loose
                want = op_order[0]
                bw = state["blocks"].get(str(want // 2))
                if bw is None or bw["layer"] >= ORIGINAL_LAYERS:  # taken out already (it stands on the robot's stacked top now)
                    log(f"  operator's order: marker {want}'s block is out of the original tower already: next")
                    op_order.pop(0)
                    continue
                pick = next((m for m in (want, want ^ 1) if m in table and table[m].get("valid")), None)
                if pick is None:
                    log(f"  operator's order: marker {want} is not within reach for both steps (nor its other end {want ^ 1}): skipped")
                    op_order.pop(0)
                    continue
                ok = [pick]
                log(f"  operator's order: marker {pick} next (vouched loose; the twin had risk {table[pick]['risk']:.0f}, P(collapse) "
                    f"{table[pick]['p_collapse']:.2f})")
                break
            if forced is not None and not ok and order:
                ok = order  # out of place: it is taken out anyway (the probe and the go rule after it still decide the push)
            if not ok:
                log("no block passes the go rule in the twin (collapse, placement, grip): stopping here rather than gamble")
                outcome = "no safe candidate"
                break
            marker = ok[0]
            b = state["blocks"][str(marker // 2)]
            why_r = r.get(marker, (False, ""))[1]
            grip = "fingers" if "finger push" in why_r else ("side" if "side grasp of the tool" in why_r else "axial")
            log(f"chosen: marker {marker} (layer {b['layer']}, slot {b['slot']})" + {"side": ", the tool gripped from its side",
                                                                                     "fingers": ", pushed with the closed fingers (no tool)"}.get(grip, ""))
        if marker is not None:
            EL.status("planning", f"marker {marker}: where and how to set it down on top (twin)", marker=marker)
            t0 = time.time()
            pc = finish_placement(lf_placing) if lf_placing is not None else plan_placement(pool, state, marker // 2, belief, args.forecast_particles, rng)
            if pc:
                log(f"  placing (twin, {time.time() - t0:.0f} s): layer {pc['layer']} slot {pc['slot']}: set down {pc['gap_mm']:.0f} mm from the "
                    f"neighbour, slid onto it and {pc['push_mm']:.0f} mm on; rests level {100 * pc['p_placed']:.0f} % (worst aim), neighbour moved "
                    f"{pc['neighbour_moved_mm']:.1f} mm ({len(pc['options'])} set-downs tried)")
        if pending:
            logf = EL.SESSION / f"two_step_m{marker}_finish_{time.strftime('%H%M%S')}.log"
            EL.status("extracting", f"marker {marker}: already out; grasp, pull and stack", marker=marker, last_phase="extracting")
            if not wait_cool_hand(log, args.hand_max):
                outcome = "stopped by the operator"
                break
            wait_for_quiet(log)
            before = set(auto.RUNS.glob("*"))
            proc = subprocess.Popen([PY, "-u", "franka/23_two_step.py", "--ip", "172.16.0.2", "--state", str(state_path), "--marker", str(marker),
                                     "--pull-only", "--no-neighbour-check", "--tool-grip", PULL_GRIP], cwd=ROOT, stdout=open(logf, "w"), stderr=subprocess.STDOUT)
            EL.watch_camera(proc, logf)
            text, rc = "tool returned\n" + logf.read_text(), proc.returncode
            go, checked, stop_now, block_no_go = True, True, None, False
        else:
            # ---- probe, holding the tool
            ddir = EL.SESSION / f"decision_m{marker}_{time.strftime('%H%M%S')}"
            logf = EL.SESSION / f"two_step_m{marker}_{time.strftime('%H%M%S')}.log"
            if not wait_cool_hand(log, args.hand_max):
                outcome = "stopped by the operator"
                break
            wait_for_quiet(log)
            EL.status("probing", f"marker {marker} (layer {b['layer']}): tool, probe 10 mm", marker=marker, last_phase="probing")
            before = set(auto.RUNS.glob("*"))
            proc = subprocess.Popen([PY, "-u", "franka/23_two_step.py", "--ip", "172.16.0.2", "--state", str(state_path), "--marker", str(marker),
                                     "--decision-dir", str(ddir), "--probe-mm", str(args.probe_mm), "--tool-grip", grip], cwd=ROOT, stdout=open(logf, "w"),
                                    stderr=subprocess.STDOUT, text=True)
            while not (ddir / "probe_done.json").exists() and proc.poll() is None:
                EL.watch_camera(proc, logf, until=lambda: True)
                time.sleep(1.0)
            if not (ddir / "probe_done.json").exists():
                text = logf.read_text()
                reason = next((ln.strip() for ln in reversed(text.splitlines()) if "Error" in ln), "see " + logf.name)
                log(f"  the robot process ended before the probe: {reason[-220:]}")
                new = sorted(set(auto.RUNS.glob("*")) - before)
                EL.recover(auto, text, state_path, marker, args.probe_mm, new[-1] if new else None, tower_pad=0.05, tool_grip=grip)  # 23_two_step plans with 5 cm
                # (operator, 2026-11-13) a failure of the setup (tool seen off in the hand, camera, timing reflex), not of the block: the tool is back
                # in its socket, so the next pick-up seats it again; the same block once more, then it is left out
                if setup_failure(text) and setup_retries.get(marker, 0) < 1:
                    setup_retries[marker] = setup_retries.get(marker, 0) + 1
                    log(f"  a setup failure, not the block: the tool is back in its socket; marker {marker} once more")
                else:
                    rejected.add(marker // 2)
                continue
            run = Path(json.loads((ddir / "probe_done.json").read_text())["run"])
            auto.sh([PY, "scripts/calibration_analyze_run.py", run], timeout=600)
            obs = (json.loads((run / "analysis.json").read_text()).get("contact_force_N") or 0.0) if (run / "analysis.json").exists() else 0.0
            out = pool.map(EL._replay_task, [(str(run), p) for p in belief.particles], chunksize=1)
            res = np.array([o[0] for o in out])
            if marker // 2 in OPERATOR_BLOCKS and res.min() > args.surprise and obs >= 0.05:
                hp = home_place(state, marker // 2)
                if hp and fit_block_deficit(pool, belief, run, hp[0], hp[1], log):
                    out = pool.map(EL._replay_task, [(str(run), p) for p in belief.particles], chunksize=1)
                    res = np.array([o[0] for o in out])
            meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
            dead = bool(meta.get("force_dead"))
            missed = dead or (obs < 0.05 and res.min() >= 100.0)
            if dead:
                # (2026-11-16) every wrench sample exactly zero: the robot's force estimate is dead, the probe says nothing. No model update, no
                # no-go; the tool goes back (no go) and the loop stops at the next round (dual.py now computes the wrench from the joint torques
                # when the robot's own estimate is zero, so this should not happen again)
                log(f"probe 10 mm: the force estimate read exactly zero in every sample: a sensor fault, not the block; the model is left as "
                    f"it was, marker {marker} is not a no-go; stopping after the tool is back")
                (EL.SESSION / "stop_request").write_text("force estimate dead in the probe of marker %d\n" % marker)
                res = np.full_like(res, 0.0)
            elif missed:
                # (2026-11-16, marker 17 with the side grip at layer 2: 0.00 N, residual 400) the rod touched nothing: no information about the
                # block; the model is not updated and the block is not marked no-go, only this choice is dropped for the session
                log(f"probe 10 mm: {obs:.2f} N, residual {res.min():.0f}: the rod did not touch the block; the model is left as it was, marker "
                    f"{marker} is left out for this session (not a no-go)")
                res = np.full_like(res, 0.0)
            else:
                belief.reweight(-0.25 * res, label=f"probe marker {marker}")
            if not missed:
                belief.resample(rng)
            belief.save(EL.BELIEF_FILE)  # the living model (or this session's original-model copy)
            belief.save(EL.SESSION / "belief.json")
            log(f"probe 10 mm: {obs:.2f} N; best particle residual {res.min():.1f}; belief effective size {belief.ess():.1f}")
            EL.record("probe", marker=marker, observed_force_N=obs, forecast_force_N=[], residual=res.tolist(), ess=belief.ess(), run=run.name)
            EL.status("deciding", f"marker {marker}: probe {obs:.2f} N; imagining push, pull and stack with the updated belief", marker=marker)
            # (operator, 2026-11-17: "it should get the best motion and placement from the simulation") the decision run also tries every
            # free slot on top and set-downs 0/8/11/15 mm from a single neighbour with the held slide; the best goes to the robot
            after = imagine(pool, state, [marker], belief, args.forecast_particles, rng)[marker]
            # (operator, 2026-11-17, marker 55: "very loose, I'm sure"; the probe met ~1 N, the twin expected ~0: residual 45) a marker the
            # operator vouches for is not stopped by a surprising probe alone; every other check still applies
            # (2026-12-13, marker 37: 0.58 N, residual 46, forecast risk 9.3 -> no go on the surprise alone; as 55 on 11-17) the surprise rule
            # is there for a block FIRMER than the model thinks; one looser than every particle expected is the safe side (the forecast
            # assumed it firmer): it does not stop the block
            tf = np.array([o[1] for o in out], float)
            looser = bool(np.isfinite(tf).any() and obs < np.nanmin(tf))
            if res.min() > args.surprise and looser:
                log(f"  the probe ({obs:.2f} N) is looser than every particle expected (twin {np.nanmin(tf):.2f}-{np.nanmax(tf):.2f} N): the surprise "
                    "does not count against it")
            go = bool(go_ok(after, args) and (res.min() <= args.surprise or marker in OPERATOR_GO or looser)) and not missed
            if marker // 2 in OPERATOR_BLOCKS and not missed and not go:
                # (operator, 2026-11-18) a vouched block: the operator's word stands for collapse and tower movement once the probe confirms
                # it loose; the push direction (tip) and the grip (slip) are still the twin's
                loose = obs <= OPERATOR_LOOSE_N
                go = bool(loose and after.get("valid") and after.get("p_tip", 0.0) <= args.go_tip and after.get("p_slip", 1.0) <= args.go_slip)
                log(f"  vouched by the operator: probe {obs:.2f} N {'confirms it loose' if loose else f'is MORE than {OPERATOR_LOOSE_N:.0f} N: not loose as expected'}"
                    f" -> {'GO on the operator word' if go else 'no go (ask the operator)'}")
                if not go:  # off the order for this session (not a no-go: the operator decides), the next one goes on
                    op_order = [x for x in op_order if x // 2 != marker // 2]
                    rejected.add(marker // 2)
            log(f"  after the update: risk {after.get('risk', float('nan')):.1f}, P(collapse) {after.get('p_collapse', 1):.2f}, "
                f"P(not placed) {after.get('p_place_fail', 1):.2f}, P(tip) {after.get('p_tip', 0):.2f}, tower moves {after.get('disturbance_mm', float('nan')):.1f} "
                f"(limit {args.go_move:.0f}) -> {'GO' if go else 'no go'}")
            # (2026-11-14, marker 84) only a no go for the BLOCK (collapse, tower movement, a surprising probe) keeps it out for good; a no go
            # for the placing on top (P(not placed)) depends on the top, which changes with every stacked block: it stays a candidate
            block_no_go = bool(not go and not missed and marker // 2 not in OPERATOR_BLOCKS and (after.get("p_collapse", 1) > args.go_collapse or after.get("disturbance_mm", 0) > args.go_move
                                           or after.get("p_slip", 1) > args.go_slip or (res.min() > args.surprise and not looser) or not after.get("valid")))
            EL.record("decision", marker=marker, go=go, forecast={k: v for k, v in after.items() if k != "runs"}, block_no_go=block_no_go)
            if block_no_go and args.model in ("live", "base") and res.min() < 800.0:  # (a probe whose replay failed for every particle says nothing)
                try:
                    known = json.loads(NO_GO_FILE.read_text())
                except (OSError, ValueError):
                    known = {"markers": [], "why": []}
                if marker not in known["markers"]:
                    known["markers"].append(marker)
                    known["why"].append(f"{time.strftime('%Y-%m-%d %H:%M')} {args.session}: no go after the probe ({obs:.2f} N, best residual {res.min():.1f})")
                    NO_GO_FILE.write_text(json.dumps(known, indent=1))
            (ddir / "decision.json").write_text(json.dumps(dict(go=go)))
            EL.status("extracting" if go else "returning the tool", f"marker {marker}: " + ("push 40 %, tool back, grasp, pull, stack" if go else "no go"),
                      marker=marker, last_phase="extracting" if go else "returning the tool")
            EL.watch_camera(proc, logf)
            text = logf.read_text()
            rc = proc.returncode
            # (operator, 2026-11-13) the look after the push saw a neighbour out of place: rescan, the twin decides, a neighbour that would drop
            # is taken out first (any direction), then the target
            checked = "neighbour check:" in text
            stop_now = None
            if go and rc == 0 and "NEIGHBOUR OUT:" in text:
                text, rc, state_path, state, dragged, stop_now = neighbours_out(marker, text, state_path, state)
                stacked.extend(dragged)
                if dragged:
                    EL.record("stacked", blocks=[int(x) for x in dragged], how="dragged neighbour")
                checked = True
            if stop_now:
                outcome = stop_now
                break
        # (operator, 2026-11-13: what went wrong today is handled here, not by hand) a failure after the push, before the grasp: the tool is in
        # its socket and the hand empty, the block 40 % out -> the second half again (fresh plan), twice at most; a failure after the block was
        # set down and let go -> the open hand lifted off and sent home; then the round goes on (rescan)
        retry_block = False
        for attempt in range(3):
            if rc == 0 or not go:
                break
            if attempt == 0 and not has_line(text, "place:") and "tool returned" not in text:  # (retries start with the tool in its socket)
                # (2026-11-13, marker 51) it stopped with the tool in the hand: in the 40 % push (here a false rod-tip reading, then no stroke) or
                # while putting the tool back. Back the rod out, put the tool back, then: pushed -> grasp, pull and stack; not pushed -> rescan,
                # and a setup failure gets the same block once more. Stops the driver (SystemExit) only if the tool cannot be put back.
                pushed = re.search(r"pushed \d+ % out", text) is not None  # 40 % down to 25 %
                log(f"  the robot stopped with the tool in the hand ({next((ln.strip() for ln in reversed(text.splitlines()) if 'Error' in ln), '?')[-160:]}): "
                    "backing out and putting the tool back")
                new = sorted(set(auto.RUNS.glob("*")) - before)
                EL.recover(auto, text, state_path, marker, args.probe_mm if pushed else 1000 * PUSH_FRACTION * 0.150, new[-1] if new else None, tower_pad=0.05,
                           tool_grip=grip)
                text += "\ntool returned"
                if not pushed:
                    if setup_failure(text) and setup_retries.get(marker, 0) < 1:
                        setup_retries[marker] = setup_retries.get(marker, 0) + 1
                        retry_block = True
                        log(f"  a setup failure before the push: rescan, then marker {marker} once more")
                    rc = 0  # handled: rescan and go on
                    break
                text += "\nplace: (the tool is back after the push)"
            if (has_line(text, "place:") or "tool returned" in text) and not has_line(text, "grasped:"):  # (2026-11-14: also a stop in the look after the push)
                log(f"  the robot stopped after the push, before the grasp ({next((ln.strip() for ln in reversed(text.splitlines()) if 'Error' in ln), '?')[-160:]}): "
                    f"grasp, pull and stack again (attempt {attempt + 1})")
                cmd = [PY, "-u", "franka/23_two_step.py", "--ip", "172.16.0.2", "--state", str(state_path), "--marker", str(marker), "--pull-only",
                       "--tool-grip", PULL_GRIP] + \
                    (["--no-neighbour-check"] if checked else [])
                if "not where it should be" in text or "not seen from above" in text:
                    # (2026-11-17) the pushed block is not where the push should have left it (it may have tipped): a fresh scan first, and
                    # the grasp planned from it, as it lies
                    tag += 1
                    s1_path, _ = EL.real_scan(auto, state_path, tag, args.min_twist, pushed={marker // 2})
                    if s1_path is not None:
                        carry_missed(state_path, s1_path)
                        s1 = json.loads(s1_path.read_text())
                        tilt = tipped(s1, marker // 2)
                        log(f"  rescan: the pushed block is {'tipped %.0f deg' % tilt if tilt else 'level'}: grasp it as the scan shows it")
                        state_path, state = s1_path, s1
                        cmd = [PY, "-u", "franka/23_two_step.py", "--ip", "172.16.0.2", "--state", str(state_path), "--marker", str(marker),
                               "--pull-only", "--no-neighbour-check", "--tool-grip", PULL_GRIP] + (["--tipped"] if tilt else [])
            elif has_line(text, "lowered:") and "STACKED" not in text:
                log("  the robot stopped after the block was let go on top: pushing it in, aligning it and onto its neighbour, then home")
                cmd = finish_place_cmd(text, state_path, marker)
            else:
                break
            if "gripper" in (last_err_text := next((ln for ln in reversed(text.splitlines()) if "Error" in ln), "")) and \
                    ("hot" in last_err_text or "answer" in last_err_text):
                # (2026-11-17) the hand was too hot to grasp, or dropped off: the operator cools it (Desk power off/on), then the retry
                if not wait_cool_hand(log, args.hand_max):
                    break
            logf = EL.SESSION / f"two_step_m{marker}_retry{attempt + 1}_{time.strftime('%H%M%S')}.log"
            last_err = next((ln.strip() for ln in reversed(text.splitlines()) if "Error" in ln), None)
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=open(logf, "w"), stderr=subprocess.STDOUT)
            EL.watch_camera(proc, logf)
            text, rc = logf.read_text(), proc.returncode
            checked = checked or "neighbour check:" in text
            if rc == 0 and "NEIGHBOUR OUT:" in text:
                text, rc, state_path, state, dragged, stop_now = neighbours_out(marker, text, state_path, state)
                stacked.extend(dragged)
                if dragged:
                    EL.record("stacked", blocks=[int(x) for x in dragged], how="dragged neighbour")
                checked = True
                if stop_now:
                    break
            err = next((ln.strip() for ln in reversed(text.splitlines()) if "Error" in ln), None)
            if rc != 0 and err is not None and err == last_err:
                # (operator, 2026-11-13: no wasted retries) the same failure from the same view: another try sees the same; the rescan and a
                # fresh plan of this block (it is pushed less than needed? the next push only adds what is missing) is the way on
                log("  the same failure again: not retrying it; rescan and plan this block afresh")
                break
            if "--recover-home" in cmd and rc == 0:
                text += "\nTWO-STEP DONE (recovered after the block was let go)"
        if stop_now:
            outcome = stop_now
            break
        done = rc == 0 and "TWO-STEP DONE" in text
        if rc != 0 and go and (has_line(text, "place:") or "tool returned" in text) and not has_line(text, "grasped:"):
            # failed before the grasp: the tool is in its socket and the hand empty, the block sticks out. Safe to go on here (no wrapper restart):
            # rescan, then the same block once more with a fresh plan from where it really is
            log("  stopped before the grasp, tool in its socket, hand empty: back above the socket, rescan and plan this block once more")
            pre = EL.robot_sh([PY, "franka/21_calibrate.py", "--ip", "172.16.0.2", "--state", str(state_path), "--go-pre"])
            if pre.returncode != 0:  # within the box's 6 cm above the top: lift straight up, then home in the gripper world
                pre = EL.robot_sh([PY, "franka/23_two_step.py", "--ip", "172.16.0.2", "--state", str(state_path), "--marker", str(marker), "--recover-home"])
            if pre.returncode != 0:
                raise SystemExit("the empty hand could not be brought above the socket: stopping\n" + pre.stdout[-300:])
            rc = 0
            if setup_retries.get(marker, 0) < 1:
                setup_retries[marker] = setup_retries.get(marker, 0) + 1
                retry_block = True
        if rc != 0:
            reason = next((ln.strip() for ln in reversed(text.splitlines()) if "Error" in ln), "see " + logf.name)
            log(f"  the robot process stopped: {reason[-260:]}")
            log("  STOPPING: check the robot and the tower (the hand may hold the tool or a block); the log says where it stopped")
            outcome = "robot stopped"
            break
        if go and not done and "FINISHED PLACING" in text:
            log("  the placement was finished after the stop (pushed in, aligned, confirmed): the scan counts it")
        elif go and not done:
            log("  the sequence ended without stacking (see the log)")
        # ---- rescan (after a stack, and after a no-go: the probe moved the tower)
        tag += 1
        # (operator, 2026-11-14: "it accounted for newly stacked layer in the planner while scanning, right?") the scan plans its views and
        # paths with the NEWEST state file (14_capture_scan --from-state): that was the scan before this block was stacked, one layer short.
        # The block is first recorded where it was set down, as the newest state, so the scan plans with the stacked tower.
        if go and has_line(text, "place:") and str(marker // 2) in state["blocks"]:
            pred = json.loads(json.dumps(state))
            if record_placed(pred, marker // 2, text, "set down by the robot (recorded before the rescan, for its planning)"):
                k = int(re.search(r"(\d+)", auto.latest_state().name).group(1)) + 1
                pred_path = auto.STATES / f"state_{k:03d}.json"
                pred["notes"] = [*pred.get("notes", []), f"marker {marker}'s block at its placed pose, before the rescan (planning only)"]
                pred_path.write_text(json.dumps(pred, indent=1))
                log(f"  the stacked block is in the scan's tower model ({pred_path.name})")
        wait_for_quiet(log)
        new_path, problems = EL.real_scan(auto, state_path, tag, args.min_twist, pushed={marker // 2})
        if new_path is None:
            if scan_hiccup():
                # (2026-11-14 12:00: another user's 8 processes loaded the machine; the scan's first leg stopped on a timing reflex and the run
                # ended as 'no scan' with the tower intact) a robot hiccup: the wrapper restarts with a fresh scan after its hand and tool checks
                log("the scan stopped on a timing reflex (machine load), not on the tower: stopping for a restart")
                outcome = "robot stopped (timing reflex in the scan)"
            else:
                log("no usable scan: the tower may have collapsed; stopping")
                outcome = "no scan"
            break
        new = json.loads(new_path.read_text())
        gone = {int(k) for k in state["blocks"]} - {int(k) for k in new["blocks"]}
        nb = new["blocks"].get(str(marker // 2))
        placed = re.search(r"place: layer (\d+) slot (\d)[^\n]*centre \[([-\d.]+), ([-\d.]+), ([-\d.]+)\] mm", text)
        if go and done and nb is None and gone == {marker // 2} and placed:
            # (operator, 2026-11-13, marker 59) the robot stacked it, the rest of the tower is all there, only this block is not in the scan: the
            # scan missed it on top (it was there). Record it at the placed pose, so the next carry does not aim into its slot.
            L, S = int(placed.group(1)), int(placed.group(2))
            mates = [x for x in new["blocks"].values() if x["layer"] == L] or [x for x in new["blocks"].values() if x["layer"] % 2 == L % 2]
            nb = {**mates[0], "sticker_ids": [marker - marker % 2, marker - marker % 2 + 1], "scene_block": f"block_{L:02d}_{S}", "layer": L,
                  "slot": S, "position_base_m": [float(placed.group(k)) / 1000 for k in (3, 4, 5)], "roll_deg": 0.0, "pitch_deg": 0.0,
                  "confidence": "placed", "observations": 0, "markers_seen": [], "note": "stacked by the robot, missed by the scan"}
            new["blocks"][str(marker // 2)] = nb
            new_path.write_text(json.dumps(new, indent=1))
            gone = set()
            log(f"  the scan missed marker {marker}'s block on top: recorded at its placed pose (layer {L} slot {S})")
        top_before = max(x["layer"] for x in state["blocks"].values())
        moved_up = nb is not None and nb["layer"] >= top_before
        log(f"  scan: blocks missing {sorted(gone)}; marker {marker}'s block is in layer {None if nb is None else nb['layer']}; problems {problems}")
        EL.record("extraction", marker=marker, completed=bool(done), gone=sorted(gone), stacked_layer=None if nb is None else nb["layer"], problems=problems)
        if gone - {marker // 2}:
            log(f"blocks missing after the round ({sorted(gone)}): the tower collapsed or was disturbed; stopping")
            outcome = "collapse"
            state_path, state = new_path, new
            break
        # (2026-12-13) original-tower blocks that the pull brought out onto the robot's stack with the target (found in this same scan)
        carried = [int(k) for k, bb in new["blocks"].items() if int(k) != marker // 2 and bb["layer"] >= ORIGINAL_LAYERS
                   and k in state["blocks"] and state["blocks"][k]["layer"] < ORIGINAL_LAYERS]
        if go and moved_up:
            stacked.append(marker // 2)
            EL.record("stacked", blocks=[int(marker // 2)], how="two-step", marker=int(marker))
            log(f"STACKED: marker {marker} is now on top (layer {nb['layer']}); {before_run + len(stacked)} of {args.max_blocks} so far in this session")
            # (operator, 2026-12-13: marker 50's pull brought block 29 out on top of it; both were set down together, 29 lying across 50)
            # blocks carried out with the target: on the robot's stack now, in the original tower before. From this very scan (no other):
            # each is lifted off by an end and set down in a free top slot (--restack), recorded where it was put; then the target's own
            # placement is finished if it could not be confirmed under it
            for cb in carried:
                cbb = new["blocks"][str(cb)]
                log(f"  block {cb} (markers {'/'.join(map(str, cbb.get('sticker_ids', [])))}) came out with marker {marker} and lies on the stack "
                    f"(layer {cbb['layer']}, turned {cbb.get('yaw_deg', 0.0):.0f} deg): lifting it off and setting it down in a free top slot")
                EL.status("extracting", f"block {cb}: carried out with marker {marker}: restack", marker=marker, last_phase="extracting")
                rlog = EL.SESSION / f"restack_b{cb}_{time.strftime('%H%M%S')}.log"
                wait_for_quiet(log)
                proc = subprocess.Popen([PY, "-u", "franka/23_two_step.py", "--ip", "172.16.0.2", "--state", str(new_path), "--restack", str(cb)],
                                        cwd=ROOT, stdout=open(rlog, "w"), stderr=subprocess.STDOUT)
                EL.watch_camera(proc, rlog)
                rtext = rlog.read_text()
                if proc.returncode != 0 or "RESTACK DONE" not in rtext:
                    err = next((ln.strip() for ln in reversed(rtext.splitlines()) if "Error" in ln), "see " + rlog.name)
                    log(f"  STOPPING: block {cb} could not be restacked ({err[-200:]}); it lies on the stack (operator)")
                    outcome = "carried block: could not be restacked"
                    break
                if record_placed(new, cb, rtext, f"carried out with marker {marker}, restacked by the robot"):
                    new_path.write_text(json.dumps(new, indent=1))
                stacked.append(cb)
                EL.record("stacked", blocks=[int(cb)], how="carried along, restacked", marker=int(marker))
                log(f"STACKED: block {cb} (carried along) set down {'but NOT confirmed' if 'not confirmed' in rtext else 'and confirmed'}; "
                    f"{before_run + len(stacked)} of {args.max_blocks} so far in this session")
            if carried and outcome != "carried block: could not be restacked" and "NOT confirmed" in text:
                # the target was set down under the carried block: push it in, align and confirm now that it is free
                cmd_f = finish_place_cmd(text, new_path, marker)
                flog = EL.SESSION / f"finish_m{marker}_{time.strftime('%H%M%S')}.log"
                wait_for_quiet(log)
                proc = subprocess.Popen(cmd_f, cwd=ROOT, stdout=open(flog, "w"), stderr=subprocess.STDOUT)
                EL.watch_camera(proc, flog)
                ftext = flog.read_text()
                fin = "FINISHED PLACING" in ftext and "NOT confirmed" not in ftext
                log(f"  marker {marker}'s own placement finished now that it is free: {'confirmed' if fin else 'not confirmed (see ' + flog.name + ')'}")
                if proc.returncode != 0:
                    outcome = "carried block: the target's placement could not be finished"
            if outcome.startswith("carried block"):
                state_path, state = new_path, new
                break
        elif go and carried:
            log(f"  blocks {carried} came out with marker {marker} onto the stack, but marker {marker} itself is not on top: stopping for the operator")
            outcome = "carried block: the target is not on the stack"
            state_path, state = new_path, new
            break
        elif go and retry_block:
            pass  # a setup failure before the push: the same block again after this rescan
        elif go:
            rejected.add(marker // 2)
        elif block_no_go or (not pending and locals().get("missed")):
            rejected.add(marker // 2)
        if not go and forced is not None:
            # an out-of-place block with a no go after its probe: it would be found out of place again every round
            log(f"  the out-of-place block (marker {marker}) has a no go: stopping for the operator")
            prev_state = state
            state_path, state = new_path, new
            outcome = "dragged neighbour: no go for the out-of-place block"
            break
        prev_state = state
        state_path, state = new_path, new
        EL.status("round done", f"{len(stacked)} blocks pulled and stacked", extracted=stacked)
    pool.close()
    (EL.SESSION / "summary.json").write_text(json.dumps(dict(session=args.session, mode="two-step", stacked=stacked, count=len(stacked), outcome=outcome), indent=1))
    if outcome == "stopped" and before_run + len(stacked) >= args.max_blocks:
        outcome = f"max blocks ({args.max_blocks}) reached"  # (2026-11-17) the wrapper does not restart for more
    log(f"finished: {len(stacked)} blocks pulled and stacked, outcome '{outcome}'")
    EL.status("finished", f"{len(stacked)} blocks pulled and stacked, outcome '{outcome}'", extracted=stacked, outcome=outcome)


if __name__ == "__main__":
    main()
