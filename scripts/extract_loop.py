"""Closed-loop block extraction: scan, imagine, probe, update, extract, count.

    python scripts/extract_loop.py --state results/calibration/states/state_136.json --session s1 --simulate          # the twin is the tower
    python scripts/extract_loop.py --state results/calibration/states/state_136.json --session r1 --reach results/extraction/reach_state_136.log   # real robot

One round:
  1. (real) scan the tower and reconstruct it (``calibration_auto.rescan``), check it; the state replaces the old one. The count of extracted blocks
     is the number of rounds whose extraction left the tower standing.
  2. IMAGINE: for every reachable block of layers ``--layer-min``..``--layer-max`` the calibrated twin (a few particles of the belief) pushes the block
     out as the robot would (slow, then three times faster after half way) and the end state is judged (``fr_jenga.extraction``). The block
     with the lowest risk is chosen; if even that one is predicted to collapse the tower with probability above ``--stop-collapse`` the run ends.
  3. PROBE: a 10 mm push of the chosen block on the real tower. Each particle of the belief is scored by how well it reproduces the observed
     force and block motions; the belief is re-weighted (and resampled).
  4. DECIDE: the extraction is forecast again with the updated belief; it goes ahead only if the forecast collapse, force-limit and
     not-removed probabilities are small and some particle reproduces the probe (the model is not surprised). Otherwise the block is rejected for
     this tower and the next round picks again.
  5. EXTRACT: ``franka/21_calibrate.py --extract``. Then the next round starts with a scan.
Everything goes to results/extraction/<session>/ (log.jsonl, belief.json, summary.json). ``--simulate`` replaces the robot and camera by a hidden
"true" particle of the same twin, so the loop and the belief update can be tested and evaluated offline.
"""
import argparse
import copy
import json
import math
import re
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from fr_jenga import extraction as X  # noqa: E402
from fr_jenga.survey import SurveyConfig  # noqa: E402

BASE = SurveyConfig.from_dict(json.loads((ROOT / "configs/survey-real.json").read_text())).scene
FIT = ROOT / "results/calibration/fit/fit_position_all/best.json"
SESSION = None
BELIEF_FILE = None
LAST_FAILURE_WAS_CAMERA = False


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(SESSION / "run.log", "a") as f:
        f.write(line + "\n")


def record(event, **kw):
    with open(SESSION / "log.jsonl", "a") as f:
        f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), event=event, **kw)) + "\n")


# ----------------------------------------------------------------- pool tasks
def _imagine_task(a):
    state, marker, particle, kw = a
    try:
        r = X.imagine(state, marker, particle, BASE, **kw)
        r.pop("poses", None)
        return r
    except Exception as exc:  # a failed imagination counts as no forecast
        print(f"  imagination failed for marker {marker}: {type(exc).__name__}: {exc}", flush=True)
        return None


def _replay_task(a):
    run, particle = a
    import calibration_fit_cma as fit

    fit.KEY = "position"
    try:
        res = fit.replay(Path(run), particle.globals, particle.deficits)
        return fit.residual(res), res["force"], res["force_real"]
    except Exception as exc:
        print(f"  replay failed: {type(exc).__name__}: {exc}", flush=True)
        return 800.0, float("nan"), float("nan")


def forecast(pool, state, markers, belief, k, rng, **kw):
    """Weighted outcome statistics of each marker over ``k`` particles of the belief (one extraction simulation per marker and particle)."""
    idx = belief.pick(k, rng)
    jobs = [(state, m, belief.particles[i], dict(mode="extract", **kw)) for m in markers for i in idx]
    out = pool.map(_imagine_task, jobs, chunksize=1)
    table = {}
    for j, m in enumerate(markers):
        rs = out[j * len(idx):(j + 1) * len(idx)]
        stats = X.summarize(rs, belief.weights[idx])
        stats["runs"] = [None if r is None else {k_: r[k_] for k_ in ("peak_force_N", "removed", "collapsed", "max_shift_mm", "max_tilt_deg", "max_drop_mm", "disturbance")} for r in rs]
        table[m] = stats
    return table


# ----------------------------------------------------------------- candidates
def reachable_from_log(path):
    return reachable_from_log_text(Path(path).read_text())


def reachable_from_log_text(text):
    m = re.findall(r"pushable: \[([0-9, ]*)\]", text)
    return {int(x) for x in m[-1].split(",") if x.strip()} if m else None


def candidates(state, rejected, reach, layer_min, layer_max):
    out = []
    for n, b in state["blocks"].items():
        if not layer_min <= b["layer"] <= layer_max or int(n) in rejected:
            continue
        m = X.front_marker(b)
        if m is None or (reach is not None and m not in reach):
            continue
        out.append(m)
    return sorted(out)


def ranked(table):
    return sorted((m for m, s in table.items() if s.get("valid")), key=lambda m: table[m]["risk"])


def describe(state, m, s):
    b = state["blocks"][str(m // 2)]
    return (f"marker {m:3d} block {m // 2:2d} layer {b['layer']:2d} slot {b['slot']}: risk {s['risk']:6.1f}  P(collapse) {s['p_collapse']:.2f}  "
            f"P(force>{X.FORCE_WARN:.0f} N) {s['p_force_over']:.2f}  P(not out) {s['p_not_removed']:.2f}  disturbance {s['disturbance_mm']:5.1f}  peak {s['peak_force_N']:5.1f} N")


# ----------------------------------------------------------------- simulated tower
class SimTower:
    """The hidden 'real' tower of ``--simulate``: the twin under one particle the belief does not know."""

    def __init__(self, particle):
        self.particle = particle

    def probe(self, state, marker, mm):
        r = X.imagine(state, marker, self.particle, BASE, mode="probe", probe_mm=mm)
        return r

    def extract(self, state, marker):
        r = X.imagine(state, marker, self.particle, BASE, mode="extract", want_poses=True)
        new = copy.deepcopy(state)
        new["blocks"].pop(str(marker // 2), None)
        for n, p in r.get("poses", {}).items():
            blk = new["blocks"].get(str(n))
            if blk:
                blk["position_base_m"], blk["yaw_deg"] = p[:3], p[3]
                blk["roll_deg"] = blk["pitch_deg"] = 0.0
        new["missing_blocks"] = sorted(set(range(54)) - {int(k) for k in new["blocks"]})
        return r, new


def sim_loglik(belief, state, marker, observed, pool, mm):
    """Log-likelihood of the simulated probe under every particle (the same residual as the calibration fit, tempered by 0.25)."""
    jobs = [(state, marker, p, dict(mode="probe", probe_mm=mm)) for p in belief.particles]
    out = pool.map(_imagine_task, jobs, chunksize=1)
    ll, res = [], []
    layer = state["blocks"][str(marker // 2)]["layer"]
    near = {nm for nm in observed["displacements_mm"] if abs(int(nm.split("_")[1]) - layer) <= 2}  # the blocks the cameras can see move: this layer and two either side
    for r in out:
        if r is None:
            ll.append(-200.0)
            res.append(800.0)
            continue
        rf = (r["force_N"] - observed["force_N"]) / (0.5 + 0.1 * abs(observed["force_N"]))
        rd = [(r["displacements_mm"][nm] - observed["displacements_mm"][nm]) / 0.8 for nm in near if nm in r["displacements_mm"] and abs(observed["displacements_mm"][nm]) < 1e3]
        v = min(rf * rf, 400.0) + (min(float(np.mean(np.square(rd))), 400.0) if rd else 0.0)
        res.append(v)
        ll.append(-0.25 * v)
    return np.array(ll), np.array(res), out


# ----------------------------------------------------------------- real robot
def real_modules():
    import calibration_auto as auto

    auto.LOG = SESSION / "robot.log"
    return auto


def real_scan(auto, state_path, tag, min_twist, pushed=()):
    """Scan, reconstruct and check; returns (new state path, problems)."""
    scan_state = auto.rescan(tag, state_path)
    if scan_state is None:
        return None, ["no usable scan"]
    problems = [p for p in auto.check_tower(state_path, scan_state, set(pushed), min_twist)
                if not p.startswith(("missing blocks", "only "))]  # extracted blocks are expected to be missing; the driver compares the block sets itself
    k = int(re.search(r"(\d+)", auto.latest_state().name).group(1)) + 1
    nxt = auto.STATES / f"state_{k:03d}.json"
    nxt.write_text(scan_state.read_text())
    return nxt, problems


def real_probe(auto, state_path, marker, mm):
    """The calibration cycle for one 10 mm push (tool picked up and put back, analysis, updated state); returns (run dir, new state path) or None."""
    before = auto.latest_state()
    r = auto.sh([sys.executable, "scripts/calibration_cycle.py", "--state", state_path, "--marker", marker, "--push-mm", mm], timeout=1500)
    (SESSION / f"probe_m{marker}.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
    new = auto.latest_state()
    if new == before or "pushed block" not in r.stdout:
        text = r.stdout + r.stderr
        auto.log("probe failed:\n" + text[-700:])
        heavy = "aborted: push" in text
        back = auto.sh([sys.executable, "franka/21_calibrate.py", "--ip", "172.16.0.2", "--state", state_path] +
                       (["--retreat", f"{marker}:{mm}"] if heavy else ["--return-tool"]), timeout=900)
        auto.log("  " + (back.stdout.strip().splitlines() or ["(no output)"])[-1])
        if back.returncode != 0:
            raise SystemExit("the tool could not be put back: stopping\n" + back.stdout[-400:] + back.stderr[-300:])
        return None
    if "TOOL-RETURN-FAILED" in r.stdout:
        back = auto.sh([sys.executable, "franka/21_calibrate.py", "--ip", "172.16.0.2", "--return-tool", "--state", new], timeout=900)
        if back.returncode != 0:
            raise SystemExit("the tool could not be put back: stopping")
    run = sorted(auto.RUNS.glob("*"))[-1]
    return run, new


def recover(auto, text, state_path, marker, mm, run_dir=None):
    """After a robot process ended with the tool possibly in the hand: back the rod out (along the logged push if there is one, else along the
    re-planned line with the tip offset the run used), then put the tool back. Stops the driver if the tool cannot be put back."""
    tip = re.findall(r"([+-]\d+\.\d) mm / ([+-]\d+\.\d) mm off", text)
    if run_dir is not None and (run_dir / "push.csv").exists() and "aborted" in text:  # first out of the tower along the push that was executed
        back = auto.sh([sys.executable, "franka/21_calibrate.py", "--ip", "172.16.0.2", "--state", state_path, "--retreat-log", run_dir / "push.csv"], timeout=900)
        auto.log("  retreat along the log: " + (back.stdout.strip().splitlines() or ["(no output)"])[-1])
    # where the robot process stopped: in experiment() the hand is at the tower (back out first), in step2_tool()/step4_return() at the tool stand
    at_tower = "in experiment" in text and not any(k in text for k in ("in step4_return", "in insert_straight"))
    if at_tower:
        # then along the approach line out of the padded tower zone (the tool return cannot plan from inside it), and the tool back
        back = auto.sh([sys.executable, "franka/21_calibrate.py", "--ip", "172.16.0.2", "--state", state_path, "--retreat", f"{marker}:{max(mm, 10.0):g}"] +
                       (["--tip-cam-mm", f"{tip[-1][0]},{tip[-1][1]}"] if tip else []), timeout=900)
        auto.log("  retreat: " + (back.stdout.strip().splitlines() or ["(no output)"])[-1])
        if back.returncode == 0:
            return
    back = auto.sh([sys.executable, "franka/21_calibrate.py", "--ip", "172.16.0.2", "--state", state_path, "--return-tool"], timeout=900)
    auto.log("  " + (back.stdout.strip().splitlines() or ["(no output)"])[-1])
    if back.returncode != 0:
        raise SystemExit("the tool could not be put back: stopping\n" + back.stdout[-400:] + back.stderr[-300:])


def real_probe_hold(auto, state_path, marker, mm):
    """Probe in a robot process that keeps the tool (``21_calibrate.py --probe-extract``): returns (run, new state path, handle) once the probe is
    analysed, or None after a failure (the tool put back). The handle is answered with ``release``."""
    ddir = SESSION / f"decision_m{marker}_{time.strftime('%H%M%S')}"
    logf = SESSION / f"probe_extract_m{marker}_{time.strftime('%H%M%S')}.log"
    before = set(auto.RUNS.glob("*"))
    proc = subprocess.Popen([sys.executable, "-u", "franka/21_calibrate.py", "--ip", "172.16.0.2", "--state", str(state_path), "--probe-extract",
                             f"{marker}:{mm}:4.0", "--decision-dir", str(ddir)], cwd=ROOT, stdout=open(logf, "w"), stderr=subprocess.STDOUT, text=True)
    while not (ddir / "probe_done.json").exists():
        if proc.poll() is not None:
            text = logf.read_text()
            global LAST_FAILURE_WAS_CAMERA
            LAST_FAILURE_WAS_CAMERA = any(k in text for k in ("camera delivered no new frame", "Frame didn't arrive", "No RealSense camera"))
            auto.log("probe failed:\n" + text[-700:])
            new = sorted(set(auto.RUNS.glob("*")) - before)
            recover(auto, text, state_path, marker, mm, new[-1] if new else None)
            return None
        time.sleep(1.0)
    run = Path(json.loads((ddir / "probe_done.json").read_text())["run"])
    auto.sh([sys.executable, "scripts/calibration_analyze_run.py", run], timeout=600)
    k = int(re.search(r"(\d+)", auto.latest_state().name).group(1)) + 1
    out = auto.STATES / f"state_{k:03d}.json"
    r = auto.sh([sys.executable, "scripts/calibration_update_state.py", run, out], timeout=600)
    held = (proc, ddir, logf, state_path)  # the state the robot process planned with: a recovery must re-plan from the same one
    if not out.exists() or not (run / "analysis.json").exists():
        auto.log("the probe could not be analysed:\n" + r.stdout[-300:] + r.stderr[-300:])
        release(auto, held, False, state_path, marker, mm)
        return None
    return run, out, held


def release(auto, held, go, state_path, marker, mm):
    """Answer the robot process that holds the tool: extract (go) or put the tool back. Waits until it is done; returns True if the extraction
    ran to the end. On a failure the rod is backed out and the tool put back."""
    proc, ddir, logf, robot_state = held
    (ddir / "decision.json").write_text(json.dumps(dict(go=bool(go))))
    try:
        proc.wait(timeout=1800)
    except subprocess.TimeoutExpired:
        raise SystemExit("the robot process did not finish within 30 minutes: stopping (check the robot)")
    text = logf.read_text()
    ok = proc.returncode == 0 and (not go or "EXTRACTION DONE" in text)
    if not ok:
        auto.log(("extraction" if go else "tool return") + " failed:\n" + text[-800:])
        runs = sorted(auto.RUNS.glob("*"))
        recover(auto, text, robot_state, marker, 0.0 if not go else 1000 * (X.BLOCK_LENGTH + X.OVERSHOOT), runs[-1] if runs else None)
    return ok and go


def real_extract(auto, state_path, marker):
    """Push the block out. Returns True if the push ran to the end; on a stop the rod is backed out along the logged path and the tool put back."""
    before = set(auto.RUNS.glob("*"))
    r = auto.sh([sys.executable, "franka/21_calibrate.py", "--ip", "172.16.0.2", "--state", state_path, "--extract", marker], timeout=1800)
    (SESSION / f"extract_m{marker}.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
    if r.returncode == 0:
        return True
    auto.log("extraction stopped:\n" + (r.stdout + r.stderr)[-800:])
    new = sorted(set(auto.RUNS.glob("*")) - before)
    if new and (new[-1] / "push.csv").exists() and "aborted" in (r.stdout + r.stderr):
        back = auto.sh([sys.executable, "franka/21_calibrate.py", "--ip", "172.16.0.2", "--state", state_path, "--retreat-log", new[-1] / "push.csv"], timeout=900)
        auto.log("  retreat: " + (back.stdout.strip().splitlines() or ["(no output)"])[-1])
    back = auto.sh([sys.executable, "franka/21_calibrate.py", "--ip", "172.16.0.2", "--state", state_path, "--return-tool"], timeout=900)
    auto.log("  " + (back.stdout.strip().splitlines() or ["(no output)"])[-1])
    if back.returncode != 0:
        raise SystemExit("the tool could not be put back: stopping\n" + back.stdout[-400:] + back.stderr[-300:])
    return False


def approval(stage, rounds_done, args):
    """Wait until the operator creates <session>/approve_<stage> (only in the first ``--approve-rounds`` rounds of a real run)."""
    if args.simulate or rounds_done >= args.approve_rounds:
        return
    flag = SESSION / f"approve_{stage}"
    log(f"WAITING for approval of the {stage}: create {flag}")
    while not flag.exists():
        time.sleep(5)
    flag.unlink()
    log(f"approved: {stage}")


# ----------------------------------------------------------------- main
def main():
    global SESSION, BELIEF_FILE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--simulate", action="store_true", help="the hidden twin particle is the tower (no robot, no camera)")
    ap.add_argument("--truth-seed", type=int, default=999)
    ap.add_argument("--truth-fit", action="store_true", help="simulate: the true tower is exactly the fitted model (the belief is then well calibrated)")
    ap.add_argument("--particles", type=int, default=16)
    ap.add_argument("--forecast-particles", type=int, default=4)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--max-extractions", type=int, default=54)
    ap.add_argument("--probe-mm", type=float, default=10.0)
    ap.add_argument("--layer-min", type=int, default=3)
    ap.add_argument("--layer-max", type=int, default=16)
    ap.add_argument("--reach", help="log of 'franka/21_calibrate.py --plan-only --stroke-mm 158' (pushable markers)")
    ap.add_argument("--stop-collapse", type=float, default=0.5, help="end the run when the best candidate's forecast collapse probability is above this")
    ap.add_argument("--go-collapse", type=float, default=0.2)
    ap.add_argument("--go-force", type=float, default=0.2)
    ap.add_argument("--go-not-removed", type=float, default=0.35)
    ap.add_argument("--surprise", type=float, default=25.0, help="reject a block if no particle reproduces its probe better than this residual")
    ap.add_argument("--min-twist", type=float, default=30.0, help="real: largest allowed twist of the tower body, degrees")
    ap.add_argument("--scan-tag", type=int, default=300)
    ap.add_argument("--no-probe", action="store_true", help="skip the probe (ablation: extract on the prior forecast)")
    ap.add_argument("--no-update", action="store_true", help="probe, but do not update the belief (ablation)")
    ap.add_argument("--rescan-first", action="store_true")
    ap.add_argument("--hold-tool", action=argparse.BooleanOptionalAction, default=True, help="real: keep the tool in the hand between the probe and the extraction")
    ap.add_argument("--extracted", type=int, nargs="*", default=[], help="blocks already extracted in this tower (when a run is continued)")
    ap.add_argument("--forecast-cache", help="log.jsonl of an earlier session on the same scan: reuse its first-round forecast")
    ap.add_argument("--extract-now", type=int, help="real: extract this marker in the first round without imagining the others or probing it (it was probed before)")
    ap.add_argument("--never-stop", action="store_true", help="never end the run on a forecast: when every block was rejected, extract the lowest-risk one; only a collapse (or no candidate at all) ends it")
    ap.add_argument("--approve-rounds", type=int, default=1, help="real: in the first N rounds wait for the operator before the probe and before the extraction (touch <session>/approve_probe or approve_extract)")
    args = ap.parse_args()
    SESSION = ROOT / "results/extraction" / args.session
    SESSION.mkdir(parents=True, exist_ok=True)
    BELIEF_FILE = SESSION / "belief.json"
    rng = np.random.default_rng(1)
    state_path = Path(args.state)
    state = json.loads(state_path.read_text())
    belief = Belief_load_or_new(args)
    reach = reachable_from_log(args.reach) if args.reach else None
    truth = None
    auto = None
    if args.simulate:
        t = X.Belief.from_fit(FIT, n=2, seed=args.truth_seed).particles[0 if args.truth_fit else 1]
        truth = SimTower(t)
        (SESSION / "truth.json").write_text(json.dumps(dict(globals=t.globals, deficits=t.deficits), indent=1))
    else:
        auto = real_modules()
    log(f"start: {'SIMULATION' if args.simulate else 'REAL ROBOT'}, state {state_path.name}, {len(state['blocks'])} blocks, session {args.session}, reachable markers {None if reach is None else len(reach)}")
    pool = Pool(args.workers)
    rejected, extracted, tag = set(), list(args.extracted), args.scan_tag
    probe_failures = 0
    retry_table = None
    outcome = "stopped"
    if not args.simulate and args.rescan_first:
        r = auto.sh([sys.executable, "franka/21_calibrate.py", "--ip", "172.16.0.2", "--go-pre", "--state", state_path], timeout=900)
        if r.returncode != 0:  # first: the arm may be parked inside the padded zone of the tower; this move is planned without the padding
            log("could not move above the tool socket:\n" + r.stdout[-600:] + r.stderr[-600:])
            return
        r = auto.sh([sys.executable, "franka/21_calibrate.py", "--ip", "172.16.0.2", "--check-tool", "--state", state_path], timeout=600)
        log("tool check: " + (r.stdout.strip().splitlines() or ["(no output)"])[-1])
        if r.returncode != 0:
            log(("the tool is not in its socket" if r.returncode == 3 else "the tool check failed") + ": stopping\n" + r.stdout[-300:] + r.stderr[-400:])
            return
        tag += 1
        state_path, problems = real_scan(auto, state_path, tag, args.min_twist, pushed=range(54))  # the tower was rebuilt: every block may have moved, only the absolute checks count
        if state_path is None or problems:
            log(f"first scan: {problems}")
            return
        state = json.loads(state_path.read_text())
        if args.reach:
            r = auto.sh([sys.executable, "franka/21_calibrate.py", "--state", state_path, "--plan-only", "--front-only", "--stroke-mm", f"{1000 * (X.BLOCK_LENGTH + X.OVERSHOOT):.0f}"], timeout=900)
            new_reach = reachable_from_log_text(r.stdout)
            if new_reach:
                reach = new_reach
                (SESSION / f"reach_{state_path.stem}.log").write_text(r.stdout)
                log(f"reach computed on the first scan: {len(reach)} faces admit the full stroke")
    while len(extracted) < args.max_extractions:
        cand = candidates(state, rejected, reach, args.layer_min, args.layer_max)
        forced = False
        if not cand and rejected and args.never_stop:
            log(f"every candidate was rejected ({sorted(rejected)}): extracting the lowest-risk one anyway (--never-stop)")
            rejected.clear()
            cand = candidates(state, rejected, reach, args.layer_min, args.layer_max)
            forced = True
        if not cand:
            log("no candidate block left")
            outcome = "no candidates"
            break
        now, args.extract_now = args.extract_now, None  # operator: this block was probed already, extract it straight away
        t0 = time.time()
        retried = retry_table is not None
        if retried:  # the last probe stopped on the camera: the tower and the belief are unchanged, so is the ranking
            table, retry_table = retry_table, None
            log("retrying the same choice (the tower and the belief have not changed since the camera failure)")
        else:
            table = None
        if now is not None:
            log(f"marker {now} was probed already (operator: extract it now): imagining only this block, with the current stroke")
            table = forecast(pool, state, [now], belief, args.forecast_particles, rng)
        else:
            table = table if table is not None else cached_forecast(args.forecast_cache, state_path.name, cand) if not rejected else {}
        missing = [m for m in cand if m not in table] if now is None else []
        if table and not retried and now is None:
            log(f"reusing the forecast of {len(table)} candidates from {args.forecast_cache} (same scan, same belief); imagining {len(missing)} more")
        if missing and not retried:
            table.update(forecast(pool, state, missing, belief, args.forecast_particles, rng))
        args.forecast_cache = None  # only before the first probe of this run: the belief changes after it
        abnormal = X.abnormal_blocks(state)  # blocks outside the calibrated domain (turned or dragged): their neighbours are not pulled
        flagged = {}
        for m in table:
            hz = X.hazards(state, m, abnormal)
            if hz and table[m].get("valid") and not table[m].get("hazard"):  # (a retried table already carries the cost)
                table[m] = dict(table[m], risk=table[m]["risk"] + 100.0, hazard=hz)
                flagged[m] = hz
        if abnormal:
            log(f"outside the calibrated domain: {'; '.join(abnormal.values())}; {len(flagged)} candidates touching them get the collapse cost "
                f"(blocks {sorted(m // 2 for m in flagged)})")
        order = ranked(table)
        log(f"round {len(extracted) + 1}: {len(cand)} candidates imagined in {time.time() - t0:.0f} s; best five:")
        for m in order[:5]:
            log("   " + describe(state, m, table[m]))
        record("forecast", round=len(extracted) + 1, extracted=extracted, table={str(m): {k: v for k, v in s.items() if k != "runs"} for m, s in table.items()}, state=state_path.name)
        if not order or (table[order[0]]["p_collapse"] > args.stop_collapse and not args.never_stop):
            log(f"no safe extraction left: the best candidate collapses the tower with forecast probability {table[order[0]]['p_collapse']:.2f}" if order else "no forecast")
            outcome = "no safe candidate"
            break
        marker = order[0]
        b = state["blocks"][str(marker // 2)]
        log(f"chosen: marker {marker} (block {marker // 2}, layer {b['layer']}, slot {b['slot']})")
        go = True
        held = None
        approval("probe", len(extracted), args)
        if not args.no_probe and now is None:
            if args.simulate:
                pre = pool.map(_imagine_task, [(state, marker, belief.particles[i], dict(mode="probe", probe_mm=args.probe_mm)) for i in belief.pick(args.forecast_particles, rng)])
                observed = truth.probe(state, marker, args.probe_mm)
                ll, res, _ = sim_loglik(belief, state, marker, observed, pool, args.probe_mm)
                obs_force = observed["force_N"]
                pred_force = [r["force_N"] for r in pre if r]
                run = None
            else:
                pre = pool.map(_imagine_task, [(state, marker, belief.particles[i], dict(mode="probe", probe_mm=args.probe_mm)) for i in belief.pick(args.forecast_particles, rng)])
                pred_force = [r["force_N"] for r in pre if r]
                got = real_probe_hold(auto, state_path, marker, args.probe_mm) if args.hold_tool else real_probe(auto, state_path, marker, args.probe_mm)
                if got is None:
                    record("probe-failed", marker=marker)
                    if LAST_FAILURE_WAS_CAMERA:  # the camera dropped off the USB bus: not the block's fault, try it again
                        log("  the probe stopped because of the camera: retrying the same block without imagining again")
                        retry_table = table
                        continue
                    probe_failures += 1
                    if probe_failures >= 2:  # the cause is the setup (tool grasp, camera), not the block: do not walk through the tower rejecting blocks
                        log("two probes failed in a row: stopping (see the probe logs)")
                        outcome = "probe failures"
                        break
                    rejected.add(marker // 2)
                    continue
                probe_failures = 0
                if args.hold_tool:
                    run, state_path, held = got
                else:
                    run, state_path = got
                state = json.loads(state_path.read_text())
                obs_force = json.loads((run / "analysis.json").read_text()).get("contact_force_N") or 0.0
                out = pool.map(_replay_task, [(str(run), p) for p in belief.particles], chunksize=1)
                res = np.array([o[0] for o in out])
                ll = -0.25 * res
            log(f"probe {args.probe_mm:.0f} mm: observed force {obs_force:.2f} N, forecast {np.mean(pred_force):.2f} +- {np.std(pred_force):.2f} N; best particle residual {res.min():.1f}, median {np.median(res):.1f}")
            if not args.no_update:
                belief.reweight(ll, label=f"probe marker {marker}")
                belief.resample(rng)
                belief.save(BELIEF_FILE)
                log(f"  belief updated: effective sample size {belief.ess():.1f} of {len(belief.particles)}")
            record("probe", marker=marker, observed_force_N=obs_force, forecast_force_N=pred_force, residual=res.tolist(), ess=belief.ess(), run=None if run is None else run.name)
            if res.min() > args.surprise and not forced:
                log(f"  surprised: no particle reproduces the probe (best residual {res.min():.1f} > {args.surprise}): rejecting this block")
                rejected.add(marker // 2)
                if held:
                    release(auto, held, False, state_path, marker, args.probe_mm)
                    held = None
                continue
            after = forecast(pool, state, [marker], belief, args.forecast_particles, rng)[marker]
            log("  after the update: " + describe(state, marker, after))
            go = forced or (not X.hazards(state, marker) and after.get("valid") and after["p_collapse"] <= args.go_collapse and after["p_force_over"] <= args.go_force and after["p_not_removed"] <= args.go_not_removed)
            record("decision", marker=marker, go=bool(go), forecast={k: v for k, v in after.items() if k != "runs"})
            if not go:
                log("  decision: do not extract this block")
                rejected.add(marker // 2)
                if held:
                    release(auto, held, False, state_path, marker, args.probe_mm)
                    held = None
                continue
        # ---- extract
        approval("extract", len(extracted), args)
        log(f"extracting marker {marker} (slow, then three times faster after half way)")
        if args.simulate:
            r, new_state = truth.extract(state, marker)
            ok = r["removed"] and not r["collapsed"]
            collapsed = r["collapsed"]
            log(f"  simulated outcome: removed {r['removed']}, collapsed {r['collapsed']}, peak force {r['peak_force_N']:.1f} N, max shift {r['max_shift_mm']:.0f} mm, max tilt {r['max_tilt_deg']:.0f} deg")
            record("extraction", marker=marker, outcome={k: v for k, v in r.items() if k != "poses"})
            if collapsed:
                outcome = "collapse"
                log(f"the tower collapsed while extracting marker {marker}: {len(extracted)} blocks were extracted before it")
                break
            if not r["removed"]:
                rejected.add(marker // 2)
                state = new_state if False else state
                continue
            state = new_state
            extracted.append(marker // 2)
        else:
            if held:
                done = release(auto, held, True, state_path, marker, args.probe_mm)
                held = None
            else:
                done = real_extract(auto, state_path, marker)
            tag += 1
            new_path, problems = real_scan(auto, state_path, tag, args.min_twist, pushed={marker // 2})
            if new_path is None:
                log("no usable scan after the extraction: the tower may have collapsed; stopping (please check the tower)")
                outcome = "no scan after extraction"
                break
            new_state = json.loads(new_path.read_text())
            for k, b in state["blocks"].items():  # a block whose markers the scans already missed before (carried over, confirmed present by the operator)
                if b.get("carried_over") and k not in new_state["blocks"] and int(k) != marker // 2:
                    new_state["blocks"][k] = b
                    log(f"  markers {b['sticker_ids']} not seen again: carried over (seen missing before, confirmed present)")
            new_path.write_text(json.dumps(new_state, indent=1))
            gone = {int(k) for k in state["blocks"]} - {int(k) for k in new_state["blocks"]}
            unexpected = gone - {marker // 2}
            log(f"  scan: blocks gone {sorted(gone)}; problems {problems}")
            record("extraction", marker=marker, completed=bool(done), gone=sorted(gone), problems=problems)
            state_path, state = new_path, new_state
            if args.reach:  # which faces admit the full stroke in the new tower (removed blocks and small shifts change it)
                r = auto.sh([sys.executable, "franka/21_calibrate.py", "--state", state_path, "--plan-only", "--front-only", "--stroke-mm", f"{1000 * (X.BLOCK_LENGTH + X.OVERSHOOT):.0f}"], timeout=900)
                new_reach = reachable_from_log_text(r.stdout)
                if new_reach:
                    reach = new_reach
                    (SESSION / f"reach_{state_path.stem}.log").write_text(r.stdout)
                    log(f"  reach recomputed: {len(reach)} faces admit the full stroke")
            if unexpected:
                outcome = "collapse"
                log(f"the tower collapsed or was disturbed beyond the limit (unexpected missing blocks {sorted(unexpected)}): {len(extracted)} blocks were extracted before it")
                break
            if marker // 2 in gone:
                extracted.append(marker // 2)
            else:
                rejected.add(marker // 2)
                log("  the block is still in the tower (the push did not clear it): rejected")
            if problems:
                log("warning (not stopping): " + "; ".join(problems))
            rejected.clear()  # the tower has changed: blocks rejected before get another chance
        log(f"extracted so far: {len(extracted)} {extracted}")
    summary = dict(session=args.session, mode="simulation" if args.simulate else "real", extracted=extracted, count=len(extracted), outcome=outcome, rejected=sorted(rejected))
    (SESSION / "summary.json").write_text(json.dumps(summary, indent=1))
    log(f"finished: {len(extracted)} blocks extracted, outcome '{outcome}'")


def cached_forecast(path, state_name, cand):
    """Forecasts of these candidates from the last forecast an earlier run made on the same scan (valid while the belief has not been updated
    since: the caller only uses it before the first probe of a run), as a dict (possibly empty)."""
    if not path or not Path(path).exists():
        return {}
    table = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r.get("event") == "forecast" and r.get("state") == state_name:
            table = {int(m): v for m, v in r["table"].items()}
    return {m: table[m] for m in cand if m in table and table[m].get("valid")}


def Belief_load_or_new(args):
    if BELIEF_FILE.exists():
        return X.Belief.load(BELIEF_FILE)
    b = X.Belief.from_fit(FIT, n=args.particles, seed=1)
    b.save(BELIEF_FILE)
    return b


if __name__ == "__main__":
    main()
