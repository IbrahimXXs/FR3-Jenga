"""CMA-ES fit of the twin to real pushes (force along the push and displacement of every tracked block).

    python scripts/calibration_fit_cma.py --since 20261028 --workers 20 --popsize 14 --gens 30 --tag fit1

Data: every run in results/calibration/runs with a time stamp >= ``--since`` that has analysis.json (the earlier tower builds are left out on
purpose). Each run is replayed with the rod path computed from the logged joints (``scripts/calibration_replay_run.py``).

Parameters
  global:     block-block friction, rod-block friction, contact time constant (solref), impratio (stiffness of the friction cone)
  per block:  thickness deficits (mm) of the layer's three blocks relative to its thickest block. They set how the weight of everything
              above rests on the layer (rigid blocks: one block takes the load), and are regularised towards 0 with sigma 0.5 mm.
              One set per tower build and layer (the build is the day of the run's time stamp): the stacking changes when the tower is rebuilt.

Residuals: force (N) over 0.5 N + 10 % of the real force, displacement of each tracked block (mm) over 0.8 mm, per run
``r_force^2 + mean(r_disp^2)``. Validation protocol (``--protocol first-pass``): fit on the first push of every block, report the error on
the later pushes of the same blocks (different tower state, same blocks and layers) with the fitted parameters; ``--protocol all`` fits all;
``--protocol holdout`` keeps every fourth run of each build (in time order) out of the fit and reports the error on them (their layers'
deficits are then determined by the other blocks pushed in the same layer).
"""
import argparse
import json
import math
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fr_jenga.calibration import PushSim, PushSpec, read_push_log, scene_from_state  # noqa: E402
from fr_jenga.survey import SurveyConfig  # noqa: E402

RUNS = ROOT / "results/calibration/runs"
U_MAX = 1.5  # mm, largest thickness deficit of a block
SIGMA_U = 0.5  # mm, prior width of the deficits
SIGMA_F0, SIGMA_F1 = 0.5, 0.10  # N and fraction of the real force
SIGMA_D = 0.8  # mm
# name, low, high, start, log scale
GLOBAL = [("mu_block", 0.05, 0.60, 0.20, False), ("mu_tool", 0.05, 0.80, 0.30, False),
          ("solref_t", 0.002, 0.02, 0.005, True), ("impratio", 1.0, 30.0, 3.0, True)]


KEY = "position"


def build_key(run_name, layer):
    """Which set of deficits a run's layer uses. ``position`` (default): one set per layer, shared by every tower build (the tower is rebuilt in the
    same order, so block n sits at the same place each time and carries the same share of the load); ``build``: one set per build and layer."""
    return f"{run_name[:8]}:{layer}" if KEY == "build" else f"{layer}"


def decode(p, layers):
    """Unit vector -> (global dict, {build:layer: [u0, u1, u2] mm})."""
    g = {}
    for k, (name, lo, hi, _, log) in enumerate(GLOBAL):
        x = float(np.clip(p[k], 0, 1))
        g[name] = math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo))) if log else lo + x * (hi - lo)
    u = {layer: [U_MAX * float(np.clip(v, 0, 1)) for v in p[len(GLOBAL) + 3 * i: len(GLOBAL) + 3 * i + 3]] for i, layer in enumerate(layers)}
    return g, u


def deficit_start(train, layers):
    """Starting deficits (unit scale) from the observed forces of the TRAINING runs only: a block that carries load needs a large push force,
    so in each build and layer the blocks with a small force start 1 mm thinner than the one with the largest force (0 mm); a block without
    a training run starts at 0.5 mm. The optimiser is free to move away from this."""
    force = {}
    for r in train:
        meta = json.loads((r / "meta.json").read_text())
        f = json.loads((r / "analysis.json").read_text()).get("contact_force_N")
        if f is not None:
            force.setdefault(build_key(r.name, meta["layer"]), {}).setdefault(meta["slot"], []).append(float(f))
    force = {k: {s: float(np.mean(v)) for s, v in d.items()} for k, d in force.items()}
    out = []
    for key in layers:
        fs = force.get(key, {})
        top = max(fs.values()) if fs else 0.0
        for slot in range(3):
            u = 0.5 if (slot not in fs or top <= 0) else 1.0 * (1.0 - fs[slot] / top)
            out.append(min(1.0, u / U_MAX))
    return out


def encode_start(layers, deficits=None):
    p = [(math.log(s) - math.log(lo)) / (math.log(hi) - math.log(lo)) if log else (s - lo) / (hi - lo) for _, lo, hi, s, log in GLOBAL]
    return np.array(p + (deficits if deficits is not None else [0.15] * (3 * len(layers))))


def list_runs(since):
    out = []
    for d in sorted(RUNS.glob("*")):
        if d.name < since or not (d / "analysis.json").exists() or not (d / "meta.json").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        if meta.get("status") != "ok":
            continue
        out.append(d)
    return out


def replay(run, g, deficits):
    """Twin prediction for one run: (force N, {marker: along mm}, target along mm)."""
    meta = json.loads((run / "meta.json").read_text())
    analysis = json.loads((run / "analysis.json").read_text())
    state = json.loads((ROOT / meta["state_file"]).read_text())
    base = SurveyConfig.from_dict(json.loads((ROOT / "configs/survey-real.json").read_text())).scene
    thickness = {}
    present = {}
    for b in state["blocks"].values():
        present.setdefault(b["layer"], []).append(b["slot"])
    for n, b in state["blocks"].items():
        u = deficits.get(build_key(run.name, b["layer"]))
        if u is not None:  # relative to the thickest block that is in the layer (a layer may have lost a block)
            thickness[int(n)] = -(u[b["slot"]] - min(u[s] for s in present[b["layer"]])) / 1000.0
    scene, names, _ = scene_from_state(state, base, default_mass=0.155, thickness=thickness)
    scene = replace(scene, block_block_friction=(g["mu_block"], 0.005, 0.0001), pusher_friction=(g["mu_tool"], 0.001, 0.0001),
                    contact_solref=(g["solref_t"], 1.0), contact_impratio=g["impratio"])
    log = read_push_log(run / "push.csv")
    cx, cy = state["tower"]["center_base_xy_m"]
    shift = np.array([-cx, -cy, base.robot_base_position[2]])
    d = np.array(meta["d"])
    tip = log["tip"]
    s = (tip - tip[0]) @ d
    spec = PushSpec(target=meta["block"], direction=d, tip_start=tip[0] + shift, s=s, t=log["t"])
    layer = meta["layer"]
    freeze = max(0, layer - 2)
    sim = PushSim(scene, spec, freeze_below=freeze)
    skip = max(0.0, sim.face_distance() - 0.006)
    sim = PushSim(scene, spec.trimmed(skip), freeze_below=freeze)
    out = sim.run()
    ss = out["s"] + skip
    push = meta["push_mm"] / 1000
    late = ss > 0.030 + 0.6 * push
    force = float(out["force"][late].mean()) if late.any() else float(out["force"].max())
    moved = (out["final"][:, :2] - out["rest"][:, :2]) @ d[:2]
    by_name = dict(zip(sim.names, moved))
    real = {row["marker"]: row["along_mm"] for row in analysis.get("displacements", [])}
    pred = {m: 1000 * float(by_name[names[m // 2]]) for m in real if names.get(m // 2) in by_name}
    return dict(force=force, force_real=analysis.get("contact_force_N") or 0.0, pred=pred, real={m: real[m] for m in pred})


def residual(res):
    rf = (res["force"] - res["force_real"]) / (SIGMA_F0 + SIGMA_F1 * abs(res["force_real"]))
    rd = [(res["pred"][m] - res["real"][m]) / SIGMA_D for m in res["pred"]]
    return min(rf * rf, 400.0) + (min(float(np.mean(np.square(rd))), 400.0) if rd else 0.0)


def task(args):
    run, g, deficits = args
    try:
        return residual(replay(Path(run), g, deficits)), None
    except Exception as exc:  # a failing replay must not stop the fit: it counts as a bad fit
        return 800.0, f"{Path(run).name}: {type(exc).__name__}: {exc}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default="20261028")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--popsize", type=int, default=14)
    ap.add_argument("--gens", type=int, default=30)
    ap.add_argument("--sigma", type=float, default=0.25)
    ap.add_argument("--protocol", choices=["first-pass", "all", "holdout", "repeat-holdout"], default="first-pass")
    ap.add_argument("--key", choices=["position", "build"], default="position", help="deficits per layer position shared by all builds, or per build")
    ap.add_argument("--tag", default="fit")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only", help="comma list of run names (debugging)")
    ap.add_argument("--init", choices=["flat", "forces"], default="flat", help="starting deficits: all equal, or from the training runs' forces")
    ap.add_argument("--no-deficits", action="store_true", help="fit only the four global parameters (all blocks the same thickness)")
    ap.add_argument("--diagonal", action="store_true", help="separable CMA-ES (diagonal covariance): much faster learning with many parameters")
    args = ap.parse_args()
    global KEY
    KEY = args.key
    import cma

    runs = list_runs(args.since)
    if args.only:
        runs = [r for r in runs if r.name in args.only.split(",")]
    seen, train, valid, count = set(), [], [], {}
    position = lambda r: tuple(json.loads((r / "meta.json").read_text())[k] for k in ("layer", "slot"))
    pushes = {}
    for r in runs:
        pushes.setdefault(position(r), []).append(r)
    repeats = 0
    for r in runs:  # time order: the first push of a block trains, later pushes of the same block validate
        meta = json.loads((r / "meta.json").read_text())
        count[r.name[:8]] = count.get(r.name[:8], 0) + 1
        if args.protocol == "holdout":
            held = count[r.name[:8]] % 4 == 0
        elif args.protocol == "repeat-holdout":  # every third push of a block that was pushed at least twice (the others of that block always train)
            held = False
            if len(pushes[position(r)]) >= 2:
                repeats += 1
                held = repeats % 3 == 0 and any(o not in valid and o != r for o in pushes[position(r)])
        else:
            held = args.protocol == "first-pass" and (r.name[:8], meta["block"]) in seen
        (valid if held else train).append(r)
        seen.add((r.name[:8], meta["block"]))
    layers = sorted({build_key(r.name, json.loads((r / "meta.json").read_text())["layer"]) for r in runs})
    if args.no_deficits:
        layers = []
    out_dir = ROOT / "results/calibration/fit" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(train)} training runs, {len(valid)} validation runs, layers {layers}, {len(GLOBAL) + 3 * len(layers)} parameters", flush=True)

    pool = Pool(args.workers)

    def objective(P):
        jobs, index = [], []
        for i, p in enumerate(P):
            g, u = decode(p, layers)
            for r in train:
                jobs.append((str(r), g, u))
                index.append(i)
        res = pool.map(task, jobs, chunksize=1)
        loss = np.zeros(len(P))
        for (val, err), i in zip(res, index):
            loss[i] += val
            if err and i == 0:
                print("  replay error:", err, flush=True)
        loss /= max(1, len(train))
        for i, p in enumerate(P):  # prior on the per-layer deficits
            if len(p) > len(GLOBAL):
                u = np.array(p[len(GLOBAL):]) * U_MAX
                loss[i] += 0.05 * float(np.mean((u / SIGMA_U) ** 2))
        return loss

    x0 = encode_start(layers, deficit_start(train, layers) if args.init == "forces" else None)
    t0 = time.time()
    base_loss = float(objective([x0])[0])
    print(f"start parameters: loss {base_loss:.2f} ({time.time() - t0:.0f} s per evaluation of all runs)", flush=True)
    es = cma.CMAEvolutionStrategy(x0, args.sigma, {"bounds": [0, 1], "popsize": args.popsize, "seed": args.seed, "maxiter": args.gens, "verbose": -9, **({"CMA_diagonal": True} if args.diagonal else {})})
    history = []
    while not es.stop():
        P = es.ask()
        L = objective(P)
        es.tell(P, L)
        best = int(np.argmin(L))
        g, _ = decode(P[best], layers)
        history.append(dict(gen=es.countiter, best=float(L[best]), mean=float(np.mean(L)), **g))
        print(f"gen {es.countiter:3d}: best {L[best]:.2f} mean {np.mean(L):.2f}  " + "  ".join(f"{k} {v:.3g}" for k, v in g.items()), flush=True)
        (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    xbest = es.result.xbest
    g, u = decode(xbest, layers)

    def report(rs, label):
        rows = []
        for r in rs:
            res = replay(r, g, u)
            rows.append(dict(run=r.name, **{k: res[k] for k in ("force", "force_real")}, disp_rms=float(np.sqrt(np.mean([(res["pred"][m] - res["real"][m]) ** 2 for m in res["pred"]]))) if res["pred"] else None))
        if rows:
            df = np.array([x["force"] - x["force_real"] for x in rows])
            dd = [x["disp_rms"] for x in rows if x["disp_rms"] is not None]
            print(f"{label}: {len(rows)} runs, force error rms {np.sqrt(np.mean(df ** 2)):.2f} N (mean real force {np.mean([x['force_real'] for x in rows]):.2f} N), displacement rms {np.mean(dd):.2f} mm", flush=True)
        return rows

    # reference: the same runs with the start parameters (no fitting)
    g0, u0 = decode(x0, layers)
    result = dict(key=KEY, protocol=args.protocol, parameters=g, deficits_mm={str(k): v for k, v in u.items()}, start=g0, train=report(train, "train, fitted"), validation=report(valid, "validation, fitted"))
    g, u = g0, {k: [0.0, 0.0, 0.0] for k in layers}
    result["train_start"], result["validation_start"] = report(train, "train, start parameters"), report(valid, "validation, start parameters")
    (out_dir / "best.json").write_text(json.dumps(result, indent=1))
    print("best parameters:", json.dumps(result["parameters"]), flush=True)


if __name__ == "__main__":
    main()
