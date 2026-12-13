#!/usr/bin/env python
"""Simulated comparison of block-selection policies in the digital twin (no robot needed).

    python scripts/sim_policy_baselines.py --state results/calibration/states/state_231.json \
        --out results/sim_baselines/state_231 --workers 9

Stage 1, rollouts (appended to ``rollouts.jsonl``; a re-run only computes what is missing). For every candidate block
(the face looking at the robot, layers 2..16 or ``--layers``) the two-step extraction (push 40 %, grasp, pull, place on top) and the
10 mm probe are simulated under three families of twin parameters:

    B   the 16 particles of the base belief: the calibrated twin and its uncertainty;
    N   one nominal particle: the uncalibrated twin (start values of the fit, no thickness deficits);
    S   "shuffled-carrier" truths: belief particles whose three thickness deficits are permuted inside every layer, so
        the block that carries the load is not the one the belief expects (the hazard seen on the real tower).

Stage 2, policies (``summary.json``). Each truth is one hidden "real" tower; each policy chooses the first block to take:

    random          any candidate
    top-down        a block of the highest candidate layer (least weight above)
    nominal twin    lowest risk under the uncalibrated twin
    twin, no probe  lowest risk under the calibrated belief among those that pass the go rule
    full            as above, then the 10 mm probe under the truth reweights the belief (same residual as the real loop);
                    the go rule and the surprise rule are checked again; on NO-GO the next candidate is tried

For family B the truth is left out of the belief (leave-one-out, 15 particles); for family S the belief is all 16.
An executed extraction is *unsafe* when, under the truth, the tower collapses, the pushed block tips, or the block
does not come to rest in its slot. This is a simulation study: truths come from the twin itself.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

GO = dict(collapse=0.20, place=0.35, slip=0.35, tip=0.20, move=25.0)  # the go rule of scripts/two_step_loop.py
SURPRISE = 25.0
GRIP_HOLD_N = 25.0
FORCE_WARN = 14.0


def _task(a):
    kind, state, marker, particle, fam, idx = a
    import extract_loop as EL
    from fr_jenga import extraction as X
    from fr_jenga import twostep as T

    t0 = time.time()
    try:
        if kind == "two":
            r = T.imagine_two_step(state, marker, particle, EL.BASE)
            out = {k: r[k] for k in ("peak_force_N", "pull_force_N", "collapsed", "tipped", "placed", "disturbance", "max_shift_mm",
                                     "max_tilt_deg", "pushed_tilt_deg") if k in r}
            out = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in out.items()}
        else:
            r = X.imagine(state, marker, particle, EL.BASE, mode="probe", probe_mm=10.0)
            layer = state["blocks"][str(marker // 2)]["layer"]
            near = {nm: float(v) for nm, v in r["displacements_mm"].items() if abs(int(nm.split("_")[1]) - layer) <= 2}
            out = dict(force_N=float(r["force_N"]), disp=near)
        return dict(kind=kind, marker=marker, fam=fam, idx=idx, ok=True, s=round(time.time() - t0, 1), **out)
    except Exception as exc:  # noqa: BLE001  a failed rollout is recorded, not fatal
        return dict(kind=kind, marker=marker, fam=fam, idx=idx, ok=False, error=f"{type(exc).__name__}: {exc}")


def families(belief_path: Path, n_shuffled: int, seed: int):
    from fr_jenga import extraction as X

    belief = X.Belief.load(belief_path)
    fit = json.loads((ROOT / "results/calibration/fit/fit_position_all/best.json").read_text())
    start = fit.get("start") or {}
    nominal = X.Particle(dict(mu_block=float(start.get("mu_block", 0.2)), mu_tool=float(start.get("mu_tool", 0.3)),
                              solref_t=float(start.get("solref_t", 0.005)), impratio=float(start.get("impratio", 3.0))),
                         {l: [0.0, 0.0, 0.0] for l in belief.particles[0].deficits})
    rng = np.random.default_rng(seed)
    shuffled = []
    for j in range(n_shuffled):
        p = belief.particles[j % len(belief.particles)]
        d = {}
        for l, u in p.deficits.items():
            perm = rng.permutation(3)
            while np.array_equal(perm, [0, 1, 2]) and len(set(np.round(u, 3))) > 1:
                perm = rng.permutation(3)
            d[l] = [float(u[i]) for i in perm]
        shuffled.append(X.Particle(dict(p.globals), d))
    return dict(B=belief.particles, N=[nominal], S=shuffled)


def summarize(rs, ws):
    ws = np.asarray(ws, float)
    ws = ws / ws.sum()
    p_c = float(sum(w * r["collapsed"] for w, r in zip(ws, rs)))
    p_p = float(sum(w * (not r["placed"]) for w, r in zip(ws, rs)))
    p_s = float(sum(w * (r["pull_force_N"] > GRIP_HOLD_N) for w, r in zip(ws, rs)))
    p_f = float(sum(w * (r["peak_force_N"] > FORCE_WARN) for w, r in zip(ws, rs)))
    p_t = float(sum(w * bool(r.get("tipped")) for w, r in zip(ws, rs)))
    dist = float(sum(w * r["disturbance"] for w, r in zip(ws, rs)))
    return dict(p_collapse=p_c, p_place=p_p, p_slip=p_s, p_tip=p_t, move=dist, risk=100 * p_c + 40 * p_p + 30 * p_s + 30 * p_f + 60 * p_t + dist)


def go_ok(s):
    return s["p_collapse"] <= GO["collapse"] and s["p_place"] <= GO["place"] and s["p_slip"] <= GO["slip"] and s["p_tip"] <= GO["tip"] \
        and s["move"] <= GO["move"]


def unsafe(r):
    return bool(r["collapsed"] or r.get("tipped") or not r["placed"])


def residual(sim, obs):
    rf = (sim["force_N"] - obs["force_N"]) / (0.5 + 0.1 * abs(obs["force_N"]))
    rd = [(sim["disp"][nm] - obs["disp"][nm]) / 0.8 for nm in obs["disp"] if nm in sim["disp"] and abs(obs["disp"][nm]) < 1e3]
    return min(rf * rf, 400.0) + (min(float(np.mean(np.square(rd))), 400.0) if rd else 0.0)


def policies(two, probe, cands, layers, n_b, n_s, forecast_k, seed):
    """two[fam][idx][marker], probe[fam][idx][marker] -> per-policy outcome lists for both truth families."""
    rng = np.random.default_rng(seed)
    top = max(layers[m] for m in cands)
    out = {}
    for fam, n_truth in (("B", n_b), ("S", n_s)):
        rows = {k: [] for k in ("random", "top-down", "nominal twin", "twin, no probe", "full")}
        for j in range(n_truth):
            truth2, truthp = two[fam][j], probe[fam][j]
            ms = [m for m in cands if m in truth2 and m in truthp]
            bel = [i for i in range(n_b) if not (fam == "B" and i == j)]
            ms = [m for m in ms if all(m in two["B"][i] and m in probe["B"][i] for i in bel) and m in two["N"][0]]
            if not ms:
                continue
            rows["random"].append(dict(unsafe=float(np.mean([unsafe(truth2[m]) for m in ms])), stop=0.0,
                                       move=float(np.mean([min(truth2[m]["disturbance"], 100.0) for m in ms])), probes=0.0))
            tl = [m for m in ms if layers[m] == top] or ms
            rows["top-down"].append(dict(unsafe=float(np.mean([unsafe(truth2[m]) for m in tl])), stop=0.0,
                                         move=float(np.mean([min(truth2[m]["disturbance"], 100.0) for m in tl])), probes=0.0))
            nom = min(ms, key=lambda m: (summarize([two["N"][0][m]], [1.0])["risk"], m))
            rows["nominal twin"].append(dict(unsafe=float(unsafe(truth2[nom])), stop=0.0, move=min(truth2[nom]["disturbance"], 100.0), probes=0.0, marker=nom))
            # calibrated belief: the screen with the first particle, then the best five with ``forecast_k`` particles (as the real loop)
            screen = sorted(ms, key=lambda m: (summarize([two["B"][bel[0]][m]], [1.0])["risk"], m))[:5]
            pick = [bel[0]] + [int(x) for x in rng.choice(bel[1:], size=forecast_k - 1, replace=False)]
            fc = {m: summarize([two["B"][i][m] for i in pick], np.ones(len(pick))) for m in screen}
            order = [m for m in sorted(screen, key=lambda m: (fc[m]["risk"], m)) if go_ok(fc[m])]
            if not order:
                rows["twin, no probe"].append(dict(unsafe=0.0, stop=1.0, move=0.0, probes=0.0))
                rows["full"].append(dict(unsafe=0.0, stop=1.0, move=0.0, probes=0.0))
                continue
            c = order[0]
            rows["twin, no probe"].append(dict(unsafe=float(unsafe(truth2[c])), stop=0.0, move=min(truth2[c]["disturbance"], 100.0), probes=0.0, marker=c))
            w = np.ones(len(bel)) / len(bel)
            done, n_probe = None, 0
            for c in order:
                n_probe += 1
                res = np.array([residual(probe["B"][i][c], truthp[c]) for i in bel])
                w = w * np.exp(-0.25 * (res - res.min()))
                w = w / w.sum()
                pred = float(np.mean([probe["B"][i][c]["force_N"] for i in bel]))
                firmer = truthp[c]["force_N"] > pred
                post = summarize([two["B"][i][c] for i in bel], w)
                if go_ok(post) and not (res.min() > SURPRISE and firmer):
                    done = c
                    break
            if done is None:
                rows["full"].append(dict(unsafe=0.0, stop=1.0, move=0.0, probes=float(n_probe)))
            else:
                rows["full"].append(dict(unsafe=float(unsafe(truth2[done])), stop=0.0, move=min(truth2[done]["disturbance"], 100.0),
                                         probes=float(n_probe), marker=done, first_choice=order[0]))
        out[fam] = {k: dict(n=len(v), unsafe=float(np.mean([r["unsafe"] for r in v])) if v else None,
                            stop=float(np.mean([r["stop"] for r in v])) if v else None,
                            move_mm=float(np.mean([r["move"] for r in v if not r["stop"]])) if any(not r["stop"] for r in v) else None,
                            move_median_mm=float(np.median([r["move"] for r in v if not r["stop"]])) if any(not r["stop"] for r in v) else None,
                            probes=float(np.mean([r["probes"] for r in v])) if v else None,
                            per_truth=[{kk: vv for kk, vv in r.items() if kk in ("marker", "first_choice", "unsafe", "move", "probes", "stop")} for r in v]
                            if k in ("nominal twin", "twin, no probe", "full") else None) for k, v in rows.items()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", default="results/calibration/states/state_231.json")
    ap.add_argument("--belief", default="results/calibration/base_model/belief.json")
    ap.add_argument("--out", default="results/sim_baselines/state_231")
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--shuffled", type=int, default=10, help="number of shuffled-carrier truths")
    ap.add_argument("--forecast-particles", type=int, default=4)
    ap.add_argument("--layers", type=int, nargs=2, default=[2, 16], metavar=("LOW", "HIGH"),
                    help="candidate layers (rollouts of low layers simulate the whole tower above them: ~2 min each)")
    ap.add_argument("--belief-particles", type=int, default=16, help="how many particles of the belief are rolled out")
    ap.add_argument("--limit", type=int, default=0, help="only the first N candidates (a quick test)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    from fr_jenga import extraction as X

    state = json.loads((ROOT / args.state).read_text())
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    fams = families(ROOT / args.belief, args.shuffled, args.seed)
    fams["B"] = fams["B"][:args.belief_particles]
    cands, layers = [], {}
    for n, b in sorted(state["blocks"].items(), key=lambda kv: int(kv[0])):
        if args.layers[0] <= b["layer"] <= args.layers[1]:
            m = X.front_marker(b)
            if m is not None:
                cands.append(int(m))
                layers[int(m)] = int(b["layer"])
    if args.limit:
        cands = cands[:args.limit]
    log = out_dir / "rollouts.jsonl"
    have = set()
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            if r.get("ok"):
                have.add((r["kind"], r["marker"], r["fam"], r["idx"]))
    jobs = [(kind, state, m, p, fam, i) for kind in ("two", "probe") for fam, ps in fams.items() for i, p in enumerate(ps) for m in cands
            if (kind, m, fam, i) not in have]
    print(f"{len(cands)} candidates, particles B {len(fams['B'])} N 1 S {len(fams['S'])}: {len(jobs)} rollouts to run, {len(have)} cached", flush=True)
    t0 = time.time()
    if jobs:
        with get_context("spawn").Pool(args.workers) as pool, log.open("a") as f:
            for k, r in enumerate(pool.imap_unordered(_task, jobs, chunksize=1), 1):
                f.write(json.dumps(r) + "\n")
                f.flush()
                if k % 50 == 0 or k == len(jobs):
                    print(f"  {k}/{len(jobs)} rollouts, {time.time() - t0:.0f} s", flush=True)
    two = {fam: [dict() for _ in ps] for fam, ps in fams.items()}
    probe = {fam: [dict() for _ in ps] for fam, ps in fams.items()}
    failed = 0
    for line in log.read_text().splitlines():
        r = json.loads(line)
        if not r.get("ok"):
            failed += 1
            continue
        if r["idx"] < len(two[r["fam"]]):
            (two if r["kind"] == "two" else probe)[r["fam"]][r["idx"]][r["marker"]] = r
    summary = dict(state=args.state, belief=args.belief, candidates=len(cands), particles=dict(B=len(fams["B"]), N=1, S=len(fams["S"])),
                   failed_rollouts=failed, go_rule=GO, surprise=SURPRISE,
                   policies=policies(two, probe, cands, layers, len(fams["B"]), len(fams["S"]), args.forecast_particles, args.seed))
    # per-candidate view for the figures: belief forecast against the nominal twin, per layer
    per = []
    for m in cands:
        rs = [two["B"][i][m] for i in range(len(fams["B"])) if m in two["B"][i]]
        if not rs or m not in two["N"][0]:
            continue
        s = summarize(rs, np.ones(len(rs)))
        pf = [probe["B"][i][m]["force_N"] for i in range(len(fams["B"])) if m in probe["B"][i]]
        per.append(dict(marker=m, layer=layers[m], belief=s, nominal=summarize([two["N"][0][m]], [1.0]),
                        probe_force_mean=float(np.mean(pf)) if pf else None, probe_force_std=float(np.std(pf)) if pf else None,
                        nominal_probe_force=probe["N"][0].get(m, {}).get("force_N")))
    summary["per_candidate"] = per
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    for fam, name in (("B", "truth inside the belief (leave-one-out)"), ("S", "shuffled load carriers")):
        print(f"\n{name}:")
        for k, v in summary["policies"][fam].items():
            if v["n"]:
                mv = "  n/a" if v["move_mm"] is None else f"{v['move_mm']:5.1f}"
                print(f"  {k:16s} unsafe {100 * v['unsafe']:5.1f} %   declined {100 * v['stop']:5.1f} %   tower moves {mv} mm   probes {v['probes']:.2f}   (n={v['n']})")


if __name__ == "__main__":
    main()
