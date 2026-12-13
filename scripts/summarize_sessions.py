#!/usr/bin/env python
"""Every number of the final report, recomputed from the logs in this repository (no robot, no simulation).

    python scripts/summarize_sessions.py            # prints the tables, writes submission/results/*.csv and summary.json

Sources:
    results/extraction/<session>/log.jsonl, run.log   forecasts, probes, decisions, timing of every round
    results/calibration/states/state_NNN.json         the reconstructed tower after every scan
    results/calibration/fit/*/best.json               the twin fits on the 69 calibration pushes

Tower build A (normal run): sessions ts1-ts4. Tower build B (layer-first run): session lf1213.
"""
from __future__ import annotations

import csv
import json
import math
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "results" / "extraction"
STATES = ROOT / "results" / "calibration" / "states"
FITS = ROOT / "results" / "calibration" / "fit"
OUT = ROOT / "submission" / "results"
BUILDS = {"A": ["ts1", "ts2", "ts3", "ts4"], "B": ["lf1213"]}
RUN_KIND = {"A": "normal", "B": "layer-first"}
CYCLE_SESSIONS = {"A": ["ts4"], "B": ["lf1213"]}  # cycle times: the final version of each run (ts1-ts3 ran earlier, shorter versions of the loop)
# Build A: the 21st block (marker 19, taken out by the tipped-block recovery) was stacked after the last saved scan (docs/pipeline changelog).
STACKED_AFTER_LAST_SCAN = {"A": 1, "B": 0}
ORIGINAL_LAYERS = 18
SURPRISE = 25.0


def events(session):
    out = []
    for line in (EXT / session / "log.jsonl").read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def state(name):
    p = STATES / name
    return json.loads(p.read_text()) if p.exists() else None


def state_no(name):
    return int(re.search(r"(\d+)", name).group(1))


# ----------------------------------------------------------------------------------------- decisions after the probe
def no_go_reason(fc, min_res, force):
    """Why the safety filter refused a probed block, from the logged forecast and probe."""
    if force == 0.0 or min_res >= SURPRISE:
        return "probe not explained by the twin"
    if fc.get("p_collapse", 0) > 0.20 or fc.get("p_tip", 0) > 0.20 or fc.get("disturbance_mm", 0) > 15.0:
        return "tower risk (collapse, tip or movement)"
    if fc.get("p_place_fail", 0) > 0.35:
        return "placement risk"
    return "other"


def decisions():
    rows = []
    for build, sessions in BUILDS.items():
        for s in sessions:
            probe = None
            for e in events(s):
                if e["event"] == "probe":
                    probe = e
                elif e["event"] == "decision" and probe is not None and probe["marker"] == e["marker"]:
                    fc = e["forecast"]
                    res = min(probe["residual"]) if probe.get("residual") else float("nan")
                    passes = (fc.get("p_collapse", 0) <= 0.20 and fc.get("p_place_fail", 0) <= 0.35 and fc.get("p_slip", 0) <= 0.35
                              and fc.get("p_tip", 0) <= 0.20)
                    go = bool(e["go"] and passes)  # the filter's own verdict
                    rows.append(dict(build=build, session=s, time=e["time"][11:], marker=e["marker"], probe_force_N=round(probe["observed_force_N"], 3),
                                     best_residual=round(res, 2), belief_ess=round(probe["ess"], 1), p_collapse=round(fc.get("p_collapse", 0), 2),
                                     p_not_placed=round(fc.get("p_place_fail", 0), 2), p_tip=fc.get("p_tip"), tower_move=round(fc.get("disturbance_mm", 0), 1),
                                     decision="GO" if go else "NO-GO",
                                     reason="" if go else no_go_reason(fc, res, probe["observed_force_N"])))
                    probe = None
    return rows


# ----------------------------------------------------------------------------------------- blocks on top, tower movement
def stacked_counts():
    out = {}
    for build, sessions in BUILDS.items():
        used = sorted({state_no(e["state"]) for s in sessions for e in events(s) if e["event"] == "forecast"})
        lo = used[0]
        nxt = [b for b in BUILDS if b > build]
        hi = (min(state_no(e["state"]) for s in BUILDS[nxt[0]] for e in events(s) if e["event"] == "forecast") - 1) if nxt else 10 ** 6
        best, layers, n_blocks = 0, ORIGINAL_LAYERS, 54
        for p in sorted(STATES.glob("state_*.json")):
            n = state_no(p.name)
            if lo <= n <= hi:
                blocks = json.loads(p.read_text())["blocks"]
                top = [b["layer"] for b in blocks.values() if b["layer"] >= ORIGINAL_LAYERS]
                if len(top) >= best:
                    best, n_blocks = len(top), len(blocks)
                    layers = ORIGINAL_LAYERS + math.ceil(len(top) / 3)
        out[build] = dict(blocks_on_top=best, layers_after=layers, blocks_in_last_scan=n_blocks, states=[lo, min(hi, used[-1] + 3)])
    return out


def tower_movement():
    """Largest horizontal move (mm) of any block that was not the target, between the scan before an extraction and the scan after it."""
    rows = []
    for build, sessions in BUILDS.items():
        for s in sessions:
            ev = events(s)
            fc = [e for e in ev if e["event"] == "forecast"]
            for e in ev:
                if e["event"] != "extraction" or not e.get("completed"):
                    continue
                before = [f for f in fc if f["time"] <= e["time"]]
                after = [f for f in fc if f["time"] > e["time"]]
                if not before:
                    continue
                a = state(before[-1]["state"])
                b = state(after[0]["state"]) if after else state(f"state_{state_no(before[-1]['state']) + 2:03d}.json")
                if a is None or b is None:
                    continue
                skip = e["marker"] // 2
                mv = []
                for k, blk in a["blocks"].items():
                    if int(k) == skip or k not in b["blocks"] or blk["layer"] >= ORIGINAL_LAYERS or b["blocks"][k]["layer"] >= ORIGINAL_LAYERS:
                        continue
                    pa, pb = blk["position_base_m"], b["blocks"][k]["position_base_m"]
                    mv.append(1000 * math.hypot(pa[0] - pb[0], pa[1] - pb[1]))
                if mv:
                    rows.append(dict(build=build, session=s, marker=e["marker"], max_move_mm=round(max(mv), 1), median_move_mm=round(st.median(mv), 2)))
    return rows


# ----------------------------------------------------------------------------------------- timing
def parse_log(path):
    out, day, last = [], 0, None
    for line in path.read_text().splitlines():
        m = re.match(r"\[(\d\d):(\d\d):(\d\d)\] (.*)", line)
        if not m:
            continue
        t = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
        if last is not None and t < last - 3600:
            day += 1
        last = t
        out.append((day * 86400 + t, m[4]))
    return out


def cycles():
    """One row per block stacked in a round that ran from a finished scan to the confirming scan without a restart of the loop."""
    rows = []
    for build, sessions in BUILDS.items():
        for s in sessions:
            cur, t_prev, clean = None, None, True
            for t, text in parse_log(EXT / s / "run.log"):
                if text.startswith("start:"):
                    t_prev, cur, clean = None, None, True
                if text.startswith("tower:"):
                    t_prev = t
                if "out of place" in text and "taking it out first" in text:
                    clean = False
                m = re.search(r"round \d+: (\d+) of (\d+) candidate blocks.*\((\d+) s\)", text)
                if m:
                    cur = dict(t0=t_prev, reach_s=int(m[3]), imagine_s=0, select_draws=[])
                m = re.search(r"round \d+: imagined in (\d+) s", text)
                if m:
                    cur = cur or dict(t0=t_prev, reach_s=0, select_draws=[])
                    cur["imagine_s"] = int(m[1])
                m = re.search(r"layer-first: layer (\d+) drawn.*\((\d+) s", text)
                if m:
                    if cur is None:
                        cur = dict(t0=t_prev, reach_s=0, imagine_s=0, select_draws=[])
                    elif "t_chosen" in cur:  # an earlier block of this round did not go through: this cycle is not a single clean one
                        cur = dict(t0=cur["t0"], reach_s=0, imagine_s=0, select_draws=[], n_chosen=cur.get("n_chosen", 1))
                    cur["select_draws"].append(int(m[2]))
                m = re.match(r"chosen: marker +(\d+) \(layer (\d+)", text)
                if m and cur is not None:
                    cur.update(marker=int(m[1]), layer=int(m[2]), t_chosen=t, n_chosen=cur.get("n_chosen", 0) + 1)
                m = re.search(r"placing \(twin, (\d+) s\)", text)
                if m and cur is not None:
                    cur["place_s"] = int(m[1])
                if text.startswith("probe 10 mm") and cur is not None:
                    cur["t_probe"] = t
                if re.search(r"-> (GO|no go)", text) and cur is not None:
                    cur["t_decision"] = t
                if "the stacked block is in the scan" in text and cur is not None:
                    cur["t_placed"] = t
                if any(k in text for k in ("the robot stopped", "setup failure", "machine load")) and cur is not None:
                    cur["hiccup"] = True
                m = re.match(r"STACKED: marker (\d+)", text)
                if m:
                    if cur is not None and cur.get("t0") is not None and all(k in cur for k in ("t_chosen", "t_probe", "t_decision")):
                        f = lambda a, b: round((cur[b] - cur[a]) / 60, 2) if a in cur and b in cur else None  # noqa: E731
                        rows.append(dict(build=build, run=RUN_KIND[build], session=s, marker=int(m[1]), layer=cur.get("layer"),
                                         reach_s=cur["reach_s"], imagine_s=cur["imagine_s"], layer_draws_s="+".join(map(str, cur["select_draws"])),
                                         placement_twin_s=cur.get("place_s"),
                                         select_min=f("t0", "t_chosen"), tool_probe_min=f("t_chosen", "t_probe"), update_decide_min=f("t_probe", "t_decision"),
                                         extract_stack_min=f("t_decision", "t_placed"), confirm_scan_min=f("t_placed", "t_stacked") if "t_placed" in cur else None,
                                         decision_to_stacked_min=round((t - cur["t_decision"]) / 60, 2), total_min=round((t - cur["t0"]) / 60, 2),
                                         clean=bool(clean and cur.get("n_chosen", 1) == 1), recovered_on_the_way=bool(cur.get("hiccup"))))
                    t_prev, cur, clean = t, None, True
                    cur = None
    return rows


def planning_times():
    """Seconds spent choosing a block: the normal run (reach of every face + imagination of every block) and each layer-first draw."""
    normal, layer_first = [], []
    for build, sessions in BUILDS.items():
        for s in sessions:
            reach = None
            for _, text in parse_log(EXT / s / "run.log"):
                m = re.search(r"round \d+: (\d+) of (\d+) candidate blocks.*\((\d+) s\)", text)
                if m:
                    reach = (int(m[3]), int(m[2]))
                m = re.search(r"round \d+: imagined in (\d+) s", text)
                if m and reach and reach[0] > 60 and int(m[1]) > 60 and reach[1] >= 50:  # a full, uncached check of the whole tower
                    normal.append(dict(session=s, reach_s=reach[0], imagine_s=int(m[1]), total_s=reach[0] + int(m[1]), faces=reach[1]))
                    reach = None
                m = re.search(r"layer-first: layer (\d+) drawn.*?(\d+) of (\d+) faces reachable.*\((\d+) s\)", text)
                if m:
                    layer_first.append(dict(session=s, layer=int(m[1]), total_s=int(m[4]), variant="all faces, then judge", chosen=True))
                m = re.search(r"layer-first: layer (\d+) drawn.*first reachable face.*\((\d+) s", text)
                if m:
                    layer_first.append(dict(session=s, layer=int(m[1]), total_s=int(m[2]), variant="first reachable go", chosen=True))
                m = re.search(r"layer-first: layer (\d+) drawn: no reachable block passes.*\((\d+) s\)", text)
                if m:
                    layer_first.append(dict(session=s, layer=int(m[1]), total_s=int(m[2]), variant="first reachable go", chosen=False))
    return normal, layer_first


# ----------------------------------------------------------------------------------------- twin calibration
def rms(xs):
    return math.sqrt(sum(x * x for x in xs) / len(xs)) if xs else float("nan")


def corr(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den else float("nan")


def calibration():
    out = {}
    for name in ("fit_globals_only", "fit_holdout_1029b", "fit_position_holdout", "fit_position_all"):
        p = FITS / name / "best.json"
        if not p.exists():
            continue
        f = json.loads(p.read_text())
        row = dict(parameters={k: round(v, 3) for k, v in f["parameters"].items()}, n_train=len(f["train"]), n_heldout=len(f["validation"]))
        for part, key in (("train", "train"), ("heldout", "validation")):
            for tag, src in (("fitted", f.get(key) or []), ("start", f.get(key + "_start") or [])):
                if src:
                    row[f"{part}_force_rmse_{tag}_N"] = round(rms([r["force"] - r["force_real"] for r in src]), 2)
                    row[f"{part}_disp_rmse_{tag}_mm"] = round(rms([r["disp_rms"] for r in src]), 2)
                    row[f"{part}_mean_real_force_N"] = round(sum(r["force_real"] for r in src) / len(src), 2)
                    if tag == "fitted" and len(src) > 2:
                        row[f"{part}_force_corr"] = round(corr([r["force"] for r in src], [r["force_real"] for r in src]), 2)
        out[name] = row
    pushes = []
    f = json.loads((FITS / "fit_position_all" / "best.json").read_text())
    for r, r0 in zip(f["train"], f["train_start"]):
        pushes.append(dict(run=r["run"], marker=int(r["run"].split("-m")[-1]), real_force_N=round(r["force_real"], 3), twin_force_N=round(r["force"], 3),
                           twin_force_start_N=round(r0["force"], 3), disp_rms_mm=round(r["disp_rms"], 3)))
    return out, pushes


def write_csv(name, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 2) if xs else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dec = decisions()
    stk = stacked_counts()
    mov = tower_movement()
    cyc = cycles()
    normal, lf = planning_times()
    cal, pushes = calibration()
    write_csv("decisions.csv", dec)
    write_csv("cycles.csv", cyc)
    write_csv("tower_movement.csv", mov)
    write_csv("planning_times_normal.csv", normal)
    write_csv("planning_times_layer_first.csv", lf)
    write_csv("calibration_pushes.csv", pushes)

    summary = dict(builds={})
    for b in BUILDS:
        d = [r for r in dec if r["build"] == b]
        reasons = {}
        for r in d:
            if r["decision"] == "NO-GO":
                reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        c = [r for r in cyc if r["build"] == b and r["clean"] and r["session"] in CYCLE_SESSIONS[b]]
        m = [r["max_move_mm"] for r in mov if r["build"] == b]
        summary["builds"][b] = dict(
            run=RUN_KIND[b], sessions=BUILDS[b], probes=len(d), blocks_probed=len({r["marker"] // 2 for r in d}),
            go=sum(r["decision"] == "GO" for r in d), no_go=sum(r["decision"] == "NO-GO" for r in d), no_go_reasons=reasons,
            blocks_on_top_last_scan=stk[b]["blocks_on_top"], blocks_on_top=stk[b]["blocks_on_top"] + STACKED_AFTER_LAST_SCAN[b],
            layers_after=ORIGINAL_LAYERS + math.ceil((stk[b]["blocks_on_top"] + STACKED_AFTER_LAST_SCAN[b]) / 3), blocks_in_last_scan=stk[b]["blocks_in_last_scan"],
            collapses=0 if stk[b]["blocks_in_last_scan"] == 54 else None,
            probe_force_go_N=[min((r["probe_force_N"] for r in d if r["decision"] == "GO"), default=None), max((r["probe_force_N"] for r in d if r["decision"] == "GO"), default=None)],
            cycles=len(c), cycle_total_min=dict(median=med([r["total_min"] for r in c]), min=min((r["total_min"] for r in c), default=None), max=max((r["total_min"] for r in c), default=None)),
            cycle_parts_median_min=dict(select=med([r["select_min"] for r in c]), tool_probe=med([r["tool_probe_min"] for r in c]),
                                        update_decide=med([r["update_decide_min"] for r in c]), extract_stack=med([r["extract_stack_min"] for r in c]),
                                        confirm_scan=med([r["confirm_scan_min"] for r in c])),
            tower_move_mm=dict(n=len(m), min=min(m, default=None), median=med(m), max=max(m, default=None), within_6mm=sum(x <= 6.0 for x in m)))
    tot = dict(probes=sum(v["probes"] for v in summary["builds"].values()), go=sum(v["go"] for v in summary["builds"].values()),
               no_go=sum(v["no_go"] for v in summary["builds"].values()), blocks_on_top=sum(v["blocks_on_top"] for v in summary["builds"].values()),
               collapses=0)
    summary["total"] = tot
    summary["planning"] = dict(
        normal=dict(n=len(normal), reach_s_median=med([r["reach_s"] for r in normal]), imagine_s_median=med([r["imagine_s"] for r in normal]),
                    total_s_median=med([r["total_s"] for r in normal]), faces_median=med([r["faces"] for r in normal])),
        layer_first=dict(n=len(lf), total_s_median=med([r["total_s"] for r in lf]), total_s_min=min((r["total_s"] for r in lf), default=None),
                         total_s_max=max((r["total_s"] for r in lf), default=None),
                         successful_draw_s_median=med([r["total_s"] for r in lf if r["chosen"]])))
    summary["calibration"] = cal
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))

    print("REAL ROBOT, decisions after the 10 mm probe")
    for b, v in summary["builds"].items():
        print(f"  build {b} ({v['run']} run, sessions {', '.join(v['sessions'])}): {v['probes']} probes on {v['blocks_probed']} blocks -> {v['go']} GO, {v['no_go']} NO-GO {v['no_go_reasons']}")
        print(f"     blocks taken out and stacked on top: {v['blocks_on_top']} ({v['blocks_on_top_last_scan']} in the last saved scan; tower {ORIGINAL_LAYERS} -> {v['layers_after']} layers), "
              f"blocks seen {v['blocks_in_last_scan']} of 54, collapses {v['collapses']}")
        print(f"     tower movement per extraction (other blocks, max): {v['tower_move_mm']}")
        print(f"     full cycles without a loop restart: {v['cycles']}, total {v['cycle_total_min']} min, parts (median min) {v['cycle_parts_median_min']}")
    print(f"  total: {tot}")
    print("\nCHOOSING A BLOCK (seconds)")
    print(f"  normal run, every face of the tower: {summary['planning']['normal']}")
    print(f"  layer-first draws: {summary['planning']['layer_first']}")
    print("\nTWIN CALIBRATION (69 real pushes)")
    for k, v in cal.items():
        print(f"  {k}: {v}")
    print(f"\nwritten: {OUT.relative_to(ROOT)}/summary.json and csv files")


if __name__ == "__main__":
    main()
