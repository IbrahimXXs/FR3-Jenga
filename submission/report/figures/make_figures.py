#!/usr/bin/env python
"""Figures of the final report, drawn from the logs in this repository.

    python scripts/summarize_sessions.py                 # writes submission/results/*.csv, summary.json
    python submission/report/figures/make_figures.py     # writes the PDF figures next to this file

Needs matplotlib and numpy only. ``fig_sim_policies.pdf`` is drawn when results/sim_baselines/state_231/summary.json exists
(scripts/sim_policy_baselines.py).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RES = ROOT / "submission" / "results"
FITS = ROOT / "results" / "calibration" / "fit"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
C = dict(go="#1b7837", nogo="#c1272d", warn="#e08214", grey="#7f7f7f", blue="#2c6fb7", light="#c6dbef", dark="#1f3b5c", sand="#d8b365")
COL1, COL2 = 3.45, 7.1  # IEEE column and page widths, inches


def rows(name):
    with (RES / name).open() as fh:
        return list(csv.DictReader(fh))


def fig_calibration():
    fit = json.loads((FITS / "fit_position_all" / "best.json").read_text())
    hold = json.loads((FITS / "fit_position_holdout" / "best.json").read_text())
    glob = json.loads((FITS / "fit_globals_only" / "best.json").read_text())
    build = json.loads((FITS / "fit_holdout_1029b" / "best.json").read_text())
    rms = lambda rs: float(np.sqrt(np.mean([(r["force"] - r["force_real"]) ** 2 for r in rs])))  # noqa: E731

    fig, ax = plt.subplots(1, 3, figsize=(COL2, 1.9), gridspec_kw=dict(width_ratios=[1.55, 1.0, 1.05], wspace=0.34))
    # (a) one tower build: contact force of every pushed block, by layer
    second = {}
    for r in fit["train"]:
        if r["run"].startswith("20261029"):
            m = int(r["run"].split("-m")[-1])
            second[m // 2] = r["force_real"]
    layers = sorted({b // 3 for b in second})
    for li, L in enumerate(layers):
        blocks = sorted(b for b in second if b // 3 == L)
        for k, b in enumerate(blocks):
            f = second[b]
            ax[0].bar(li + (k - (len(blocks) - 1) / 2) * 0.27, f, width=0.24, color=C["nogo"] if f > 3 else C["go"], edgecolor="none")
    ax[0].axhline(3.0, color=C["grey"], lw=0.6, ls="--")
    ax[0].text(len(layers) - 0.4, 3.25, "3 N", ha="right", va="bottom", fontsize=6.5, color=C["grey"])
    ax[0].set_xticks(range(len(layers)), [str(L) for L in layers])
    ax[0].set_xlabel("layer (0 = bottom)")
    ax[0].set_ylabel("contact force of a 10-15 mm push (N)")
    ax[0].bar([0], [0], color=C["go"], label="loose")
    ax[0].bar([0], [0], color=C["nogo"], label="carries load")
    ax[0].legend(frameon=False, loc="upper right", handlelength=1.0, borderaxespad=0.1)
    ax[0].set_title("(a) real tower: three blocks per layer", loc="left")
    # (b) twin against real, all 69 pushes
    real = np.array([r["force_real"] for r in fit["train"]])
    twin = np.array([r["force"] for r in fit["train"]])
    start = np.array([r["force"] for r in fit["train_start"]])
    ax[1].plot([0, 16], [0, 16], color=C["grey"], lw=0.6, ls="--")
    ax[1].scatter(real, np.clip(start, 0, 16), s=7, marker="x", color=C["grey"], linewidths=0.6, label="before the fit")
    ax[1].scatter(real, np.clip(twin, 0, 16), s=9, color=C["blue"], edgecolors="none", label="fitted twin")
    ax[1].set_xlim(0, 16)
    ax[1].set_ylim(0, 16)
    ax[1].set_xticks([0, 4, 8, 12, 16])
    ax[1].set_yticks([0, 4, 8, 12, 16])
    ax[1].set_xlabel("real contact force (N)")
    ax[1].set_ylabel("twin contact force (N)")
    ax[1].legend(frameon=False, loc="upper left", handletextpad=0.2, borderaxespad=0.1)
    ax[1].set_title(f"(b) 69 pushes, r = {np.corrcoef(real, twin)[0, 1]:.2f}", loc="left")
    # (c) held-out force error of each twin model
    names = ["start", "global", "per\nbuild", "start", "per\nblock"]
    vals = [rms(glob["validation_start"]), rms(glob["validation"]), rms(build["validation"]), rms(hold["validation_start"]), rms(hold["validation"])]
    cols = [C["grey"], C["light"], C["light"], C["grey"], C["blue"]]
    xs = [0, 1, 2, 3.5, 4.5]
    ax[2].bar(xs, vals, width=0.8, color=cols, edgecolor="none")
    for x, v in zip(xs, vals):
        ax[2].text(x, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax[2].set_xticks(xs, names, fontsize=6.5)
    ax[2].set_ylabel("held-out force RMSE (N)")
    ax[2].set_ylim(0, 5.6)
    ax[2].set_yticks([0, 1, 2, 3, 4])
    ax[2].axvline(2.75, color=C["grey"], lw=0.5, ls=":")
    ax[2].text(1.0, 5.5, "every 4th push\nheld out (n=16)", ha="center", va="top", fontsize=6)
    ax[2].text(4.0, 5.5, "repeat pushes\nheld out (n=11)", ha="center", va="top", fontsize=6)
    ax[2].set_title("(c) twin model variants", loc="left")
    fig.savefig(HERE / "fig_calibration.pdf")
    plt.close(fig)


def fig_filter():
    d = rows("decisions.csv")
    fig, ax = plt.subplots(figsize=(COL1, 1.85))
    cap = 40.0
    style = {"GO": dict(marker="o", color=C["go"], label="GO"),
             "tower risk (collapse, tip or movement)": dict(marker="s", color=C["nogo"], label="NO-GO: tower risk"),
             "placement risk": dict(marker="D", color=C["warn"], label="NO-GO: placement risk"),
             "probe not explained by the twin": dict(marker="X", color=C["grey"], label="NO-GO: probe not explained")}
    seen = set()
    for r in d:
        key = "GO" if r["decision"] == "GO" else r["reason"]
        s = style[key]
        x, y = max(float(r["probe_force_N"]), 0.05), min(float(r["tower_move"]), cap)
        ax.scatter(x, y, s=22 if key == "GO" else 26, marker=s["marker"], facecolors=s["color"] if r["build"] == "A" else "none",
                   edgecolors=s["color"], linewidths=0.9, label=s["label"] if key not in seen else None, zorder=3)
        seen.add(key)
        if float(r["tower_move"]) > cap:
            ax.annotate("", xy=(x, cap + 3.2), xytext=(x, cap + 0.6), arrowprops=dict(arrowstyle="-|>", color=s["color"], lw=0.7))
    ax.axhline(25, color=C["dark"], lw=0.6, ls="--")
    ax.text(7.6, 25.7, "movement limit", fontsize=6.3, color=C["dark"], va="bottom", ha="right")
    ax.set_xscale("log")
    ax.set_xlim(0.045, 8)
    ax.set_ylim(0, cap + 4)
    ax.set_xticks([0.1, 0.3, 1, 3], ["0.1", "0.3", "1", "3"])
    ax.set_xlabel("measured probe force (N)")
    ax.set_ylabel("forecast tower movement after\nthe belief update (mm + 2 deg)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.95), handletextpad=0.1, borderaxespad=0.1, fontsize=6.3)
    fig.savefig(HERE / "fig_filter.pdf")
    plt.close(fig)


def fig_speed():
    normal = rows("planning_times_normal.csv")
    lf = rows("planning_times_layer_first.csv")
    cyc = [r for r in rows("cycles.csv") if r["clean"] == "True" and r["session"] in ("ts4", "lf1213")]
    fig, ax = plt.subplots(1, 2, figsize=(COL2, 1.65), gridspec_kw=dict(width_ratios=[1.0, 1.75], wspace=0.28))
    rng = np.random.default_rng(3)
    a = np.array([float(r["total_s"]) for r in normal]) / 60
    b = np.array([float(r["total_s"]) for r in lf if r["chosen"] == "True"]) / 60
    miss = np.array([float(r["total_s"]) for r in lf if r["chosen"] != "True"]) / 60
    for i, (v, col) in enumerate(((a, C["grey"]), (b, C["blue"]))):
        ax[0].scatter(i + rng.uniform(-0.13, 0.13, len(v)), v, s=11, color=col, edgecolors="none", alpha=0.85, zorder=3)
        ax[0].hlines(np.median(v), i - 0.27, i + 0.27, color=C["dark"], lw=1.2, zorder=4)
        ax[0].text(i + 0.31, np.median(v), f"{np.median(v):.1f}", va="center", fontsize=7)
    ax[0].scatter(1 + rng.uniform(-0.1, 0.1, len(miss)), miss, s=11, facecolors="none", edgecolors=C["blue"], linewidths=0.7, zorder=3)
    ax[0].set_xticks([0, 1], [f"normal run\n(whole tower, n={len(a)})", f"layer-first\n(one layer, n={len(b)})"])
    ax[0].set_xlim(-0.55, 1.7)
    ax[0].set_ylim(0, 12.5)
    ax[0].set_ylabel("time to choose a block (min)")
    ax[0].set_title("(a) reach checks + imagination", loc="left")
    parts = [("select_min", "choose a block", C["dark"]), ("tool_probe_min", "tool pick-up and probe", C["blue"]),
             ("update_decide_min", "belief update, decision", C["sand"]), ("decision_to_stacked_min", "push, pull, stack, confirming scan", C["light"])]
    for yi, run in enumerate(("layer-first", "normal")):
        rs = [r for r in cyc if r["run"] == run]
        left = 0.0
        for key, label, col in parts:
            v = float(np.median([float(r[key]) for r in rs]))
            ax[1].barh(yi, v, left=left, color=col, edgecolor="white", lw=0.5, height=0.55, label=label if yi == 0 else None)
            if v > 1.2:
                ax[1].text(left + v / 2, yi, f"{v:.1f}", ha="center", va="center", fontsize=6.5, color="white" if col in (C["dark"], C["blue"]) else "black")
            left += v
        tot = float(np.median([float(r["total_min"]) for r in rs]))
        ax[1].text(left + 0.4, yi, f"median cycle {tot:.1f} min (n={len(rs)})", va="center", fontsize=7)
    ax[1].set_yticks([0, 1], ["layer-first\nrun", "normal\nrun"])
    ax[1].set_xlim(0, 40)
    ax[1].set_ylim(-0.5, 2.55)
    ax[1].set_xlabel("minutes per block, scan to confirmed stack (median of each part)")
    ax[1].legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 0.99), columnspacing=1.0, handlelength=1.0, borderaxespad=0.0)
    ax[1].set_title("(b) one full cycle", loc="left")
    fig.savefig(HERE / "fig_speed.pdf")
    plt.close(fig)


def fig_sim_policies():
    p = ROOT / "results" / "sim_baselines" / "state_231" / "summary.json"
    if not p.exists():
        print("  (no simulated baselines yet: fig_sim_policies.pdf skipped)")
        return
    s = json.loads(p.read_text())["policies"]
    order = ["random", "top-down", "nominal twin", "twin, no probe", "full"]
    labels = ["random", "top-down\nheuristic", "nominal\ntwin", "calibrated\ntwin", "calibrated twin\n+ probe (ours)"]
    fig, ax = plt.subplots(figsize=(COL1, 1.85))
    w = 0.38
    for k, (fam, name, col) in enumerate((("B", "truth inside the belief", C["blue"]), ("S", "load carriers shuffled", C["warn"]))):
        if not s[fam][order[0]]["n"]:
            continue
        v = [100 * s[fam][o]["unsafe"] for o in order]
        st = [100 * s[fam][o]["stop"] for o in order]
        x = np.arange(len(order)) + (k - 0.5) * w
        ax.bar(x, v, width=w, color=col, edgecolor="none", label=f"{name} (n={s[fam][order[0]]['n']})")
        for xi, vi, si in zip(x, v, st):
            ax.text(xi, vi + 1.2, f"{vi:.0f}", ha="center", va="bottom", fontsize=6.3)
            if si > 0:
                ax.text(xi, -1.5, f"declines\n{si:.0f}%", ha="center", va="top", fontsize=5.2, color=C["grey"])
    ax.set_xticks(range(len(order)), labels, fontsize=6.3)
    ax.tick_params(axis="x", pad=13)
    ax.set_ylabel("unsafe first extraction (%)")
    ax.set_ylim(0, 100)
    ax.set_ylim(0, 112)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, borderaxespad=0.2)
    fig.savefig(HERE / "fig_sim_policies.pdf")
    plt.close(fig)


def fig_placement():
    """Cell layout chosen in simulation: tower placement by the number of fully reachable blocks, tool socket by joint travel."""
    tw = json.loads((ROOT / "results" / "two-step" / "tower_place_study_45_noriser.json").read_text())["results"]
    tool = json.loads((ROOT / "results" / "tool-view" / "placement_study.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(COL1, 1.45), gridspec_kw=dict(width_ratios=[1.0, 1.12], wspace=0.5))
    rows = [r for r in tw if abs(r["lateral"]) < 1e-9]
    ds, ys = sorted({r["dist"] for r in rows}), sorted({r["yaw"] for r in rows})
    grid = np.array([[next(r["doable"] for r in rows if r["dist"] == d and r["yaw"] == y) for d in ds] for y in ys])
    im = ax[0].imshow(grid, origin="lower", cmap="YlGn", vmin=grid.min() - 4, vmax=grid.max() + 2, aspect="auto")
    for i, y in enumerate(ys):
        for j, d in enumerate(ds):
            ax[0].text(j, i, str(grid[i, j]), ha="center", va="center", fontsize=6.2, color="black")
    j0, i0 = ds.index(0.38), ys.index(45.0)
    ax[0].add_patch(plt.Rectangle((j0 - 0.5, i0 - 0.5), 1, 1, fill=False, edgecolor=C["nogo"], lw=1.3))
    ax[0].set_xticks(range(len(ds)), [f"{100 * d:.0f}" for d in ds])
    ax[0].set_yticks(range(len(ys)), [f"{y:g}" for y in ys])
    ax[0].set_xlabel("tower distance (cm)")
    ax[0].set_ylabel("tower yaw (deg)")
    ax[0].set_title(f"(a) reachable blocks of {rows[0]['of']}", loc="left")
    for sp in ("top", "right"):
        ax[0].spines[sp].set_visible(True)
    pts = [a for a in tool["all"] if a["ok"]]
    sc = ax[1].scatter([-a["y"] for a in pts], [a["x"] for a in pts], c=[a["cost"] for a in pts], s=5.5, cmap="viridis_r", edgecolors="none", marker="s")
    d = tool["tower_dist"]
    ax[1].add_patch(plt.Circle((0, d), 0.25, fill=False, ls="--", lw=0.6, color=C["grey"]))
    ax[1].add_patch(plt.Rectangle((-0.076, d - 0.076), 0.152, 0.152, angle=45, rotation_point="center", facecolor=C["sand"], edgecolor="black", lw=0.5))
    ax[1].add_patch(plt.Circle((0, 0), 0.06, facecolor=C["dark"], edgecolor="none"))
    best = tool["best"][0]
    ax[1].scatter([-best["y"]], [best["x"]], marker="*", s=70, facecolor=C["nogo"], edgecolor="white", linewidths=0.5, zorder=5)
    ax[1].text(0.0, -0.13, "robot", ha="center", va="top", fontsize=5.8, color=C["dark"])
    ax[1].text(0.14, d + 0.03, "tower", ha="left", va="center", fontsize=5.8)
    ax[1].text(-best["y"] - 0.03, best["x"] + 0.07, "socket", ha="center", va="bottom", fontsize=5.8, color=C["nogo"])
    ax[1].set_aspect("equal")
    ax[1].set_xlim(-0.66, 0.66)
    ax[1].set_ylim(-0.4, 0.6)
    ax[1].set_xticks([-0.5, 0, 0.5])
    ax[1].set_yticks([0, 0.5])
    ax[1].set_xlabel("sideways (m)")
    ax[1].set_ylabel("forward (m)")
    cb = fig.colorbar(sc, ax=ax[1], fraction=0.05, pad=0.04)
    cb.ax.tick_params(labelsize=5.5, length=2)
    cb.set_label("joint travel (rad)", fontsize=6)
    ax[1].set_title("(b) tool socket", loc="left")
    fig.savefig(HERE / "fig_placement.pdf")
    plt.close(fig)


def sim_table():
    """submission/report/sim_table.tex from the simulated policy comparison (scripts/sim_policy_baselines.py)."""
    p = ROOT / "results" / "sim_baselines" / "state_231" / "summary.json"
    if not p.exists():
        print("  (no simulated baselines yet: sim_table.tex not written)")
        return
    s = json.loads(p.read_text())
    pol = s["policies"]
    rows = [("random", "Random block"), ("top-down", "Top-down heuristic"), ("nominal twin", "Uncalibrated twin"),
            ("twin, no probe", "Calibrated twin, no probe"), ("full", "Calibrated twin + probe (ours)")]
    pct = lambda v: "--" if v is None else f"{100 * v:.0f}\\,\\%"  # noqa: E731
    mv = lambda v: "--" if v is None else f"{v:.0f}"  # noqa: E731
    out = ["\\begin{table}[t]",
           f"\\caption{{Selection policies compared in the twin (simulation): first extraction from the real scan of build B, {s['candidates']} candidate blocks. "
           "Unsafe: collapse, tipped block or missed slot under the truth. Move: mean tower movement (mm $+\\,2\\cdot$deg, capped at 100; go-rule limit 25)}",
           "\\label{tab:sim}", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
           "\\begin{tabular}{@{}L{3.0cm}cccc@{}}", "\\toprule",
           f" & \\multicolumn{{2}}{{c}}{{In the belief ($n={pol['B']['random']['n']}$)}} & \\multicolumn{{2}}{{c}}{{Shuffled ($n={pol['S']['random']['n']}$)}} \\\\",
           "Policy & unsafe & move & unsafe & move \\\\", "\\midrule"]
    for key, name in rows:
        b_, s_ = pol["B"][key], pol["S"][key]
        bold = (lambda t: f"\\textbf{{{t}}}") if key == "full" else (lambda t: t)
        out.append(" & ".join([bold(name), pct(b_["unsafe"]), mv(b_["move_mm"]), pct(s_["unsafe"]), mv(s_["move_mm"])]) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    (HERE.parent / "sim_table.tex").write_text("\n".join(out))


if __name__ == "__main__":
    sim_table()
    for f in (fig_calibration, fig_filter, fig_speed, fig_placement, fig_sim_policies):
        f()
        print("drawn:", f.__name__)
