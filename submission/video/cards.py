"""Title cards, chart cards and on-screen labels of the demonstration video (PIL + matplotlib).

Imported by build_video.py; `python submission/video/cards.py` writes every static card to assets/cards/ for a look.
All numbers come from submission/results/ (scripts/summarize_sessions.py) and the calibration fit files.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CARDS = HERE / "assets" / "cards"
W, H = 1920, 1080
BG, PANEL, TEXT, MUTED = "#0e141b", "#18222d", "#f2f5f7", "#9fb0c0"
REAL, SIM, GO, NOGO, GOLD = "#4da3ff", "#ffa34d", "#3ddc84", "#ff5c5c", "#ffd166"
AVENIR = "/System/Library/Fonts/Avenir Next.ttc"
WEIGHT = dict(bold=0, demi=2, medium=5, regular=7, heavy=8)


def font(size, weight="medium"):
    try:
        return ImageFont.truetype(AVENIR, size, index=WEIGHT[weight])
    except OSError:  # another machine: any sans serif
        return ImageFont.truetype("DejaVuSans.ttf", size)


def rgba(hex_, a=255):
    h = hex_.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) + (a,)


def canvas(color=None):
    return Image.new("RGBA", (W, H), rgba(color, 255) if color else (0, 0, 0, 0))


ARROW_FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"


def _parts(s, f):
    """Text split so that arrows (missing from Avenir Next) are drawn with a font that has them."""
    out = []
    for k, seg in enumerate(s.split("→")):
        if k:
            try:
                out.append(("→", ImageFont.truetype(ARROW_FONT, f.size)))
            except OSError:
                out.append(("->", f))
        if seg:
            out.append((seg, f))
    return out


def text_w(d, s, f):
    return int(sum(d.textlength(t, font=ff) for t, ff in _parts(s, f)))


def T(d, xy, s, font=None, fill=None):
    x, y = xy
    for t, ff in _parts(s, font):
        d.text((x, y), t, font=ff, fill=fill)
        x += d.textlength(t, font=ff)


def wrap(d, s, f, width):
    lines, cur = [], ""
    for word in s.split():
        t = (cur + " " + word).strip()
        if text_w(d, t, f) <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = word
    return lines + ([cur] if cur else [])


def pill(im, xy, label, color, size=30, pad=(22, 12), fg="#0e141b", weight="demi", alpha=235):
    d = ImageDraw.Draw(im)
    f = font(size, weight)
    w, h = text_w(d, label, f) + 2 * pad[0], size + 2 * pad[1] + 6
    x, y = xy
    d.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=rgba(color, alpha))
    T(d, (x + pad[0], y + pad[1] - 2), label, font=f, fill=fg)
    return w, h


def badge(kind, extra=""):
    """Top-left label saying whether a clip is hardware or simulation."""
    im = canvas()
    label = {"real": "REAL ROBOT  ·  hardware", "sim": "SIMULATION  ·  digital twin (MuJoCo)", "both": "SIMULATION (left)  +  REAL wrist camera (right)"}[kind]
    if extra:
        label += "  ·  " + extra
    pill(im, (48, 40), label, {"real": REAL, "sim": SIM, "both": GOLD}[kind], size=32)
    return im


def chip(label, sub="", y=150, color=TEXT, x=48, sub_color=MUTED):
    """A step caption (by default on the left under the badge)."""
    im = canvas()
    d = ImageDraw.Draw(im)
    f, fs = font(46, "demi"), font(30, "medium")
    w = max(text_w(d, label, f), text_w(d, sub, fs) if sub else 0) + 56
    h = 78 + (44 if sub else 0)
    d.rounded_rectangle([x, y, x + w, y + h], radius=16, fill=rgba(BG, 205))
    d.rectangle([x, y, x + 8, y + h], fill=rgba(color))
    T(d, (x + 32, y + 12), label, font=f, fill=TEXT)
    if sub:
        T(d, (x + 32, y + 70), sub, font=fs, fill=rgba(sub_color) if sub_color.startswith("#") else sub_color)
    return im


def pipeline_card():
    """The eight stages of one round: real-robot stages and twin stages."""
    im = canvas(BG)
    d = ImageDraw.Draw(im)
    fh, fs, fn, fl = font(60, "bold"), font(30, "regular"), font(31, "demi"), font(22, "medium")
    d.rectangle([120, 150, 132, 222], fill=rgba(GOLD))
    T(d, (160, 148), "One round of the closed loop", font=fh, fill=TEXT)
    T(d, (160, 232), "every round ends with a new scan, so the next decision starts from measurements", font=fs, fill=MUTED)
    stages = [("Scan", "wrist camera", REAL), ("Reconstruct", "digital twin", SIM), ("Choose", "imagined rollouts", SIM), ("Probe", "10 mm push", REAL),
              ("Decide", "safety filter", SIM), ("Push 40 %", "with the tool", REAL), ("Pull, place", "gripper", REAL), ("Align", "confirm", REAL)]
    bw, bh, gap = 204, 150, 18
    x0 = (W - (len(stages) * bw + (len(stages) - 1) * gap)) // 2
    y = 430
    for k, (a, b2, col) in enumerate(stages):
        x = x0 + k * (bw + gap)
        d.rounded_rectangle([x, y, x + bw, y + bh], radius=18, fill=rgba(PANEL), outline=rgba(col), width=4)
        T(d, (x + 16, y + 14), str(k + 1), font=fl, fill=rgba(col))
        T(d, (x + (bw - text_w(d, a, fn)) // 2, y + 44), a, font=fn, fill=TEXT)
        T(d, (x + (bw - text_w(d, b2, fl)) // 2, y + 96), b2, font=fl, fill=MUTED)
        if k < len(stages) - 1:
            d.polygon([(x + bw + 6, y + bh // 2 - 9), (x + bw + gap - 4, y + bh // 2), (x + bw + 6, y + bh // 2 + 9)], fill=rgba(MUTED))
    d.line([(x0 + bw // 2, y + bh + 14), (x0 + bw // 2, y + bh + 60), (x0 + 7 * (bw + gap) + bw // 2, y + bh + 60), (x0 + 7 * (bw + gap) + bw // 2, y + bh + 14)],
           fill=rgba(MUTED), width=4)
    d.polygon([(x0 + bw // 2 - 10, y + bh + 26), (x0 + bw // 2, y + bh + 8), (x0 + bw // 2 + 10, y + bh + 26)], fill=rgba(MUTED))
    pill(im, (x0, y + bh + 110), "real robot", REAL, size=28)
    pill(im, (x0 + 230, y + bh + 110), "digital twin (simulation)", SIM, size=28)
    return im


def panel(title, rows, x=1250, y=150, width=620, accent=GOLD, foot="", alpha=215):
    """A semi-transparent information panel on the right: rows are (left, right) pairs or plain strings."""
    im = canvas()
    d = ImageDraw.Draw(im)
    ft, fr, ff = font(36, "demi"), font(30, "medium"), font(24, "regular")
    line = 50
    foot_lines = wrap(d, foot, ff, width - 60) if foot else []
    h = 84 + line * len(rows) + (18 + 32 * len(foot_lines) if foot_lines else 0) + 18
    d.rounded_rectangle([x, y, x + width, y + h], radius=18, fill=rgba(BG, alpha))
    d.rectangle([x, y, x + width, y + 6], fill=rgba(accent))
    T(d, (x + 30, y + 24), title, font=ft, fill=TEXT)
    yy = y + 84
    for r in rows:
        if isinstance(r, str):
            T(d, (x + 30, yy), r, font=fr, fill=TEXT)
        else:
            T(d, (x + 30, yy), r[0], font=fr, fill=TEXT)
            T(d, (x + width - 30 - text_w(d, r[1], fr), yy), r[1], font=fr, fill=rgba(r[2]) if len(r) > 2 else MUTED)
        yy += line
    for k, l in enumerate(foot_lines):
        T(d, (x + 30, yy + 14 + 32 * k), l, font=ff, fill=MUTED)
    return im


def planning_control_card():
    """Title card of the motion planning and control part: the three planning levels, the controller and the supervisor."""
    im = canvas(BG)
    d = ImageDraw.Draw(im)
    fh, fs, fn, fl = font(64, "bold"), font(30, "regular"), font(36, "demi"), font(26, "medium")
    d.rectangle([120, 130, 132, 206], fill=rgba(REAL))
    T(d, (160, 128), "Motion planning and control", font=fh, fill=TEXT)
    T(d, (160, 214), "from one chosen block to joint commands at 1 kHz", font=fs, fill=MUTED)
    boxes = [("Task level", "which block, which end, push depth, grasp and free slot", SIM),
             ("Path level", "RRT-Connect in 7 joints; checked straight lines for contact", REAL),
             ("Trajectory level", "rest-to-rest quintic, 15 % of the limits, 1 kHz samples", REAL),
             ("Control", "joint impedance at 1 kHz on the real arm", REAL)]
    bw, bh, gap = 390, 230, 34
    x0 = (W - (len(boxes) * bw + (len(boxes) - 1) * gap)) // 2
    y = 360
    for k, (a_, b_, col) in enumerate(boxes):
        x = x0 + k * (bw + gap)
        d.rounded_rectangle([x, y, x + bw, y + bh], radius=20, fill=rgba(PANEL), outline=rgba(col), width=4)
        T(d, (x + 26, y + 24), a_, font=fn, fill=rgba(col))
        for j, line in enumerate(wrap(d, b_, fl, bw - 52)):
            T(d, (x + 26, y + 84 + 36 * j), line, font=fl, fill=TEXT)
        if k < len(boxes) - 1:
            d.polygon([(x + bw + 6, y + bh // 2 - 12), (x + bw + gap - 4, y + bh // 2), (x + bw + 6, y + bh // 2 + 12)], fill=rgba(MUTED))
    sy = y + bh + 70
    d.rounded_rectangle([x0, sy, x0 + 4 * bw + 3 * gap, sy + 120], radius=20, fill=rgba(PANEL), outline=rgba(NOGO), width=4)
    T(d, (x0 + 26, sy + 20), "Supervisor", font=fn, fill=rgba(NOGO))
    T(d, (x0 + 26, sy + 70), "stops a move when the tracking error passes 0.08 rad or the force jumps by 17 N in a push; the robot then plans again from where it is",
      font=fl, fill=TEXT)
    cx = x0 + 3 * (bw + gap) + bw // 2
    d.line([(cx, sy - 4), (cx, y + bh + 22)], fill=rgba(NOGO), width=5)
    d.polygon([(cx - 13, y + bh + 26), (cx, y + bh + 4), (cx + 13, y + bh + 26)], fill=rgba(NOGO))
    return im


def title_overlay():
    im = canvas()
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, H], fill=rgba(BG, 172))
    f1, f2, f3, f4 = font(88, "bold"), font(40, "medium"), font(36, "demi"), font(30, "regular")
    y = 250
    for line in ("Towards Autonomous", "Jenga Manipulation"):
        T(d, ((W - text_w(d, line, f1)) // 2, y), line, font=f1, fill=TEXT)
        y += 108
    s = "Probe-then-extract with a calibrated digital twin and a predictive safety filter"
    T(d, ((W - text_w(d, s, f2)) // 2, y + 26), s, font=f2, fill=rgba(GOLD))
    s = "Ibrahim Alsarraj   ·   Yuhao Wang   ·   Ali Alghfeli"
    T(d, ((W - text_w(d, s, f3)) // 2, y + 150), s, font=f3, fill=TEXT)
    s = "ROB8501 Motion Planning and Control in the Age of AI  ·  Final Project  ·  Group 4  ·  MBZUAI"
    T(d, ((W - text_w(d, s, f4)) // 2, y + 212), s, font=f4, fill=MUTED)
    return im


def text_card(header, lines, accent=GOLD, footer=""):
    im = canvas(BG)
    d = ImageDraw.Draw(im)
    fh, fl, ff = font(60, "bold"), font(38, "medium"), font(30, "regular")
    d.rectangle([120, 150, 132, 222], fill=rgba(accent))
    T(d, (160, 148), header, font=fh, fill=TEXT)
    y = 290
    for item in lines:
        col, s = (item if isinstance(item, tuple) else (TEXT, item))
        tag = None
        if s.startswith("[") and "]" in s:
            tag, s = s[1:s.index("]")], s[s.index("]") + 1:].strip()
        x = 160
        if tag:
            w, _ = pill(im, (x, y + 2), tag, col, size=26, pad=(16, 8))
            x += w + 22
        for k, l in enumerate(wrap(d, s, fl, W - x - 150)):
            T(d, (x, y + 54 * k), l, font=fl, fill=TEXT)
        y += 54 * max(1, len(wrap(d, s, fl, W - x - 150))) + 34
    if footer:
        T(d, (160, H - 250), footer, font=ff, fill=MUTED)
    return im


def results_card():
    s = json.loads((ROOT / "submission" / "results" / "summary.json").read_text())
    t = s["total"]
    im = canvas(BG)
    d = ImageDraw.Draw(im)
    fh, fn, fl, fs = font(60, "bold"), font(150, "bold"), font(36, "medium"), font(30, "regular")
    d.rectangle([120, 120, 132, 192], fill=rgba(REAL))
    T(d, (160, 118), "Results on the real robot", font=fh, fill=TEXT)
    T(d, (160, 200), "two tower builds  ·  Franka FR3, no wrist force sensor", font=fs, fill=MUTED)
    cells = [(str(t["probes"]), "probes", TEXT), (f"{t['go']} / {t['no_go']}", "GO / NO-GO decisions", GOLD),
             (str(t["blocks_on_top"]), "blocks restacked on top", GO), (str(t["collapses"]), "collapses", GO)]
    xs = [160, 430, 1030, 1540]
    for (num, lab, col), x in zip(cells, xs):
        T(d, (x, 330), num, font=fn, fill=rgba(col))
        T(d, (x + 6, 520), lab, font=fl, fill=TEXT)
    c = s["calibration"]["fit_position_holdout"]
    a, b = s["builds"]["A"]["cycle_total_min"]["median"], s["builds"]["B"]["cycle_total_min"]["median"]
    rows = [f"Twin force error on held-out pushes:  {c['heldout_force_rmse_start_N']:.2f} N  →  {c['heldout_force_rmse_fitted_N']:.2f} N",
            f"Full cycle per block:  {a:.1f} min  →  {b:.1f} min with the layer-first run",
            "54 of 54 blocks present in the final scan of both builds"]
    y = 660
    for r in rows:
        d.ellipse([166, y + 18, 180, y + 32], fill=rgba(REAL))
        T(d, (204, y), r, font=fl, fill=TEXT)
        y += 66
    return im


def _dark_axes(ax):
    ax.set_facecolor(BG)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=20)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def _fig_to_image(fig):
    fig.canvas.draw()
    im = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return im.resize((W, H))


def _fit(name):
    return json.loads((ROOT / "results" / "calibration" / "fit" / name / "best.json").read_text())


def hazard_card(stage=2):
    """Contact force of every pushed block of one build, by layer. stage 1: bars only; 2: with the annotations."""
    fit = _fit("fit_position_all")
    second = {int(r["run"].split("-m")[-1]) // 2: r["force_real"] for r in fit["train"] if r["run"].startswith("20261029")}
    layers = sorted({b // 3 for b in second})
    plt.rcParams.update({"font.family": "Avenir Next", "font.size": 22})
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
    ax = fig.add_axes([0.09, 0.2, 0.84, 0.56])
    _dark_axes(ax)
    for li, L in enumerate(layers):
        blocks = sorted(b for b in second if b // 3 == L)
        for k, b in enumerate(blocks):
            f = second[b]
            ax.bar(li + (k - (len(blocks) - 1) / 2) * 0.27, f, width=0.24, color=NOGO if f > 3 else GO)
    ax.axhline(3.0, color=MUTED, lw=1.5, ls="--")
    ax.set_xticks(range(len(layers)), [str(L) for L in layers])
    ax.set_xlabel("layer of the tower (0 = bottom)", fontsize=24, labelpad=12)
    ax.set_ylabel("force to push the block (N)", fontsize=24, labelpad=12)
    fig.text(0.09, 0.9, "Which block carries the load?", color=TEXT, fontsize=50, fontweight="bold")
    fig.text(0.09, 0.835, "Measured on the real tower: three blocks per layer, pushed 10 to 15 mm", color=MUTED, fontsize=26)
    if stage >= 2:
        fig.text(0.60, 0.66, "carries load: 5 to 13 N", color=NOGO, fontsize=30, fontweight="bold")
        fig.text(0.60, 0.61, "loose: under 1 N", color=GO, fontsize=30, fontweight="bold")
        fig.text(0.60, 0.555, "the difference: tenths of a millimetre", color=TEXT, fontsize=26)
    return _fig_to_image(fig)


def calibration_card():
    fit, hold = _fit("fit_position_all"), _fit("fit_position_holdout")
    rms = lambda rs: float(np.sqrt(np.mean([(r["force"] - r["force_real"]) ** 2 for r in rs])))  # noqa: E731
    real = np.array([r["force_real"] for r in fit["train"]])
    twin = np.array([r["force"] for r in fit["train"]])
    start = np.array([r["force"] for r in fit["train_start"]])
    plt.rcParams.update({"font.family": "Avenir Next", "font.size": 22})
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
    ax = fig.add_axes([0.09, 0.2, 0.36, 0.56])
    _dark_axes(ax)
    ax.plot([0, 16], [0, 16], color=MUTED, lw=1.5, ls="--")
    ax.scatter(real, np.clip(start, 0, 16), s=70, marker="x", color=MUTED, linewidths=2, label="before the fit")
    ax.scatter(real, np.clip(twin, 0, 16), s=90, color=REAL, label="calibrated twin")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 16)
    ax.set_xlabel("real contact force (N)", fontsize=24, labelpad=10)
    ax.set_ylabel("twin contact force (N)", fontsize=24, labelpad=10)
    leg = ax.legend(frameon=False, loc="upper left", fontsize=22)
    for t in leg.get_texts():
        t.set_color(TEXT)
    a, b = rms(hold["validation_start"]), rms(hold["validation"])
    fig.text(0.09, 0.9, "Calibrating the digital twin on real pushes", color=TEXT, fontsize=50, fontweight="bold")
    fig.text(0.09, 0.835, "69 pushes on the real tower  ·  one thickness parameter per physical block", color=MUTED, fontsize=26)
    fig.text(0.54, 0.62, "Force error on pushes the fit never saw", color=MUTED, fontsize=28)
    fig.text(0.54, 0.47, f"{a:.1f} N", color=MUTED, fontsize=90, fontweight="bold")
    fig.text(0.705, 0.475, "→", color=TEXT, fontsize=70, fontname="Arial Unicode MS")
    fig.text(0.775, 0.47, f"{b:.1f} N", color=GO, fontsize=90, fontweight="bold")
    fig.text(0.54, 0.39, "Knowing which block carries the load", color=TEXT, fontsize=26)
    fig.text(0.54, 0.345, "is what makes the twin predictive.", color=TEXT, fontsize=26)
    return _fig_to_image(fig)


def speed_card(stage=3):
    """stage 1: the normal run; 2: + the layer-first steps; 3: + the measured result."""
    res = ROOT / "submission" / "results"
    s = json.loads((res / "summary.json").read_text())
    pn, pl = s["planning"]["normal"]["total_s_median"], s["planning"]["layer_first"]["successful_draw_s_median"]
    ca, cb = s["builds"]["A"]["cycle_total_min"]["median"], s["builds"]["B"]["cycle_total_min"]["median"]
    im = canvas(BG)
    d = ImageDraw.Draw(im)
    fh, fl, fs, fb = font(60, "bold"), font(36, "medium"), font(28, "regular"), font(34, "demi")
    d.rectangle([120, 110, 132, 182], fill=rgba(GOLD))
    T(d, (160, 108), "How we made it faster", font=fh, fill=TEXT)
    T(d, (160, 190), "same safety conditions, less time before the robot moves", font=fs, fill=MUTED)
    # left column: what changes
    y = 290
    T(d, (160, y), "Normal run", font=fb, fill=rgba(MUTED))
    T(d, (160, y + 50), "every face of the whole tower is checked", font=fl, fill=TEXT)
    T(d, (160, y + 98), "and imagined before each move", font=fl, fill=TEXT)
    if stage >= 2:
        y = 500
        T(d, (160, y), "Layer-first run", font=fb, fill=rgba(GOLD))
        steps = ["draw one full layer at random", "check its 6 faces in parallel", "take the first face that passes the safety filter",
                 "plan the placement at the same time", "cheaper twin rollouts: 7 ms → 0.8 ms per step"]
        for k, t in enumerate(steps):
            yy = y + 56 + 58 * k
            d.ellipse([160, yy + 4, 204, yy + 48], fill=rgba(GOLD))
            n = str(k + 1)
            T(d, (182 - text_w(d, n, fs) // 2, yy + 9), n, font=fs, fill=BG)
            T(d, (226, yy), t, font=fl, fill=TEXT)
    if stage >= 1:
        x0, bw = 1130, 620
        for k, (lab, a, b, unit, mx) in enumerate((("Choosing a block", pn, pl, "s", pn), ("Full cycle per block", ca, cb, "min", ca))):
            y = 300 + 300 * k
            T(d, (x0, y), lab, font=fb, fill=TEXT)
            for j, (v, col, nm) in enumerate(((a, MUTED, "normal"), (b, GO, "layer-first"))[:2 if stage >= 3 else 1]):
                yy = y + 62 + 86 * j
                d.rounded_rectangle([x0, yy, x0 + int(bw * v / mx), yy + 62], radius=10, fill=rgba(col))
                val = f"{v:.0f} {unit}" if unit == "s" else f"{v:.1f} {unit}"
                T(d, (x0 + 18, yy + 10), f"{nm}", font=fs, fill=BG)
                T(d, (x0 + int(bw * v / mx) + 18, yy + 8), val, font=fb, fill=rgba(col))
        if stage >= 3:
            T(d, (x0, 890), f"{pn / pl:.0f}× faster to choose  ·  {ca / cb:.1f}× faster per block", font=fl, fill=rgba(GO))
    return im


def disclosure_card():
    return text_card("Simulation, hardware and human involvement", [
        (SIM, "[SIMULATION] MuJoCo digital twin, built from real scans. Gripper and carry path are drawn for display."),
        (REAL, "[REAL ROBOT] Franka FR3 with its standard hand and a wrist camera. Speed as marked on each clip."),
        (GOLD, "[PEOPLE] Early in development we sometimes stepped in while the uncertainties were being characterised. "
               "The final system handles them by itself."),
        (GOLD, "[SUPERVISOR] Starts the session and checks that the wrist-camera cable has no slack."),
    ], accent=GOLD)


def end_card():
    im = canvas(BG)
    d = ImageDraw.Draw(im)
    f1, f2, f3 = font(76, "bold"), font(38, "medium"), font(30, "regular")
    for k, (s, f, col) in enumerate((("Towards Autonomous Jenga Manipulation", f1, TEXT), ("github.com/IbrahimXXs/FR3-Jenga", f2, GOLD),
                                     ("Ibrahim Alsarraj   ·   Yuhao Wang   ·   Ali Alghfeli", f2, TEXT),
                                     ("ROB8501 Final Project  ·  Group 4  ·  MBZUAI", f3, MUTED))):
        T(d, ((W - text_w(d, s, f)) // 2, (380, 500, 590, 670)[k]), s, font=f, fill=rgba(col) if col.startswith("#") else col)
    return im


if __name__ == "__main__":
    CARDS.mkdir(parents=True, exist_ok=True)
    out = dict(title=title_overlay(), hazard=hazard_card(), calibration=calibration_card(), speed=speed_card(), results=results_card(),
               disclosure=disclosure_card(), end=end_card(), pipeline=pipeline_card(), planning_control=planning_control_card(), badge_real=badge("real", "single loop  ·  10× speed"), badge_sim=badge("sim"),
               chip=chip("Probe: 10 mm at 4 mm/s", "0.42 N  →  GO"),
               panel=panel("Safety filter: go rule", [("P(collapse)", "≤ 0.20"), ("P(block tips)", "≤ 0.20"), ("P(slip in the grasp)", "≤ 0.35"),
                                                      ("P(not placed)", "≤ 0.35"), ("tower movement", "≤ 25")], foot="checked on the belief after the probe"))
    for k, im in out.items():
        im.save(CARDS / f"{k}.png")
        print("card:", k)
