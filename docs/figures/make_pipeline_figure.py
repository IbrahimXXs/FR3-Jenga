"""Paper figure: the closed-loop pipeline, one key formula per stage -> docs/figures/pipeline.svg

    python docs/figures/make_pipeline_figure.py

The full set of equations is in make_pipeline_detailed.py / pipeline_detailed.svg.
"""

import math
from pathlib import Path

from make_pipeline_detailed import SANS, SERIF, arrow, circle, esc, line, markup, poly, rect, sans, text

OUT = Path(__file__).with_name("pipeline.svg")

INK, MUTED, SOFT, LINE_C = "#1f2937", "#6b7280", "#f5f6f8", "#d5dbe3"
WOOD, WOOD2, WOOD_E = "#e4c995", "#d2ae72", "#8a6d3b"
RED, GREEN = "#b83227", "#2f855a"
ACCENT = ["#2f6db5", "#1f8a7e", "#6a58b0", "#c2670a", "#2f855a", "#b5476b"]

CARD_W, GAP, MARGIN, TOP = 560, 96, 48, 130
HEAD_H, PIC_H, FORM_H, CAP_H = 92, 372, 186, 104
CARD_H = HEAD_H + PIC_H + FORM_H + CAP_H


def tint(hex_color, k):
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"#{int(255 - (255 - r) * k):02x}{int(255 - (255 - g) * k):02x}{int(255 - (255 - b) * k):02x}"


# ----------------------------------------------------------------------------------------------------- shared drawings
def marker(x, y, s):
    """A tiny ArUco-like sticker."""
    g = [rect(x, y, s, s, INK, INK, 0)]
    c = s / 5
    for i, j in ((1, 1), (3, 1), (2, 2), (1, 3), (3, 3)):
        g.append(rect(x + i * c, y + j * c, c * 0.9, c * 0.9, "#ffffff", "none", 0))
    return "".join(g)


def tower_front(cx, base, layers=9, s=0.95, gap=None, fills=None, markers=True, shift=None):
    """Front view of the tower: even layers show a long face, odd layers three end faces with stickers.
    gap=(layer, slot) draws that block dashed (removed); shift=(layer, slot, dx) slides a block sideways."""
    h, long_, end = 30 * s, 152 * s, 50 * s
    g = []
    for l in range(layers):
        y = base - (l + 1) * h
        if l % 2 == 0:  # long faces: the front block shows its side, the other two are behind it
            for slot in range(1):
                key = (l, 1)
                dx = shift[2] if shift and shift[:2] == key else 0
                fill = (fills or {}).get(key, WOOD2)
                if gap and tuple(gap) == key:
                    g.append(rect(cx - long_ / 2, y, long_, h, "none", GREEN, 2, 0, "6,4"))
                else:
                    g.append(rect(cx - long_ / 2 + dx, y, long_, h, fill, WOOD_E, 1))
        else:
            for slot in range(3):
                key = (l, slot)
                dx = shift[2] if shift and shift[:2] == key else 0
                fill = (fills or {}).get(key, WOOD)
                x = cx - 1.5 * end + slot * end
                if gap and tuple(gap) == key:
                    g.append(rect(x, y, end, h, "none", GREEN, 2, 0, "6,4"))
                    continue
                g.append(rect(x + dx, y, end, h, fill, WOOD_E, 1))
                if markers:
                    m = h * 0.62
                    g.append(marker(x + dx + (end - m) / 2, y + (h - m) / 2, m))
    return "".join(g)


def camera(x, y, w=34, h=24, color=INK):
    return rect(x - w / 2, y - h / 2, w, h, color, color, 1, 4) + circle(x + w / 2, y, 6, "#ffffff", color, 2)


def cone(x, y, tx, ty, spread, color, opacity=0.16):
    a = math.atan2(ty - y, tx - x)
    d = math.hypot(tx - x, ty - y)
    p1 = (x + d * math.cos(a - spread), y + d * math.sin(a - spread))
    p2 = (x + d * math.cos(a + spread), y + d * math.sin(a + spread))
    return (f'<polygon points="{x},{y} {p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}" fill="{color}" fill-opacity="{opacity}" '
            f'stroke="{color}" stroke-width="1.2" stroke-opacity="0.55"/>')


def triad(x, y, size=24):
    return (arrow(x, y, x + size, y, RED, 2.5, 8) + arrow(x, y, x, y - size, GREEN, 2.5, 8)
            + arrow(x, y, x - size * 0.6, y + size * 0.6, "#2f6db5", 2.5, 8))


def mini_tower(x, y, w=44, h=54, state="ok", color=INK):
    """A thumbnail of a rollout: standing tower with one block pulled out, or collapsed."""
    g = []
    n = 6
    lh = h / n
    if state == "collapsed":
        rng = [(-6, 30, 12), (8, 16, -20), (-10, 8, 28), (14, 34, -8), (0, 24, 40), (-16, 22, -34)]
        for dx, dy, rot in rng:
            g.append(f'<rect x="{x + w / 2 + dx - 10}" y="{y + h - 8 - dy * 0.5}" width="20" height="6" fill="#f2c4bd" stroke="{RED}" stroke-width="1" '
                     f'transform="rotate({rot} {x + w / 2 + dx} {y + h - 5 - dy * 0.5})"/>')
        return "".join(g)
    for l in range(n):
        yy = y + h - (l + 1) * lh
        g.append(rect(x + 4, yy, w - 8, lh, WOOD, WOOD_E, 0.8))
    g.append(rect(x + 4 + (w - 8) * 0.6, y + h - 3 * lh, (w - 8) * 0.4 + 8, lh, WOOD2, GREEN, 1.4))
    return "".join(g)


# ----------------------------------------------------------------------------------------------------- pictures (520 x 330 area)
def pic_1(ox, oy, c):
    g = [rect(ox, oy + 296, 520, 5, LINE_C, "none", 0)]
    # checkerboard on the table
    sq = 26
    for i in range(7):
        for j in range(5):
            if (i + j) % 2 == 0:
                pts = [(ox + 20 + (i + a) * sq + (j + b) * 11, oy + 296 - (4 - j - b + 1) * 0 - (5 - (j + b)) * 20 + 0) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
                g.append(poly(pts, INK, INK, 0.4))
    g.append(poly([(ox + 20, oy + 196), (ox + 20 + 7 * sq, oy + 196), (ox + 20 + 7 * sq + 55, oy + 296), (ox + 75, oy + 296)], "none", INK, 1.6))
    g.append(sans(ox + 118, oy + 326, "checkerboard  ·  fixed in the world", 15, MUTED, "middle"))
    # robot arm
    jx = [(470, 296), (470, 205), (410, 105), (320, 80)]
    for (x1, y1), (x2, y2) in zip(jx, jx[1:]):
        g.append(line(x1, y1, x2, y2, "#c4cad3", 24).replace('stroke-width="24"', 'stroke-width="24" stroke-linecap="round"').replace("<line", f'<line transform="translate({ox},{oy})"'))
    g.append(rect(ox + 440, oy + 288, 60, 14, "#9aa3af", "none", 0, 3))
    for (x, y) in jx[1:]:
        g.append(circle(ox + x, oy + y, 11, "#9aa3af", "#6b7280", 1.5))
    # hand pointing down with the camera
    g.append(rect(ox + 304, oy + 92, 32, 22, "#6b7280", "none", 0, 3))
    g.append(rect(ox + 308, oy + 114, 24, 34, "#9aa3af", INK, 1.2, 3))
    g.append(line(ox + 312, oy + 148, ox + 312, oy + 176, INK, 3))
    g.append(line(ox + 328, oy + 148, ox + 328, oy + 176, INK, 3))
    g.append(camera(ox + 288, oy + 130, 30, 22, c))
    g.append(cone(ox + 280, oy + 138, ox + 130, oy + 250, 0.33, c, 0.18))
    # frames and X
    g.append(triad(ox + 345, oy + 100, 26))
    g.append(sans(ox + 354, oy + 66, "{f}  flange", 15, INK, "start", "bold"))
    g.append(triad(ox + 252, oy + 176, 22))
    g.append(sans(ox + 214, oy + 196, "{c}", 15, c, "start", "bold"))
    g.append(f'<path d="M {ox + 346} {oy + 118} C {ox + 360} {oy + 190}, {ox + 330} {oy + 215}, {ox + 262} {oy + 190}" fill="none" stroke="{c}" stroke-width="3.2" stroke-dasharray="7,5"/>')
    g.append(arrow(ox + 270, oy + 193, ox + 258, oy + 188, c, 3.2, 12))
    g.append(sans(ox + 330, oy + 244, "X = T_{fc}", 26, c, "start", "bold"))
    g.append(sans(ox + 330, oy + 276, "where is the camera?", 14, MUTED))
    return "".join(g)


def pic_2(ox, oy, c):
    g = [rect(ox, oy + 6, 520, 330, "#f7f8fa", LINE_C, 1.5, 14)]
    bx, by = ox + 62, oy + 270
    g.append(f'<path d="M {bx + 300} {by} A 300 300 0 0 0 {bx + 215} {by - 212}" fill="none" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="7,5"/>')
    g.append(sans(bx + 232, by - 222, "reach", 13, MUTED))
    best = (3, 2)
    cols, rows, cw, rh = 6, 5, 46, 46
    for i in range(cols):
        for j in range(rows):
            x, y = bx + 150 + i * cw, by - 44 - j * rh
            sc = 0.1 + 0.9 * math.exp(-(((i - best[0]) / 1.7) ** 2 + ((j - best[1]) / 1.3) ** 2))
            g.append(rect(x - cw / 2 + 3, y - rh / 2 + 3, cw - 6, rh - 6, tint(c, sc), "none", 0, 6))
    x, y = bx + 150 + best[0] * cw, by - 44 - best[1] * rh
    r = 21
    g.append(poly([(x + r * 1.414 * math.cos(math.radians(45 + 90 * k + 22)), y - r * 1.414 * math.sin(math.radians(45 + 90 * k + 22))) for k in range(4)], "#ffffff", INK, 3))
    g.append(sans(x, y + 7, "p*", 19, INK, "middle", "bold"))
    g.append(f'<path d="M {x + 34} {y - 4} A 34 34 0 0 0 {x + 30} {y - 17}" fill="none" stroke="{INK}" stroke-width="2"/>')
    g.append(sans(x + 40, y - 14, "ψ", 20, INK, "start", "bold"))
    g.append(circle(bx, by, 24, INK, INK))
    g.append(sans(bx, by + 6, "FR3", 14, "#ffffff", "middle", "bold"))
    g.append(line(x, y + 24, x, by + 22, MUTED, 1.4, "4,4"))
    g.append(arrow(bx, by + 22, x, by + 22, INK, 2.4, 11))
    g.append(sans((bx + x) / 2, by + 48, "d  (ahead)", 18, INK, "middle", "bold"))
    g.append(line(bx + 150 - cw / 2 - 12, y, x - 24, y, MUTED, 1.4, "4,4"))
    g.append(arrow(bx + 150 - cw / 2 - 12, by - 6, bx + 150 - cw / 2 - 12, y, INK, 2.4, 11))
    g.append(sans(bx + 150 - cw / 2 - 20, (by + y) / 2 + 6, "ℓ  (left)", 18, INK, "end", "bold"))
    for k in range(10):
        g.append(rect(ox + 478, oy + 40 + k * 15, 16, 15, tint(c, 0.1 + 0.9 * (9 - k) / 9), "none", 0))
    g.append(sans(ox + 498, oy + 52, "high", 13, MUTED))
    g.append(sans(ox + 498, oy + 186, "low", 13, MUTED))
    g.append(sans(ox + 478, oy + 30, "J(p)", 17, c, "start", "bold"))
    g.append(sans(ox + 260, oy + 356, "every cell = one placement p = (d, ℓ, ψ)", 15, MUTED, "middle"))
    return "".join(g)


def pic_3(ox, oy, c):
    cx, base = ox + 260, oy + 300
    g = [rect(ox, oy + 300, 520, 5, LINE_C, "none", 0)]
    g.append(tower_front(cx, base, 9, 0.95))
    g.append(rect(cx - 88, oy + 28, 176, 272, "none", RED, 1.8, 6, "7,5"))
    g.append(sans(cx + 94, oy + 292, "keep-out O_{tower}", 14, RED, "start", "bold"))
    # RRT tree and tour between two views
    A, B = (ox + 36, oy + 190), (ox + 484, oy + 120)
    tree = [((36, 190), (60, 140)), ((60, 140), (90, 100)), ((60, 140), (50, 80)), ((90, 100), (140, 60)), ((90, 100), (120, 120)), ((140, 60), (190, 30)),
            ((140, 60), (160, 90)), ((190, 30), (260, 14)), ((260, 14), (330, 28)), ((330, 28), (390, 52)), ((330, 28), (350, 70)), ((390, 52), (430, 90)),
            ((430, 90), (484, 120)), ((430, 90), (440, 140)), ((50, 80), (80, 40)), ((190, 30), (200, 70)), ((260, 14), (300, 50))]
    for (x1, y1), (x2, y2) in tree:
        g.append(line(ox + x1, oy + y1, ox + x2, oy + y2, "#aab2bd", 1.4))
    path = [(36, 190), (60, 140), (90, 100), (140, 60), (190, 30), (260, 14), (330, 28), (390, 52), (430, 90), (484, 120)]
    g.append('<polyline fill="none" stroke="' + c + '" stroke-width="4" stroke-linejoin="round" points="' + " ".join(f"{ox + x},{oy + y}" for x, y in path) + '"/>')
    for (x, y) in path[1:-1]:
        g.append(circle(ox + x, oy + y, 4, "#ffffff", c, 2))
    g.append(camera(A[0], A[1], 34, 24, INK))
    g.append(cone(A[0] + 14, A[1], cx - 76, oy + 215, 0.28, c, 0.2))
    g.append(camera(B[0], B[1], 34, 24, INK))
    g.append(cone(B[0] - 14, B[1], cx + 76, oy + 160, 0.28, c, 0.2))
    g.append(sans(A[0] - 8, A[1] + 34, "view 1", 14, INK))
    g.append(sans(B[0] + 8, B[1] + 34, "view 2", 14, INK, "end"))
    g.append(sans(cx, oy + 330, "read stickers on both ends · RRTConnect path avoids the tower", 15, MUTED, "middle"))
    return "".join(g)


def pic_4(ox, oy, c):
    g = [rect(ox, oy + 300, 520, 5, LINE_C, "none", 0)]
    cx, base, s = ox + 112, oy + 300, 0.95
    shades = ["#f3dcaa", "#e4c995", "#d2ae72", "#c4965a", "#b98547", "#e9d2a0"]
    fills = {}
    for l in range(9):
        for slot in range(3):
            fills[(l, slot)] = shades[(l * 3 + slot * 2) % len(shades)]
    g.append(tower_front(cx, base, 9, s, fills=fills, markers=False, shift=(4, 1, 62)))
    # rod pushing the block from the left (on layer 4 = even, long face)
    y = base - 5 * 28.5 + 14
    g.append(rect(ox - 2, y - 7, 62, 14, INK, INK, 1, 7))
    g.append(arrow(ox + 60, y, ox + 92, y, c, 4, 14))
    g.append(sans(ox + 2, y - 14, "push", 15, c, "start", "bold"))
    g.append(sans(cx + 70, oy + 330, "each block has its own friction μ_k (shade)", 15, MUTED, "middle"))
    # force-displacement comparison
    px, py, pw, ph = ox + 290, oy + 40, 210, 190
    g.append(rect(px - 26, py - 26, pw + 44, ph + 76, "#fafafa", LINE_C, 1.2, 10))
    g.append(line(px, py + ph, px + pw, py + ph, INK, 2))
    g.append(line(px, py + ph, px, py, INK, 2))
    g.append(sans(px + pw / 2, py + ph + 28, "displacement s", 15, MUTED, "middle"))
    g.append(sans(px - 6, py + 4, "F̂", 17, INK, "end"))
    real = [(0, 0), (14, 58), (30, 92), (60, 100), (110, 104), (160, 98), (200, 56)]
    sim = [(0, 0), (14, 80), (30, 124), (60, 138), (110, 142), (160, 134), (200, 74)]
    mk = lambda pts: " ".join(f"{px + x:.0f},{py + ph - y:.0f}" for x, y in pts)
    g.append(f'<polyline points="{mk(sim)}" fill="none" stroke="{c}" stroke-width="3.5" stroke-dasharray="9,6"/>')
    g.append(f'<polyline points="{mk(real)}" fill="none" stroke="{INK}" stroke-width="3.5"/>')
    g.append(sans(px + 60, py + 24, "twin 𝓜(S, θ)", 15, c, "start", "bold"))
    g.append(sans(px + 90, py + ph - 70, "real push", 15, INK, "start", "bold"))
    g.append(sans(px + pw / 2, py - 8, "match → update θ", 15, c, "middle", "bold"))
    return "".join(g)


def pic_5(ox, oy, c):
    g = []
    g.append(mini_tower(ox + 6, oy + 112, 56, 80, "ok"))
    g.append(sans(ox + 34, oy + 212, "S_t", 18, INK, "middle", "bold"))
    rows = [(oy + 34, ["ok", "ok", "ok", "collapsed"], "a_1", False), (oy + 132, ["ok", "ok", "ok", "ok"], "a_2", True), (oy + 230, ["collapsed", "ok", "collapsed", "collapsed"], "a_3", False)]
    for ry, states, name, chosen in rows:
        col = GREEN if chosen else MUTED
        g.append(arrow(ox + 70, oy + 152, ox + 112, ry + 28, col, 3 if chosen else 1.6, 10))
        g.append(circle(ox + 134, ry + 28, 22, GREEN if chosen else "#ffffff", col, 2.5))
        g.append(sans(ox + 134, ry + 34, name, 16, "#ffffff" if chosen else INK, "middle", "bold"))
        for k, st in enumerate(states):
            x = ox + 176 + k * 62
            g.append(line(ox + 156 if k == 0 else x - 8, ry + 28, x + 2, ry + 28, LINE_C, 1.4))
            g.append(rect(x, ry, 52, 56, "#ffffff", RED if st == "collapsed" else GREEN, 1.8, 6))
            g.append(mini_tower(x + 3, ry + 1, 46, 54, st))
        # utility bar
        score = 0.85 if chosen else (0.55 if name == "a_1" else 0.1)
        g.append(rect(ox + 436, ry + 12, 70, 14, "#eef0f3", "none", 0, 7))
        g.append(rect(ox + 436, ry + 12, 70 * score, 14, col, "none", 0, 7))
        g.append(sans(ox + 436, ry + 44, "Ū(a)", 14, MUTED))
    g.append(sans(ox + 300, oy + 14, "imagined rollouts  (θ_i, S_i)", 15, MUTED, "middle"))
    g.append(f'<path d="M {ox + 470} {oy + 300} Q {ox + 500} {oy + 350} {ox + 300} {oy + 346} L {ox + 40} {oy + 346}" fill="none" stroke="{ACCENT[3]}" stroke-width="2.4" stroke-dasharray="7,5"/>')
    g.append(arrow(ox + 40, oy + 346, ox + 34, oy + 234, ACCENT[3], 2.4, 10, "7,5"))
    g.append(sans(ox + 260, oy + 340, "unsure → small probe → update θ", 15, ACCENT[3], "middle", "bold"))
    return "".join(g)


def pic_6(ox, oy, c):
    cx, base = ox + 150, oy + 300
    g = [rect(ox, oy + 300, 520, 5, LINE_C, "none", 0)]
    g.append(tower_front(cx, base, 9, 0.95, gap=(4, 1), markers=True))
    g.append(arrow(cx + 80, base - 5 * 28.5 + 14, cx + 150, base - 5 * 28.5 + 14, GREEN, 4, 14))
    g.append(sans(cx + 86, base - 5 * 28.5 - 4, "block out", 15, GREEN, "start", "bold"))
    # scanning camera
    g.append(camera(ox + 470, oy + 90, 38, 26, INK))
    g.append(cone(ox + 452, oy + 90, cx + 76, oy + 160, 0.26, c, 0.2))
    g.append(sans(ox + 470, oy + 60, "re-scan", 16, c, "middle", "bold"))
    # cycle arrow
    g.append(f'<path d="M {ox + 330} {oy + 262} A 70 70 0 1 0 {ox + 330} {oy + 192}" fill="none" stroke="{c}" stroke-width="3.5" opacity="0"/>')
    r, cx2, cy2 = 52, ox + 410, oy + 240
    g.append(f'<path d="M {cx2 + r * math.cos(math.radians(-60))} {cy2 + r * math.sin(math.radians(-60))} A {r} {r} 0 1 1 {cx2 + r * math.cos(math.radians(-100))} {cy2 + r * math.sin(math.radians(-100))}" fill="none" stroke="{c}" stroke-width="4"/>')
    a = math.radians(-100)
    g.append(poly([(cx2 + r * math.cos(a) + 2, cy2 + r * math.sin(a) - 12), (cx2 + r * math.cos(a) + 14, cy2 + r * math.sin(a) + 6), (cx2 + r * math.cos(a) - 12, cy2 + r * math.sin(a) + 4)], c, c, 1))
    g.append(sans(cx2, cy2 - 2, "t ← t + 1", 17, c, "middle", "bold"))
    g.append(sans(cx2, cy2 + 20, "S_{t+1}", 18, INK, "middle", "bold"))
    g.append(sans(cx + 60, oy + 330, "tower after the extraction, re-scanned", 15, MUTED, "middle"))
    return "".join(g)


PICS = [pic_1, pic_2, pic_3, pic_4, pic_5, pic_6]

STAGES = [
    dict(title="Calibrate the camera", sub="intrinsics (checkerboard) · hand–eye", out="K, X",
         formulas=[("hand–eye:  camera pose on the flange", "A_{ij} X = X B_{ij}", 34)],
         caption=["A, B: relative flange and board motions between poses i and j.", "Tells where the camera sits on the Franka, and so where a", "block is relative to the end effector."]),
    dict(title="Place the tower", sub="reachability × marker visibility", out="p*",
         formulas=[("placement score (blocks pushable, pushes feasible, markers readable)", "p* = argmax_p  ⅓ [ B(p) + F(p) + M(p) ]", 28)],
         caption=["Each placement p = (d, ℓ, ψ) is scored in MuJoCo with the real", "hand and camera: reachable, collision-free, and the ArUco", "stickers readable (range, angle, size)."]),
    dict(title="Scan and reconstruct", sub="RRTConnect tour · bundle adjustment", out="S_t",
         formulas=[("RRTConnect extension", "q_{new} = q_{near} + min(1, η / ‖q_r − q_{near}‖)(q_r − q_{near})", 21),
                   ("joint reconstruction of all block poses", "min_{x_k, D} Σ ρ( ‖ π(K, (T_{bf} X D)^{−1} X_k) − u ‖² )", 22)],
         caption=["Both end stickers of every block are read; the tower is a", "keep-out box for the planner. Output: the tower in MuJoCo,", "no block order assumed."]),
    dict(title="Calibrate the twin", sub="push and compare · proposed", out="p(θ | D)", dashed=True,
         formulas=[("posterior over per-block friction and contact parameters", "p(θ | D) ∝ p(θ) Π_n N( y_n | g(θ; S_n), Σ )", 28)],
         caption=["y_n: force and displacement of a small (15–25 mm) push, g: the", "same push simulated. Friction is per block and depends on", "shape and load: μ_k = μ_0 exp(β^Tφ_k + ε_k)."]),
    dict(title="Imagine, probe, extract", sub="simulate candidates · small probe if unsure", out="a*",
         formulas=[("safest, best candidate", "a* = argmax_{a : P_c^+(a) ≤ ε}  E_θ [ U(o) ]", 28),
                   ("Cartesian impedance push, force from the Jacobian", "τ = J^T(q) K_c (x_d − x),    F̂ = (J^T)^† τ_{ext}", 22)],
         caption=["U rewards extraction, penalises collapse and neighbour drift.", "If the top candidates are not separated, a small force-limited", "probe updates θ before the full push."]),
    dict(title="Re-scan and repeat", sub="close the loop", out="S_{t+1}",
         formulas=[("warm-started reconstruction of the new tower", "S_{t+1} = argmin BA( V_{t+1} ; S_t ∖ k* )", 28)],
         caption=["Only views that saw changed blocks are redone. The observed", "outcome also updates the posterior; the loop stops when no", "candidate is safe."]),
]


def build():
    width = MARGIN * 2 + 6 * CARD_W + 5 * GAP
    height = TOP + CARD_H + 150
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
         f'<rect width="{width}" height="{height}" fill="#ffffff"/>']
    s.append(text(MARGIN, 60, "Closed-loop Jenga extraction with a calibrated digital twin", 40, INK, SANS, weight="bold", raw=True))
    s.append(sans(MARGIN, 96, "Franka FR3 + wrist D405 + ArUco stickers on the block ends + MuJoCo twin", 21, MUTED))
    lx = width - MARGIN - 640
    s.append(rect(lx, 46, 22, 22, "#ffffff", INK, 2.4, 4))
    s.append(sans(lx + 32, 64, "implemented", 19, INK))
    s.append(rect(lx + 190, 46, 22, 22, "#ffffff", ACCENT[3], 2.4, 4, "5,3"))
    s.append(sans(lx + 222, 64, "proposed", 19, INK))
    s.append(line(lx + 360, 57, lx + 410, 57, ACCENT[2], 3.5))
    s.append(sans(lx + 422, 64, "data passed on", 19, INK))

    for i, st in enumerate(STAGES):
        c = ACCENT[i]
        x0, y0 = MARGIN + i * (CARD_W + GAP), TOP
        dashed = st.get("dashed")
        s.append(rect(x0, y0, CARD_W, CARD_H, "#ffffff", c, 2.6, 18, "10,6" if dashed else ""))
        s.append(f'<path d="M {x0} {y0 + HEAD_H} L {x0} {y0 + 18} Q {x0} {y0} {x0 + 18} {y0} L {x0 + CARD_W - 18} {y0} Q {x0 + CARD_W} {y0} {x0 + CARD_W} {y0 + 18} L {x0 + CARD_W} {y0 + HEAD_H} Z" fill="{tint(c, 0.13)}"/>')
        s.append(circle(x0 + 48, y0 + 46, 28, c, c))
        s.append(sans(x0 + 48, y0 + 56, str(i + 1), 30, "#ffffff", "middle", "bold"))
        s.append(sans(x0 + 94, y0 + 44, st["title"], 30, INK, "start", "bold"))
        s.append(sans(x0 + 94, y0 + 72, st["sub"], 17, MUTED))
        s.append(PICS[i](x0 + 20, y0 + HEAD_H + 8, c))
        fy = y0 + HEAD_H + PIC_H
        s.append(rect(x0 + 18, fy, CARD_W - 36, FORM_H - 14, tint(c, 0.07), c, 1.4, 12))
        n = len(st["formulas"])
        for k, (label, eq, size) in enumerate(st["formulas"]):
            slot = (FORM_H - 14) / n
            top = fy + k * slot
            s.append(sans(x0 + 34, top + 26, label, 14.5, c, "start", "bold"))
            s.append(text(x0 + CARD_W / 2, top + slot * 0.74 + 6, eq, size, INK, SERIF, "middle"))
        cy = fy + FORM_H + 12
        for line_text in st["caption"]:
            s.append(sans(x0 + 24, cy + 8, line_text, 15.5, MUTED))
            cy += 24
        if i < 5:
            ax = x0 + CARD_W
            ay = y0 + HEAD_H + PIC_H * 0.45
            s.append(arrow(ax + 8, ay, ax + GAP - 8, ay, ACCENT[2], 4.5, 16))
            s.append(text(ax + GAP / 2, ay - 16, st["out"], 21, ACCENT[2], SERIF, "middle"))

    # return lanes
    bottom = TOP + CARD_H
    x6 = MARGIN + 5 * (CARD_W + GAP) + CARD_W / 2
    r = 28
    for xt, depth, color, dash, label in (
            (MARGIN + 2 * (CARD_W + GAP) + CARD_W / 2, 46, ACCENT[2], "", "next iteration: S_{t+1} becomes the twin 𝓜(S_{t+1}, θ)"),
            (MARGIN + 3 * (CARD_W + GAP) + CARD_W / 2, 100, ACCENT[3], "10,6", "posterior update from what actually happened: w ← w · N(y_{obs} | ŷ, Σ)")):
        yl = bottom + depth
        d = f"M {x6} {bottom} L {x6} {yl - r} Q {x6} {yl} {x6 - r} {yl} L {xt + r} {yl} Q {xt} {yl} {xt} {yl - r} L {xt} {bottom + 12}"
        s.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="3.5" stroke-dasharray="{dash}"/>')
        s.append(f'<polygon points="{xt},{bottom + 3} {xt - 10},{bottom + 20} {xt + 10},{bottom + 20}" fill="{color}"/>')
        s.append(text(xt + r + 16, yl - 12, label, 22, color, SERIF, "start"))
    s.append("</svg>")
    return "\n".join(s)


if __name__ == "__main__":
    OUT.write_text(build())
    print("wrote", OUT)
