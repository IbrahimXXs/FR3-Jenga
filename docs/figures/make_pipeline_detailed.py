"""Draw the system-architecture figure (horizontal pipeline with the maths of every stage) as docs/figures/pipeline.svg.

    python docs/figures/make_pipeline_detailed.py

Every formula that is implemented points at the code it comes from (see the README of the figure in docs/figures/pipeline.md).
Stage 4 (push calibration) is a proposal and is drawn dashed.
"""

import math
import re
from pathlib import Path

OUT = Path(__file__).with_name("pipeline_detailed.svg")

INK, MUTED, FAINT, LINE = "#1f2937", "#6b7280", "#f3f4f6", "#cbd5e1"
BLUE, ORANGE, GREEN, RED = "#1f5fa8", "#c2670a", "#2f855a", "#b83227"
SERIF = "'STIX Two Text','Times New Roman','Liberation Serif','DejaVu Serif',serif"
SANS = "'Helvetica Neue',Helvetica,Arial,'Liberation Sans','DejaVu Sans',sans-serif"

COL_W, GAP, MARGIN = 620, 64, 44
EQ_SIZE, EQ_LH = 19, 30
N_COL = 6
TOP = 120


# ----------------------------------------------------------------------------------------------- math markup
def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


WORD = re.compile(r"(?:[A-Za-zα-ωΑ-Ωℓ][\u0300-\u036f]*)+|[^A-Za-zα-ωΑ-Ωℓ]+")


def plain(s, italic=True):
    """Single letters and Greek letters in italics, words (min, argmax, free ...) upright."""
    out = []
    for tok in WORD.findall(s):
        bare = re.sub("[\u0300-\u036f]", "", tok)
        if italic and re.fullmatch(r"[A-Za-zα-ωΑ-Ωℓ]+", bare) and (len(bare) == 1 or re.fullmatch(r"[α-ωΑ-Ωℓ]+", bare)):
            out.append(f'<tspan font-style="italic">{esc(tok)}</tspan>')
        else:
            out.append(esc(tok))
    return "".join(out)


def markup(s, italic=True):
    """``a_{ij}``, ``x^2`` -> tspans with baseline shift. ``_`` and ``^`` take one character or a {group}."""
    out, i, buf = [], 0, ""
    while i < len(s):
        c = s[i]
        if c in "_^":
            out.append(plain(buf, italic))
            buf = ""
            i += 1
            if s[i] == "{":
                depth, j = 1, i + 1
                while depth:
                    depth += {"{": 1, "}": -1}.get(s[j], 0)
                    j += 1
                arg, i = s[i + 1:j - 1], j
            else:
                arg, i = s[i], i + 1
            shift = "sub" if c == "_" else "super"
            out.append(f'<tspan baseline-shift="{shift}" font-size="72%">{markup(arg, italic)}</tspan>')
        else:
            buf += c
            i += 1
    out.append(plain(buf, italic))
    return "".join(out)


# ----------------------------------------------------------------------------------------------- content
# "#" heading, "n:" note (sans, grey), anything else an equation line.
STAGES = [
    dict(
        title="Camera & hand–eye calibration", tag="measured", out="K, k, X = T_{fc}",
        lines=[
            "# Intrinsics: checkerboard views i, corners j (Zhang)",
            "min_{K,k,R_i,t_i} Σ_i Σ_j ‖ u_{i,j} − π(K, k; R_i X_j + t_i) ‖²",
            "x′ = X/Z,  y′ = Y/Z,  r² = x′² + y′²",
            "x″ = x′(1 + k_1 r² + k_2 r⁴ + k_3 r⁶) + 2p_1 x′y′ + p_2 (r² + 2x′²)",
            "y″ = y′(1 + k_1 r² + k_2 r⁴ + k_3 r⁶) + p_1 (r² + 2y′²) + 2p_2 x′y′",
            "u = f_x x″ + c_x ,    v = f_y y″ + c_y",
            "n:checked on a held-out half of the views and by the depth ratio z_{stereo} / z_{PnP} → 1",
            "# Hand–eye X = T_{fc} (eye-in-hand, board fixed in the base frame)",
            "T_{bf}^{(i)} X T_{cB}^{(i)} = T_{bB}      for all poses i",
            "A_{ij} X = X B_{ij},   A_{ij} = (T_{bf}^{(j)})^{−1} T_{bf}^{(i)}",
            "B_{ij} = T_{cB}^{(j)} (T_{cB}^{(i)})^{−1}",
            "R_A R_X = R_X R_B ,    (R_A − I) t_X = R_X t_B − t_A",
            "X* = argmin_{method ∈ {Tsai, Park, Horaud, Andreff, Daniilidis}} ε(X)",
            "ε = rms_i ‖t_i − t̄‖ + 5 · rms_i ∠(R̄^T R_i),    T_i = T_{bf}^{(i)} X T_{cB}^{(i)}",
            "# Where is a block relative to the end effector?",
            "T_{e,m} = (T_{f,e})^{−1} X T_{c,m},      T_{b,m} = T_{bf}(q) X T_{c,m}",
            "n:16 poses, 25–35 cm: board spread 5.4 mm rms, 0.5°",
        ]),
    dict(
        title="Tower placement optimisation", tag="simulation", out="p* = (d*, ℓ*, ψ*)",
        lines=[
            "# Placement of the tower relative to the fixed base",
            "p = (d, ℓ, ψ):  centre d ahead, ℓ to the left, yaw ψ (mod 90°)",
            "# Marker m readable from camera pose c (D405 model)",
            "V(c, m) = 1[ z_{min} ≤ z_{c,m} ≤ z_{max} ] · 1[ θ_{c,m} ≤ 60° ]",
            "                · 1[ s_{c,m} ≥ 24 px ] · 1[ ray c→m not occluded ]",
            "z ∈ [0.10, 0.45] m,   θ = ∠(n_m, c − x_m),   s = shortest projected side",
            "# Camera pose reachable and collision-free (IK + MuJoCo contacts)",
            "R(c) = 1[ ∃ q : FK_{cam}(q) = c,  q_{lo} + δ ≤ q ≤ q_{hi} − δ,  d_{min}(q) > 0 ]",
            "# Three coverage fractions",
            "M(p) = 1/108 · Σ_m  max_c  R(c) V(c, m)            markers readable",
            "B(p) = 1/54 · Σ_k  1[ ∃ side σ: push (k, σ) collision-free ]    blocks pushable",
            "F(p) = 1/108 · Σ_{k,σ}  1[ push (k, σ) feasible ]              pushes feasible",
            "# Objective: mean of the three coverages",
            "J(p) = ( B(p) + F(p) + M(p) ) / 3",
            "p* = argmax_p J(p)",
            "n:coarse (d, ℓ, ψ) grid, then a finer sweep around the best cells;",
            "n:the tower is then taped at p*, its true pose is re-estimated in stage 3",
        ]),
    dict(
        title="Scan, plan and reconstruct", tag="real robot", out="S_t = { x_k }",
        lines=[
            "# Viewpoints: greedy weighted cover, each marker k_v times",
            "w_{v,m} = ½ + ½ min(1, s_{v,m}/60) cos θ_{v,m}      if V · R = 1, else 0",
            "v* = argmax_v [ |{m : w_{v,m} > 0, n_m > 0}| + 0.01 Σ_m w_{v,m} 1[n_m > 0] ]",
            "n_m ← n_m − 1[ w_{v*,m} > 0 ]",
            "# Collision-free tour: RRTConnect in C ⊂ ℝ⁷",
            "C_{free} = { q : q_{lo} + δ ≤ q ≤ q_{hi} − δ,  d(q, O) ≥ ε }",
            "O = O_{tower} ∪ O_{table} ∪ O_{tool}   (obstacle boxes, tower inflated by 25 mm)",
            "T_a ← {q_{start}},  T_b ← {q_{goal}};  repeat:  q_{r} ~ U(C),  q_{n} = argmin_{q ∈ T_a} ‖q − q_{r}‖",
            "q_{new} = q_{n} + min(1, η/‖q_{r} − q_{n}‖)(q_{r} − q_{n}),   keep if [q_{n}, q_{new}] ⊂ C_{free}",
            "CONNECT: extend T_b towards q_{new} until blocked / reached;  swap(T_a, T_b)",
            "q(t) = q_0 + Δq (10τ³ − 15τ⁴ + 6τ⁵),   τ = t/T      (rest-to-rest, 1 kHz)",
            "# Bundle adjustment over blocks x_k = (p_k, ψ_k, φ_k, θ_k), D, κ, L",
            "min Σ_{k,m,v,j} ρ( ‖ [π(K, (T_{bf}^{v} X D)^{−1} X_{kmj}) − u_{vmj}] / σ ‖² )",
            "   + Σ_k [ (φ_k/σ_t)² + (θ_k/σ_t)² + ((z_k − z(l_k))/σ_z)² + (sin 2(ψ_k − ψ(l_k)) / 2σ_ψ)² ]",
            "   + ‖t_D‖²/(5 mm)² + ‖r_D‖²/(1°)² + ((κ − 1)/0.05)² + ((L − L_0)/8 mm)²",
            "X_{kmj} = R_k( κ R_{KM} c_j + s_m (L/2) e_x ) + p_k,    s_A = −1,  s_B = +1",
            "ρ = soft-L1 (2 px),  σ = 0.5 px;   layer l: ψ(l) = ψ_0 + lπ/2,  z(l) = (l + ½) h",
            "n:no block order assumed; accepted if MuJoCo settling moves no block beyond a tolerance",
        ]),
    dict(
        title="Digital-twin calibration by pushing", tag="proposed", out="p(θ | D)", dashed=True,
        lines=[
            "# Twin 𝓜(S, θ): MuJoCo contacts, θ = per-block friction + contact model",
            "# Per-block friction that depends on shape and load (hierarchical)",
            "μ_k^{(c)} = μ_0^{(c)} exp( β^T φ_k + ε_k ),    ε_k ~ N(0, σ_μ²)",
            "c ∈ {block–block, block–table, tool–block}",
            "φ_k = (m_k, warp, thickness, face, load above)  — block descriptors",
            "# Small pushes, 15–25 mm, on one block at a time",
            "y = ( F̄, F_{max}, Δs_{target}, Δ_{neighbours} )",
            "F̂ = (J^T)^† τ_{ext} = (J J^T)^{−1} J τ_{ext},     F̂(s) − (a + b s)  (free-space run-up fit)",
            "Δ from the stage-3 re-scan:  ΔS = S_{after} ⊖ S_{before}",
            "# Physics prior: Coulomb friction under the stack above block k",
            "F̄_k ≈ μ_k^{↑} g M_{>k} + μ_k^{↓} g ( M_{>k} + m_k )",
            "# Posterior over θ (particle weights, ABC-SMC / CMA-ES refine)",
            "p(θ | D) ∝ p(θ) Π_n N( y_n | g(θ; S_n), Σ_y + Σ_{mod} )",
            "log w_i ← log w_i − ½ Σ_f ( (y_f − ŷ_{i,f}) / σ_f )²",
            "n:a push of block k updates its ε_k and the shared contact parameters only (partial pooling);",
            "n:validated on held-out blocks and layers with calibrated intervals",
        ]),
    dict(
        title="Imagination, probing and extraction", tag="simulation → real", out="a*, y_{obs}",
        lines=[
            "# Candidates a = (k, σ, v): block, side, push speed",
            "# Imagine: parameters θ_i ~ p(θ | D), states S_i ~ N(Ŝ, Σ_S)",
            "o_i = 𝓜(S_i, θ_i ; a) = ( succ, coll, Δ_{max}, F_{peak} )",
            "U(o) = 100·1_{succ} − 100·1_{coll} − 50·1_{unsafe} − 1000 Δ_{max} − 0.1 F_{peak}",
            "Ū(a) = Σ_i w_i U(o_i),     P̄_c(a) = Σ_i w_i 1_{coll,i}",
            "A_{safe} = { a : P_c^+(a) ≤ ε },      a* = argmax_{a ∈ A_{safe}} Ū(a)",
            "n:P_c^+ = Clopper–Pearson upper bound; ties inside 0.05 are reported as ties",
            "# Unsure?  Ū(a*) − Ū(a_2) < τ   or   A_{safe} = ∅",
            "π* = argmax_π [ H(w) − E_y H(w | y) ]    small, force-limited probe push",
            "w_i ← w_i exp( −½ Σ_f ( (y_f − ŷ_{i,f}(π)) / σ_f )² ),   normalise,  re-rank",
            "# Cartesian impedance, straight line along the face normal d̂",
            "τ_{cmd} = J(q)^T [ K_c (x_d − x) + D_c (ẋ_d − ẋ) ] + τ_{ff}",
            "x_{d}(t) = x_0 + s(t) d̂,    K_c = diag(k_t I_3, k_r I_3),   k_t ≤ 3000 N/m",
            "F̂_{ext} = (J^T)^† ( τ_{meas} − τ_{dyn}(q, q̇) )",
            "stop if ‖F̂(s) − F̂_{free}(s)‖ > F_{lim}  or  ‖(I − d̂d̂^T)(x − x_0)‖ > δ_{lat}",
            "n:probe 5 mm/s;  full extraction fast (50 mm/s) so the block above is not dragged",
        ]),
    dict(
        title="Re-scan and close the loop", tag="real robot", out="S_{t+1}, w", loop=True,
        lines=[
            "# The block k* is out:  S_{t+1}^− = S_t ∖ { k* },   tool back in its socket",
            "# Targeted re-scan, warm-started at S_t",
            "V_{t+1} = { v : v saw a marker of k*'s neighbours or of a block that moved }",
            "moved(k) ⇔ ‖p̂_k^{t+1} − p̂_k^{t}‖ > 3σ_k  or  Δψ_k > 3σ_ψ",
            "S_{t+1} = argmin BA( views V_{t+1} ; initial S_t ),    settle-check in MuJoCo",
            "# Learn from what actually happened",
            "y_{obs} = ( F̄, F_{max}, Δs, Δ_{neighbours} ) measured by force estimate and re-scan",
            "w_i ← w_i · N( y_{obs} | ŷ_i, Σ_y + Σ_{mod} ),      normalise",
            "# Repeat until stop",
            "t ← t + 1;   stop if A_{safe} = ∅  or  collapse",
            "N = Σ_t 1[ success_{t} ]      blocks extracted before the stop",
            "n:primary metric: N over ≥ 10 rebuilds, bootstrap confidence interval;",
            "n:baselines: random order, top-first heuristic, uncalibrated twin, no probing",
        ]),
]


# ----------------------------------------------------------------------------------------------- drawing helpers
def text(x, y, s, size=EQ_SIZE, fill=INK, family=SERIF, anchor="start", weight="normal", raw=False, style="", italic=True):
    body = s if raw else markup(s, italic)
    return (f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" xml:space="preserve" {style}>{body}</text>')


def sans(x, y, s, size=15, fill=MUTED, anchor="start", weight="normal"):
    return text(x, y, s, size, fill, SANS, anchor, weight, italic=False)


def arrow(x1, y1, x2, y2, color=INK, w=2, head=9, dash=""):
    a = math.atan2(y2 - y1, x2 - x1)
    hx, hy = x2 - head * math.cos(a), y2 - head * math.sin(a)
    px, py = -math.sin(a) * head * 0.45, math.cos(a) * head * 0.45
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{hx:.1f}" y2="{hy:.1f}" stroke="{color}" stroke-width="{w}"{d}/>'
            f'<polygon points="{x2},{y2} {hx + px:.1f},{hy + py:.1f} {hx - px:.1f},{hy - py:.1f}" fill="{color}"/>')


def rect(x, y, w, h, fill="none", stroke=INK, sw=1.5, rx=0, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>'


def circle(x, y, r, fill="none", stroke=INK, sw=1.5):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def line(x1, y1, x2, y2, color=INK, w=1.5, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}"{d}/>'


def poly(pts, fill="none", stroke=INK, sw=1.5):
    return f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def triad(x, y, size=26, labels="xyz"):
    out = [arrow(x, y, x + size, y, RED, 2, 7), arrow(x, y, x, y - size, GREEN, 2, 7), arrow(x, y, x - size * 0.6, y + size * 0.6, BLUE, 2, 7)]
    return "".join(out)


# ----------------------------------------------------------------------------------------------- pictograms (560 x 190 boxes)
def pic_calibration(ox, oy):
    g = []
    # checkerboard (skewed)
    for i in range(7):
        for j in range(5):
            if (i + j) % 2 == 0:
                p = [(ox + 24 + (i + a) * 30 + (j + b) * 12, oy + 28 + (j + b) * 28) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
                g.append(poly(p, INK, INK, 0.5))
    g.append(poly([(ox + 24, oy + 28), (ox + 24 + 210, oy + 28), (ox + 24 + 210 + 60, oy + 28 + 140), (ox + 24 + 60, oy + 28 + 140)], "none", INK, 1.5))
    g.append(sans(ox + 60, oy + 188, "board {B}  (fixed)", 14))
    # hand + camera
    g.append(rect(ox + 370, oy + 16, 130, 46, FAINT, INK, 1.5, 4))
    g.append(sans(ox + 435, oy + 45, "flange / hand", 14, MUTED, "middle"))
    g.append(rect(ox + 395, oy + 62, 60, 26, INK, INK, 1.5, 4))
    g.append(sans(ox + 425, oy + 80, "D405", 13, "#ffffff", "middle", "bold"))
    for ty in (30, 90, 150):
        g.append(line(ox + 400, oy + 88, ox + 130 + ty, oy + 40 + ty * 0.7, MUTED, 1, "5,4"))
    g.append(triad(ox + 380, oy + 36, 20))
    g.append(sans(ox + 340, oy + 28, "{f}", 14, INK))
    g.append(triad(ox + 410, oy + 118, 20))
    g.append(sans(ox + 418, oy + 138, "{c}", 14, INK))
    g.append(f'<path d="M {ox + 372} {oy + 56} C {ox + 330} {oy + 75}, {ox + 345} {oy + 120}, {ox + 392} {oy + 118}" fill="none" stroke="{BLUE}" stroke-width="2.2"/>')
    g.append(sans(ox + 330, oy + 178, "X = T_{fc}  (unknown)", 15, BLUE, "start", "bold"))
    return "".join(g)


def pic_placement(ox, oy):
    g = []
    bx, by = ox + 50, oy + 150
    g.append(arrow(bx, by, bx + 470, by, MUTED, 1.5, 8))
    g.append(arrow(bx, by, bx, oy + 6, MUTED, 1.5, 8))
    g.append(sans(bx + 474, by + 5, "x", 14, MUTED))
    g.append(sans(bx - 4, oy + 4, "y", 14, MUTED, "end"))
    g.append(circle(bx, by, 16, INK, INK))
    g.append(sans(bx - 4, by + 36, "base", 14, MUTED, "middle"))
    g.append(f'<path d="M {bx + 175} {by} A 175 175 0 0 0 {bx + 123} {by - 123}" fill="none" stroke="{MUTED}" stroke-width="1.2" stroke-dasharray="5,4"/>')
    best = (4, 2)
    for i in range(7):
        for j in range(5):
            x, y = bx + 120 + i * 50, by - 10 - j * 28
            score = 0.25 + 0.75 * math.exp(-(((i - best[0]) / 1.9) ** 2 + ((j - best[1]) / 1.6) ** 2))
            col = f"rgb({int(235 - 190 * score)},{int(240 - 150 * score)},{int(250 - 100 * score)})"
            g.append(circle(x, y, 8 + 4 * score, col, "none", 0))
    x, y = bx + 120 + best[0] * 50, by - 10 - best[1] * 28
    sq = 26
    g.append(poly([(x + sq * math.cos(math.radians(45 + 90 * k)), y - sq * math.sin(math.radians(45 + 90 * k))) for k in range(4)], "#ffffff", ORANGE, 2.5))
    g.append(sans(x + 34, y - 14, "p* = (d, ℓ, ψ)", 15, ORANGE, "start", "bold"))
    g.append(line(bx, by + 22, x, by + 22, BLUE, 1.5))
    g.append(sans((bx + x) / 2, by + 38, "d", 15, BLUE, "middle"))
    g.append(line(x + 40, by, x + 40, y, BLUE, 1.5))
    g.append(sans(x + 46, (by + y) / 2 + 5, "ℓ", 15, BLUE))
    g.append(sans(ox + 470, oy + 16, "J(p)", 15, MUTED, "end", "bold"))
    return "".join(g)


def pic_scan(ox, oy):
    g = []
    cx, base = ox + 190, oy + 172
    layers = 8
    for l in range(layers):
        y = base - (l + 1) * 17
        g.append(rect(cx - 50, y, 100, 17, "#e7d3ae" if l % 2 else "#d9bd8a", "#8a6d3b", 1))
        for k in (-1, 1):
            g.append(rect(cx + k * 50 - (4 if k > 0 else 0) - 0, y + 4, 4, 9, INK, INK, 0.5))
    g.append(rect(cx - 62, oy + 10, 124, 162, "none", RED, 1.2, 3, "6,4"))
    g.append(sans(cx, oy + 8, "O_{tower} (inflated 25 mm)", 13, RED, "middle"))
    # cameras with view rays
    for (px, py, tx, ty) in ((ox + 40, oy + 70, cx - 50, oy + 95), (ox + 345, oy + 50, cx + 50, oy + 100)):
        g.append(rect(px - 12, py - 9, 24, 18, INK, INK, 1, 3))
        g.append(line(px, py, tx, ty - 12, BLUE, 1.2, "4,3"))
        g.append(line(px, py, tx, ty + 12, BLUE, 1.2, "4,3"))
    g.append(sans(ox + 40, oy + 50, "view v", 14, BLUE, "middle"))
    # RRT tree
    pts = [(0, 150), (40, 120), (30, 80), (80, 100), (70, 40), (110, 70), (120, 130), (150, 100), (160, 50), (190, 80), (175, 20)]
    edges = [(0, 1), (1, 2), (1, 3), (2, 4), (3, 5), (3, 6), (5, 7), (7, 8), (7, 9), (8, 10)]
    tx = ox + 380
    for a, b in edges:
        g.append(line(tx + pts[a][0] * 0.7, oy + 5 + pts[a][1] * 0.95, tx + pts[b][0] * 0.7, oy + 5 + pts[b][1] * 0.95, MUTED, 1))
    path = [0, 1, 3, 5, 7, 9]
    g.append("<polyline points=\"" + " ".join(f"{tx + pts[i][0] * 0.7:.1f},{oy + 5 + pts[i][1] * 0.95:.1f}" for i in path) + f"\" fill=\"none\" stroke=\"{ORANGE}\" stroke-width=\"3\"/>")
    g.append(circle(tx + pts[0][0] * 0.7, oy + 5 + pts[0][1] * 0.95, 5, GREEN, GREEN))
    g.append(circle(tx + pts[9][0] * 0.7, oy + 5 + pts[9][1] * 0.95, 5, RED, RED))
    g.append(sans(tx + 60, oy + 186, "RRTConnect trees in C", 14, MUTED, "middle"))
    return "".join(g)


def pic_push(ox, oy):
    g = []
    # tower slice with a block being pushed
    for l in range(5):
        y = oy + 40 + l * 22
        for k in range(3):
            moved = (l == 2 and k == 1)
            g.append(rect(ox + 30 + k * 52 + (18 if moved else 0), y, 50, 22, "#e7d3ae" if not moved else "#f2c27b", "#8a6d3b", 1))
    g.append(rect(ox + 36, oy + 40 + 5 * 22, 150, 5, MUTED, MUTED, 0))
    g.append(rect(ox - 12, oy + 76, 38, 9, INK, INK, 1, 3))
    g.append(arrow(ox + 26, oy + 80, ox + 62, oy + 80, ORANGE, 3, 10))
    g.append(sans(ox + 30, oy + 28, "rod, 15–25 mm push", 14, MUTED))
    # force vs displacement
    px, py, pw, ph = ox + 260, oy + 20, 270, 140
    g.append(line(px, py + ph, px + pw, py + ph, INK, 1.5))
    g.append(line(px, py + ph, px, py, INK, 1.5))
    g.append(sans(px + pw / 2, py + ph + 24, "displacement s", 14, MUTED, "middle"))
    g.append(sans(px - 8, py + 6, "F̂", 15, INK, "end"))
    real = [(0, 0), (20, 40), (40, 62), (80, 70), (140, 74), (200, 70), (250, 36)]
    sim = [(0, 0), (20, 52), (40, 80), (80, 92), (140, 96), (200, 90), (250, 44)]
    mk = lambda pts: " ".join(f"{px + x:.0f},{py + ph - y:.0f}" for x, y in pts)
    g.append(f'<polyline points="{mk(sim)}" fill="none" stroke="{BLUE}" stroke-width="2.5" stroke-dasharray="7,5"/>')
    g.append(f'<polyline points="{mk(real)}" fill="none" stroke="{INK}" stroke-width="2.5"/>')
    g.append(sans(px + 150, py + 22, "twin 𝓜(S, θ)", 14, BLUE))
    g.append(sans(px + 150, py + ph - 100 + 60, "real push", 14, INK))
    g.append(sans(px + pw + 10, py + 52, "→ θ", 15, ORANGE, "start", "bold"))
    return "".join(g)


def pic_imagine(ox, oy):
    g = []
    g.append(circle(ox + 40, oy + 95, 26, FAINT, INK, 2))
    g.append(sans(ox + 40, oy + 100, "S_t", 15, INK, "middle", "bold"))
    cands = [oy + 22, oy + 70, oy + 118, oy + 166]
    for n, cy in enumerate(cands):
        sel = n == 1
        g.append(arrow(ox + 66, oy + 95, ox + 158, cy, GREEN if sel else MUTED, 2.5 if sel else 1.2, 8))
        g.append(circle(ox + 175, cy, 14, GREEN if sel else "#ffffff", GREEN if sel else INK, 1.5))
        g.append(sans(ox + 175, cy + 5, f"a{n + 1}", 13, "#ffffff" if sel else INK, "middle", "bold"))
        for r in range(4):
            ok = (n == 1 and r != 3) or (n == 0 and r < 1) or (n == 2 and r < 2) or (n == 3 and r < 1)
            x = ox + 225 + r * 44
            g.append(line(ox + 190, cy, x - 12, cy, LINE, 1))
            g.append(rect(x - 11, cy - 11, 22, 22, "#e6f4ea" if ok else "#fbe9e7", GREEN if ok else RED, 1.5, 3))
            g.append(sans(x, cy + 6, "✓" if ok else "✗", 16, GREEN if ok else RED, "middle", "bold"))
    g.append(sans(ox + 315, oy + 6, "rollouts o_i  (θ_i, S_i)", 14, MUTED, "middle"))
    g.append(f'<path d="M {ox + 380} {cands[3]} Q {ox + 410} {cands[3]} {ox + 410} {oy + 192} L {ox + 40} {oy + 192}" fill="none" stroke="{ORANGE}" stroke-width="2" stroke-dasharray="6,4"/>')
    g.append(arrow(ox + 40, oy + 192, ox + 40, oy + 124, ORANGE, 2, 9, "6,4"))
    g.append(sans(ox + 425, oy + 128, "unsure?", 14, ORANGE, "start", "bold"))
    g.append(sans(ox + 425, oy + 146, "probe → update w", 14, ORANGE, "start", "bold"))
    return "".join(g)


def pic_loop(ox, oy):
    g = []
    cx, base = ox + 150, oy + 172
    for l in range(8):
        y = base - (l + 1) * 17
        for k in range(3):
            if l == 3 and k == 1:
                g.append(rect(cx - 75 + k * 50, y, 50, 17, "none", GREEN, 1.5, 0, "4,3"))
                continue
            g.append(rect(cx - 75 + k * 50, y, 50, 17, "#e7d3ae" if l % 2 else "#d9bd8a", "#8a6d3b", 1))
    g.append(arrow(cx + 40, base - 4 * 17 + 8, cx + 135, base - 4 * 17 + 8, GREEN, 3, 10))
    g.append(sans(cx + 140, base - 4 * 17 + 44, "block k* out", 14, GREEN, "start", "bold"))
    g.append(rect(cx + 150, oy + 24, 120, 40, FAINT, INK, 1.5, 6))
    g.append(sans(cx + 210, oy + 50, "re-scan", 16, INK, "middle", "bold"))
    g.append(arrow(cx + 210, oy + 64, cx + 210, oy + 100, BLUE, 2, 9))
    g.append(sans(cx + 222, oy + 90, "S_{t+1}", 16, BLUE, "start", "bold"))
    g.append(f'<path d="M {cx + 210} {oy + 104} Q {cx + 210} {oy + 130} {cx + 150} {oy + 130} L {cx + 100} {oy + 130}" fill="none" stroke="{ORANGE}" stroke-width="2.5"/>')
    g.append(arrow(cx + 100, oy + 130, cx + 84, oy + 118, ORANGE, 2.5, 10))
    g.append(sans(cx + 222, oy + 124, "t ← t + 1", 16, ORANGE, "start", "bold"))
    return "".join(g)


PICS = [pic_calibration, pic_placement, pic_scan, pic_push, pic_imagine, pic_loop]


# ----------------------------------------------------------------------------------------------- layout
def column_height():
    best = 0
    for st in STAGES:
        h = 0
        for ln in st["lines"]:
            h += 44 if ln.startswith("#") else (22 if ln.startswith("n:") else EQ_LH)
        best = max(best, h)
    return best


def build():
    pic_h = 210
    body_top = TOP + 86 + pic_h + 14
    col_h = body_top - TOP + column_height() + 80
    width = MARGIN * 2 + N_COL * COL_W + (N_COL - 1) * GAP
    lanes = 150
    height = TOP + col_h + lanes
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">']
    s.append(f'<rect width="{width}" height="{height}" fill="#ffffff"/>')
    s.append(text(MARGIN, 52, "Closed-loop Jenga extraction with a calibrated digital twin", 36, INK, SANS, weight="bold", raw=True))
    s.append(sans(MARGIN, 84, "Perceive → place → scan & reconstruct → calibrate → imagine & probe → extract → re-scan.   Franka FR3 + wrist D405 + ArUco end-face stickers + MuJoCo twin.", 19, MUTED))
    # legend
    lx = width - MARGIN - 760
    s.append(rect(lx, 34, 16, 16, "#ffffff", INK, 2))
    s.append(sans(lx + 24, 48, "implemented and run", 16, INK))
    s.append(rect(lx + 210, 34, 16, 16, "#ffffff", ORANGE, 2, 0, "5,3"))
    s.append(sans(lx + 234, 48, "proposed, not yet implemented", 16, INK))
    s.append(line(lx + 470, 42, lx + 505, 42, BLUE, 2.5))
    s.append(sans(lx + 514, 48, "data passed on", 16, INK))

    tops = {}
    for i, st in enumerate(STAGES):
        x0 = MARGIN + i * (COL_W + GAP)
        y0 = TOP
        accent = ORANGE if st.get("dashed") else INK
        s.append(rect(x0, y0, COL_W, col_h, "#ffffff", accent, 2.2, 14, "9,6" if st.get("dashed") else ""))
        s.append(f'<path d="M {x0} {y0 + 70} L {x0} {y0 + 14} Q {x0} {y0} {x0 + 14} {y0} L {x0 + COL_W - 14} {y0} Q {x0 + COL_W} {y0} {x0 + COL_W} {y0 + 14} L {x0 + COL_W} {y0 + 70} Z" fill="{FAINT}" stroke="none"/>')
        s.append(line(x0, y0 + 70, x0 + COL_W, y0 + 70, LINE, 1.2))
        s.append(circle(x0 + 38, y0 + 36, 22, accent, accent))
        s.append(sans(x0 + 38, y0 + 44, str(i + 1), 24, "#ffffff", "middle", "bold"))
        s.append(sans(x0 + 74, y0 + 34, st["title"], 24, INK, "start", "bold"))
        s.append(sans(x0 + 74, y0 + 58, st["tag"], 15, accent if st.get("dashed") else MUTED))
        # pictogram
        s.append(PICS[i](x0 + 30, y0 + 86))
        s.append(line(x0 + 20, y0 + 86 + pic_h, x0 + COL_W - 20, y0 + 86 + pic_h, LINE, 1))
        y = body_top + 10
        for ln in st["lines"]:
            if ln.startswith("#"):
                y += 14
                s.append(sans(x0 + 24, y + 12, ln[1:].strip(), 16.5, BLUE, "start", "bold"))
                y += 30
            elif ln.startswith("n:"):
                s.append(sans(x0 + 24, y + 12, ln[2:].strip(), 14.5, MUTED))
                y += 22
            else:
                s.append(text(x0 + 24, y + 14, ln))
                y += EQ_LH
        # output chip
        cy = y0 + col_h - 56
        s.append(rect(x0 + 24, cy, COL_W - 48, 40, "#eef4fb", BLUE, 1.5, 20))
        s.append(sans(x0 + 44, cy + 26, "output", 14, BLUE, "start", "bold"))
        s.append(text(x0 + 110, cy + 26, "→  " + st["out"], 20, INK))
        tops[i] = (x0, y0)
        if i < N_COL - 1:
            ay = y0 + 36
            s.append(arrow(x0 + COL_W + 6, ay, x0 + COL_W + GAP - 6, ay, BLUE, 4, 14))
            ay2 = cy + 17
            s.append(arrow(x0 + COL_W + 6, ay2, x0 + COL_W + GAP - 6, ay2, BLUE, 2.5, 11))

    # return lanes from stage 6 to stage 3 (warm-started scan) and to stage 4 (posterior update)
    bottom = TOP + col_h
    x6 = MARGIN + 5 * (COL_W + GAP) + COL_W / 2
    x3 = MARGIN + 2 * (COL_W + GAP) + COL_W / 2
    x4 = MARGIN + 3 * (COL_W + GAP) + COL_W / 2 + 120
    r = 26
    for (xt, depth, color, dash, label) in (
            (x3, 46, BLUE, "", "next iteration:  S_{t+1} (warm-started reconstruction) and the twin 𝓜(S_{t+1}, θ)"),
            (x4, 100, ORANGE, "9,6", "posterior update with the observed outcome: w ← w · N(y_{obs} | ŷ, Σ)")):
        yl = bottom + depth
        d = (f"M {x6} {bottom} L {x6} {yl - r} Q {x6} {yl} {x6 - r} {yl} L {xt + r} {yl} Q {xt} {yl} {xt} {yl - r} L {xt} {bottom + 10}")
        s.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="3" stroke-dasharray="{dash}"/>')
        s.append(f'<polygon points="{xt},{bottom + 2} {xt - 8},{bottom + 16} {xt + 8},{bottom + 16}" fill="{color}"/>')
        s.append(text(xt + r + 10, yl - 10, label, 20, color, SERIF, "start"))
    s.append("</svg>")
    return "\n".join(s)


if __name__ == "__main__":
    OUT.write_text(build())
    print("wrote", OUT)
