#!/usr/bin/env python
"""Images and short animations for the top-level README, made from the report figures and the video clips.

    python submission/report/figures/make_figures.py      # the report figures (PDF)
    python scripts/make_readme_media.py                    # writes docs/media/

Needs PyMuPDF (PDF to PNG), Pillow, tectonic (the TikZ diagrams of the report as standalone images) and an ffmpeg with
palette filters. The real-robot animation is cut from Resources/session_lf1213.mp4 when that recording is present.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "submission" / "report" / "figures"
TEX = ROOT / "submission" / "report" / "main.tex"
SIM = ROOT / "submission" / "video" / "assets" / "sim"
OUT = ROOT / "docs" / "media"
FF = next((str(p) for p in (Path.home() / "miniconda3/envs/gtavi-ffmpeg/bin/ffmpeg",) if p.exists()), shutil.which("ffmpeg"))


def pdf_to_png(pdf: Path, png: Path, dpi: int = 220):
    doc = fitz.open(pdf)
    doc[0].get_pixmap(dpi=dpi).save(png)
    print("image:", png.relative_to(ROOT))


def tikz_figures():
    """Every tikzpicture of the report compiled on its own (same colours and fonts as in the paper)."""
    src = TEX.read_text()
    colors = "\n".join(re.findall(r"\\definecolor\{[^\n]*", src))
    pics = re.findall(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", src, flags=re.S)
    names = ["fig_overview", "fig_control_architecture", "fig_fallback_states"]
    tmp = Path(tempfile.mkdtemp())
    for name, pic in zip(names, pics):
        tex = tmp / f"{name}.tex"
        tex.write_text("\\documentclass[border=4pt]{standalone}\n\\usepackage[T1]{fontenc}\n\\usepackage{amsmath}\n\\usepackage{newtxtext}\n"
                       "\\usepackage{newtxmath}\n\\usepackage{xcolor}\n\\usepackage{tikz}\n"
                       "\\usetikzlibrary{arrows.meta,positioning,calc,fit,shapes.geometric}\n" + colors + "\n\\begin{document}\n" + pic + "\n\\end{document}\n")
        subprocess.run(["tectonic", str(tex)], cwd=tmp, check=True, capture_output=True)
        pdf_to_png(tmp / f"{name}.pdf", OUT / f"{name}.png", dpi=260)


def photo_strip():
    ims = [Image.open(FIG / f"real_{k}.jpg") for k in ("a_probe", "b_pushed", "c_grasp", "d_carry", "e_place")]
    h = 420
    ims = [im.resize((round(im.width * h / im.height), h)) for im in ims]
    gap = 10
    strip = Image.new("RGB", (sum(im.width for im in ims) + gap * (len(ims) - 1), h), "white")
    x = 0
    for im in ims:
        strip.paste(im, (x, 0))
        x += im.width + gap
    strip.save(OUT / "real_sequence.jpg", quality=88)
    print("image: docs/media/real_sequence.jpg")


def twin_pair():
    a, b = (Image.open(FIG / f"fig_twin_{k}.png").convert("RGB").crop((400, 100, 1400, 1100)).resize((560, 560)) for k in ("go", "nogo"))
    pair = Image.new("RGB", (1130, 560), "white")
    pair.paste(a, (0, 0))
    pair.paste(b, (570, 0))
    pair.save(OUT / "twin_go_nogo.jpg", quality=88)
    print("image: docs/media/twin_go_nogo.jpg")


def gif(inputs: list[str], graph: str, out: Path, fps: int = 10):
    """ffmpeg filter graph ending in [v] -> a palette GIF."""
    args = [FF, "-y", "-v", "error", *inputs, "-filter_complex",
            f"{graph};[v]fps={fps},split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4", str(out)]
    subprocess.run(args, check=True)
    print(f"animation: {out.relative_to(ROOT)}  ({out.stat().st_size / 1e6:.1f} MB)")


def animations():
    rec = ROOT / "Resources" / "session_lf1213.mp4"
    if rec.exists():  # one extraction on the real robot: push 40 %, then grasp, pull, carry, place, align (hardware, sped up)
        t0 = 8335.0
        gif(["-ss", f"{t0 + 222}", "-t", "40", "-i", str(rec), "-ss", f"{t0 + 440}", "-t", "144", "-i", str(rec)],
            "[0:v]setpts=PTS/10,crop=760:560:300:120,scale=420:-2[a];[1:v]setpts=PTS/18,crop=760:560:300:120,scale=420:-2[b];[a][b]concat=n=2:v=1[v]",
            OUT / "real_loop.gif", fps=8)
    gif(["-i", str(SIM / "twin_two_step_go.mp4"), "-i", str(SIM / "twin_two_step_nogo.mp4")],
        "[0:v]crop=960:1080:480:0,scale=300:-2[l];[1:v]crop=960:1080:480:0,scale=300:-2[r];[l][r]hstack=inputs=2[v]", OUT / "twin_go_nogo.gif")
    gif(["-i", str(SIM / "plan_tree.mp4"), "-i", str(SIM / "plan_path.mp4")],
        "[0:v]scale=560:-2[a];[1:v]scale=560:-2[b];[a][b]concat=n=2:v=1[v]", OUT / "planning_rrt_connect.gif")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("fig_calibration", "fig_filter", "fig_speed", "fig_placement", "fig_sim_policies"):
        if (FIG / f"{name}.pdf").exists():
            pdf_to_png(FIG / f"{name}.pdf", OUT / f"{name}.png")
    tikz_figures()
    photo_strip()
    twin_pair()
    animations()
