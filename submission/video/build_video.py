#!/usr/bin/env python
"""Builds the demonstration video (submission/G4_Demo_Video.mp4) from the narration, the session recording and the twin clips.

    python submission/video/build_video.py            # all stages
    python submission/video/build_video.py --only audio,captions   # just the retimed narration and the subtitle files

Inputs (not all are in the repository; see submission/video/README.md):
    assets/audio/narration_jeremy_v4.mp3     narration (ElevenLabs, voice "Jeremy - Casual Guy Next Door"), text in narration.txt
    assets/audio/whisper_words.json          word timings of that audio (faster-whisper, used only for timing)
    assets/sim/*.mp4                          digital-twin clips (render_sim_clips.py)
    Resources/session_lf1213.mp4              recording of the layer-first session on the real robot (hardware)
    results/scan-demo-real/demo.mp4           scan with the twin beside the real wrist camera
    --broll FILE                              optional close-up of the hand with the tool (hardware)
ffmpeg needs libx264 and the `subtitles` filter (libass).
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import cards as C  # noqa: E402

FPS, LEAD, TAIL = 30, 1.0, 2.0
TEMPO2 = 1.04  # the planning-and-control narration is played 4 % faster (keeps the video under four minutes)
SESSION = ROOT / "Resources" / "session_lf1213.mp4"
SCAN_DEMO = ROOT / "results" / "scan-demo-real" / "demo.mp4"
SIM = HERE / "assets" / "sim"
PLOTS = HERE / "assets" / "plots"
AUDIO = HERE / "assets" / "audio"
LOOP0 = 8335.0  # s into the recording: start of the single loop (one block of layer 9, scan to stack)
RESTACK = (11405.0, 11510.0)  # s into the recording: the carried block is lifted off and restacked
# The single loop in pieces: (from, to) in seconds of the loop, playback speed, caption, sub-caption
LOOP = [
    (0, 48, 16, "Look at the far face first", ""),
    (48, 104, 12, "Pick up the pushing tool", ""),
    (104, 150, 12, "Bring the tool to the block", ""),
    (150, 190, 6, "Probe: 10 mm at 4 mm/s", "force-limited, small enough to back out"),
    (190, 222, 4, "Belief update → safety filter", "probe 0.42 N: every limit holds"),
    (222, 262, 6, "GO: push the block 40 % out", "probe 0.42 N  ·  P(collapse) 0.00"),
    (262, 340, 24, "Tool back to its socket", ""),
    (340, 440, 40, "Check the neighbours, find the free slot", ""),
    (440, 500, 12, "Grasp the other end and pull", ""),
    (500, 535, 12, "Carry clear of the tower", ""),
    (535, 552, 8, "Set down on top", ""),
    (552, 584, 8, "Push in and align", ""),
    (584, 618, 8, "Done: the tower is scanned again", ""),
]
# where the sentences of the loop section start, in seconds after the loop starts on screen (the narration is paused to follow the robot)
LOOP_SENTENCE_AT = [0.3, 4.2, 8.0, 14.0, 19.4, 26.5, 28.4, 39.2, 48.9]


def ffmpeg_bin():
    for c in (Path.home() / "miniconda3/envs/gtavi-ffmpeg/bin/ffmpeg", shutil.which("ffmpeg")):
        if c and Path(c).exists():
            return str(c)
    raise SystemExit("ffmpeg not found")


FF = ffmpeg_bin()


def run(args):
    r = subprocess.run([FF, "-y", "-v", "error", *map(str, args)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("ffmpeg failed:\n" + " ".join(map(str, args))[:1500] + "\n" + r.stderr[-3000:])


# ------------------------------------------------------------------------------------------ narration timing
def norm(tok):
    t = tok.lower().replace("%", " percent ").replace("-", " ").replace("’", "'")
    return [x for x in re.sub(r"[^a-z0-9.' ]", " ", t).replace("'s", " s").split() if x.strip(".")] or []


def align(text_file="narration.txt", words_file="whisper_words.json"):
    """Every word of the narration text with its time in the audio: [(word, start, end, sentence index, paragraph index)]."""
    text = (HERE / text_file).read_text().strip()
    words = json.loads((AUDIO / words_file).read_text())
    a, a_src = [], []  # normalised script tokens and the script word each came from
    script = []
    for pi, para in enumerate(text.split("\n\n")):
        for si, sent in enumerate(re.split(r"(?<=[.!?])\s+", para.strip())):
            for w in sent.split():
                script.append([w, None, None, None, pi, len(script)])
                script[-1][3] = (pi, si)
    for k, w in enumerate(script):
        for t in norm(w[0]):
            a.append(t.strip("."))
            a_src.append(k)
    b, b_src = [], []
    for k, w in enumerate(words):
        for t in norm(w["w"]):
            b.append(t.strip("."))
            b_src.append(k)
    for i, j, n in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for d in range(n):
            s, w = script[a_src[i + d]], words[b_src[j + d]]
            s[1] = w["s"] if s[1] is None else min(s[1], w["s"])
            s[2] = w["e"] if s[2] is None else max(s[2], w["e"])
    for k, s in enumerate(script):  # the few words whisper wrote differently: between their neighbours
        if s[1] is None:
            prev = next((script[i][2] for i in range(k - 1, -1, -1) if script[i][2] is not None), 0.0)
            nxt = next((script[i][1] for i in range(k + 1, len(script)) if script[i][1] is not None), prev + 0.3)
            s[1], s[2] = prev, nxt
    keys, out = [], []
    for s in script:
        if s[3] not in keys:
            keys.append(s[3])
        out.append((s[0], float(s[1]), float(s[2]), keys.index(s[3]), s[4]))
    return out


def sentences(al):
    n = max(w[3] for w in al) + 1
    return [dict(start=min(w[1] for w in al if w[3] == k), end=max(w[2] for w in al if w[3] == k), para=[w[4] for w in al if w[3] == k][0],
                 text=" ".join(w[0] for w in al if w[3] == k)) for k in range(n)]


def duration(path):
    r = subprocess.run([str(Path(FF).with_name("ffprobe")), "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    return float(r.stdout.strip())


def retime(sent, sent2):
    """Audio pieces [(audio from, audio to, video time of its start)] of the main narration, the screen time the loop starts at, its length,
    when the planning-and-control narration starts, and when the rest of the main narration goes on. The main narration's own one-sentence
    note on planning and control (the last sentence of the loop paragraph) is left out: the dedicated part replaces it."""
    first = next(k for k, s in enumerate(sent) if s["para"] == 4)  # 'Here is one complete round ...'
    drop = max(k for k, s in enumerate(sent) if s["para"] == 5)
    last = drop - 1
    assert last - first + 1 == len(LOOP_SENTENCE_AT), (first, last)
    cut = lambda k: 0.5 * (sent[k - 1]["end"] + sent[k]["start"])  # noqa: E731  the middle of the pause before sentence k
    total = sent[-1]["end"] + 0.4
    pieces = [(0.0, cut(first), LEAD)]
    l0 = LEAD + sent[first]["start"]
    at = list(LOOP_SENTENCE_AT)
    for i in range(len(at)):
        k = first + i
        a0, a1 = cut(k), cut(k + 1)
        v = l0 + at[i] - (sent[k]["start"] - a0)
        if pieces and v < pieces[-1][2] + (pieces[-1][1] - pieces[-1][0]):
            v = pieces[-1][2] + (pieces[-1][1] - pieces[-1][0])
        pieces.append((a0, a1, v))
    loop_len = sum((b - a) / sp for a, b, sp, *_ in LOOP)
    plan_at = l0 + max(loop_len, at[-1] + (sent[last]["end"] - sent[last]["start"]) + 0.4) + 0.6
    rest_at = plan_at + (sent2[-1]["end"] + 0.3) / TEMPO2 + 0.5
    a0 = cut(drop + 1)
    pieces.append((a0, total, rest_at + 0.3 - (sent[drop + 1]["start"] - a0)))
    return pieces, l0, loop_len, plan_at, rest_at, drop


def vt(pieces, t):
    for a0, a1, v in pieces:
        if a0 <= t <= a1 + 1e-6:
            return v + (t - a0)
    return pieces[-1][2] + (t - pieces[-1][0])


def write_audio(pieces, plan_at, total, out):
    def pcm(name, *flt):
        raw = subprocess.run([FF, "-v", "error", "-i", str(AUDIO / name), *flt, "-ac", "1", "-ar", "44100", "-f", "f32le", "-"], capture_output=True).stdout
        return np.frombuffer(raw, dtype=np.float32)

    x = pcm("narration_jeremy_v4.mp3")
    x2 = pcm("narration_planning_v4.mp3", "-af", f"atempo={TEMPO2}")
    x2 = x2 * (float(np.sqrt(np.mean(x ** 2))) / max(1e-6, float(np.sqrt(np.mean(x2 ** 2)))))  # the same loudness as the main take
    sr = 44100
    y = np.zeros(int(total * sr) + sr, dtype=np.float32)
    fade = int(0.012 * sr)
    for a0, a1, v, src in [(a, b_, c, x) for a, b_, c in pieces] + [(0.0, len(x2) / sr, plan_at, x2)]:
        seg = src[int(a0 * sr):int(a1 * sr)].copy()
        if len(seg) > 2 * fade:
            seg[:fade] *= np.linspace(0, 1, fade)
            seg[-fade:] *= np.linspace(1, 0, fade)
        i = int(v * sr)
        y[i:i + len(seg)] += seg[:max(0, len(y) - i)]
    y = np.clip(y[:int(total * sr)] * (0.97 / max(1e-6, float(np.abs(y).max()))), -1, 1)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((y * 32767).astype(np.int16).tobytes())


# ------------------------------------------------------------------------------------------ captions
def cues(al, tmap, max_chars=44):
    """Subtitle cues of at most two lines: [(start, end, text)] in video time (``tmap``: audio time -> video time)."""
    out, cur = [], []

    def flush():
        if not cur:
            return
        txt = " ".join(w[0] for w in cur)
        if len(txt) > max_chars:  # two balanced lines
            ws, best = txt.split(), None
            for k in range(1, len(ws)):
                a, b = " ".join(ws[:k]), " ".join(ws[k:])
                if best is None or abs(len(a) - len(b)) < best[0]:
                    best = (abs(len(a) - len(b)), a + "\n" + b)
            txt = best[1]
        out.append([tmap(cur[0][1]) - 0.05, tmap(cur[-1][2]) + 0.30, txt])
        cur.clear()

    for k, w in enumerate(al):
        length = len(" ".join(x[0] for x in cur + [w]))
        new_sentence = bool(cur) and cur[-1][3] != w[3]
        gap = bool(cur) and tmap(w[1]) - tmap(cur[-1][2]) > 0.7
        if cur and (length > 2 * max_chars or new_sentence or gap or (length > max_chars and cur[-1][0][-1] in ",;:")):
            flush()
        cur.append(w)
    flush()
    return out


def tidy(cs):
    cs = sorted(cs)
    for a, b in zip(cs, cs[1:]):
        a[1] = min(a[1], b[0] - 0.04)
    return [(max(0.0, a), b, t) for a, b, t in cs]


def ts(t, sep):
    h, m, s = int(t // 3600), int(t % 3600 // 60), t % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", sep) if sep == "," else f"{h:d}:{m:02d}:{s:05.2f}"


def write_captions(cs, srt, ass):
    srt.write_text("".join(f"{i}\n{ts(a, ',')} --> {ts(b, ',')}\n{t}\n\n" for i, (a, b, t) in enumerate(cs, 1)))
    head = ("[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\nWrapStyle: 2\nScaledBorderAndShadow: yes\n\n[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, "
            "Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            "Style: Sub,Arial,46,&H00FFFFFF,&H00FFFFFF,&H78000000,&H78000000,-1,0,0,0,100,100,0,0,3,10,0,2,120,120,46,1\n\n[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
    ass.write_text(head + "".join(f"Dialogue: 0,{ts(a, '.')},{ts(b, '.')},Sub,,0,0,0,,{t.replace(chr(10), chr(92) + 'N')}\n" for a, b, t in cs))


# ------------------------------------------------------------------------------------------ video segments
class Builder:
    def __init__(self, work):
        self.work, self.t, self.segs, self.n = work, 0.0, [], 0
        work.mkdir(parents=True, exist_ok=True)

    def png(self, im, tag):
        p = self.work / f"ov_{self.n:02d}_{tag}.png"
        im.save(p)
        return p

    def frames(self, until):
        n = round(until * FPS) - round(self.t * FPS)
        if n <= 0:
            raise SystemExit(f"segment {self.n} has no frames (until {until:.2f}, now {self.t:.2f})")
        return n

    def out(self, until, inputs, graph, last):
        o = self.work / f"seg_{self.n:02d}.mp4"
        run([*inputs, "-filter_complex", graph, "-map", f"[{last}]", "-r", FPS, "-frames:v", self.frames(until), "-c:v", "libx264", "-preset", "veryfast",
             "-crf", "15", "-pix_fmt", "yuv420p", "-an", o])
        self.segs.append(o)
        print(f"  seg {self.n:02d}  {self.t:7.2f} -> {until:7.2f} s  {o.name}", flush=True)
        self.t, self.n = until, self.n + 1

    @staticmethod
    def overlays(base, pngs, first_input, start=0):
        """Filter chain compositing PNG overlays: each is (path, from, to) in segment time or just a path."""
        g, last, ins = "", base, []
        for k, ov in enumerate(pngs):
            path, t0, t1 = (ov if isinstance(ov, tuple) else (ov, None, None))
            ins += ["-loop", "1", "-framerate", FPS, "-i", path]
            en = "" if t0 is None else f":enable='between(t,{t0:.2f},{t1:.2f})'"
            g += f";[{last}][{first_input + k}:v]overlay=0:0{en}[o{start + k}]"
            last = f"o{start + k}"
        return g, last, ins

    def clip(self, until, src, ss, length, overlays=(), crop=None, title=None):
        dur = self.frames(until) / FPS
        pre = f"crop={crop}," if crop else ""
        g = (f"[0:v]setpts=(PTS-STARTPTS)*{dur / length:.6f},fps={FPS},{pre}scale=1920:1080:flags=lanczos:force_original_aspect_ratio=increase,"
             f"crop=1920:1080,setsar=1,format=yuv420p[b]")
        og, last, ins = self.overlays("b", list(overlays), 1)
        inputs = ["-ss", f"{ss:.3f}", "-t", f"{length + 1.0:.3f}", "-i", src, *ins]
        g += og
        if title is not None:  # (png, fade-out time)
            k = 1 + len(overlays)
            inputs += ["-loop", "1", "-framerate", FPS, "-i", title[0]]
            g += f";[{k}:v]format=rgba,fade=t=out:st={title[1]:.2f}:d=0.6:alpha=1[tt];[{last}][tt]overlay=0:0[tv]"
            last = "tv"
        self.out(until, inputs, g, last)

    def card(self, until, png, overlays=()):
        g = f"[0:v]fps={FPS},scale=1920:1080,setsar=1,format=yuv420p[b]"
        og, last, ins = self.overlays("b", list(overlays), 1)
        self.out(until, ["-loop", "1", "-framerate", FPS, "-i", png, *ins], g + og, last)

    def side_by_side(self, until, left, right, length, overlays=()):
        dur = self.frames(until) / FPS
        g = (f"[0:v]crop=960:1080:480:0[l];[1:v]crop=960:1080:480:0[r];[l][r]hstack=inputs=2,setpts=(PTS-STARTPTS)*{dur / length:.6f},fps={FPS},"
             f"drawbox=x=958:y=0:w=4:h=1080:color=white@0.25:t=fill,setsar=1,format=yuv420p[b]")
        og, last, ins = self.overlays("b", list(overlays), 2)
        self.out(until, ["-i", left, "-i", right, *ins], g + og, last)


def build(args):
    al, al2 = align(), align("narration_planning.txt", "whisper_words_planning.json")
    sent, sent2 = sentences(al), sentences(al2)
    pieces, l0, loop_len, plan_at, rest_at, drop = retime(sent, sent2)
    total = vt(pieces, sent[-1]["end"]) + TAIL
    S = lambda k: vt(pieces, sent[k]["start"])  # noqa: E731  screen time a sentence of the main narration starts at
    S2 = lambda k: plan_at + sent2[k]["start"] / TEMPO2  # noqa: E731  ... and of the planning-and-control narration
    print(f"narration {sent[-1]['end']:.1f} s + {sent2[-1]['end']:.1f} s; video {total:.1f} s ({int(total // 60)}:{total % 60:04.1f}); loop on screen at {l0:.1f} s "
          f"for {loop_len:.1f} s; planning and control at {plan_at:.1f} s; the rest from {rest_at:.1f} s")
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    wav, srt, ass = work / "narration.wav", HERE / "captions.srt", work / "captions.ass"
    write_audio(pieces, plan_at, total, wav)
    cs = tidy(cues([w for w in al if w[3] != drop], lambda t: vt(pieces, t)) + cues(al2, lambda t: plan_at + t / TEMPO2))
    write_captions(cs, srt, ass)
    (HERE / "timeline.json").write_text(json.dumps(dict(total_s=round(total, 2), loop_start_s=round(l0, 2), planning_control_start_s=round(plan_at, 2), sentences=sorted(
        [dict(at_s=round(S(k), 2), text=s["text"]) for k, s in enumerate(sent) if k != drop] +
        [dict(at_s=round(S2(k), 2), text=s["text"]) for k, s in enumerate(sent2)], key=lambda d: d["at_s"])), indent=1))
    if args.only and "video" not in args.only:
        return
    b = Builder(work)
    card = lambda im, tag: b.png(im, tag)  # noqa: E731
    idx = {p: [k for k, s in enumerate(sent) if s["para"] == p] for p in range(10)}

    # 1 title over the real robot, then the same clip clear
    t_end = S(idx[1][0])
    b.clip(t_end, SESSION, LOOP0 + 440, 144, overlays=[(card(C.badge("real", f"{144 / t_end:.0f}× speed"), "badge"), S(idx[0][1]) - 0.2, 999)],
           title=(card(C.title_overlay(), "title"), S(idx[0][1]) - 0.9))
    # 2 the problem: which block carries the load; no wrist force sensor
    b.card(S(idx[1][2]), card(C.hazard_card(1), "hazard1"))
    b.card(S(idx[1][3]), card(C.hazard_card(2), "hazard2"))
    if args.broll and Path(args.broll).exists():
        b.clip(S(idx[2][0]), args.broll, 0.6, S(idx[2][0]) - b.t, overlays=[card(C.badge("real", "close-up"), "badge"),
               card(C.chip("No force sensor on the wrist", "force is estimated from the joint torques (about 0.5 N)"), "chip")])
    else:
        b.clip(S(idx[2][0]), SESSION, LOOP0 + 150, 40, crop="640:360:330:250", overlays=[card(C.badge("real"), "badge"),
               card(C.chip("No force sensor on the wrist", "force is estimated from the joint torques (about 0.5 N)"), "chip")])
    # 3 closed loop; scan and twin
    b.card(S(idx[2][1]), card(C.pipeline_card(), "pipeline"))
    d = S(idx[3][0]) - b.t
    im = C.canvas()
    C.pill(im, (48, 462), "SIMULATION (left)  +  REAL wrist camera (right)  ·  2× speed", C.GOLD, size=30)
    b.clip(S(idx[3][0]), SCAN_DEMO, 3.0, 2 * d, overlays=[card(im, "badge")])
    # 4 calibration; imagination in the twin
    b.card(S(idx[3][2]), card(C.calibration_card(), "calib"))
    b.clip(S(idx[3][3]), SIM / "twin_orbit.mp4", 0, 6.0, overlays=[card(C.badge("sim"), "badge"), card(C.chip("The scanned tower, rebuilt in the twin", "54 blocks from the wrist-camera scan"), "chip")])
    t0, t1 = S(idx[3][3]), S(idx[3][4])
    left = C.chip("Imagined: a loose side block", "P(collapse) 0.00  →  candidate", y=150, color=C.GO, sub_color=C.GO)
    right = C.chip("Imagined: the load-bearing block", "P(collapse) 1.00  →  never pushed", y=150, color=C.NOGO, x=1008, sub_color=C.NOGO)
    b.side_by_side(l0, SIM / "twin_two_step_go.mp4", SIM / "twin_two_step_nogo.mp4", 10.6,
                   overlays=[card(C.badge("sim"), "badge"), card(left, "left"), (card(right, "right"), t1 - t0 - 0.3, 999)])
    # 5-6 one complete round on the real robot (single loop), piece by piece
    assert abs(b.t - l0) < 0.05, (b.t, l0)
    assert len(idx[5]) == len(LOOP_SENTENCE_AT) - len(idx[4]) + 1, idx[5]
    go_panel = C.panel("Safety filter: go rule", [("P(collapse)", "≤ 0.20"), ("P(block tips)", "≤ 0.20"), ("P(slip in the grasp)", "≤ 0.35"),
                                                  ("P(not placed)", "≤ 0.35"), ("tower movement", "≤ 25")], foot="checked on the belief after the probe")
    t = l0
    for k, (f0, f1, sp, cap, sub) in enumerate(LOOP):
        t += (f1 - f0) / sp
        ov = [card(C.badge("real", f"single loop  ·  {sp}× speed"), "badge"), card(C.chip(cap, sub, color=C.GO if cap.startswith("GO") else C.TEXT), "chip")]
        if k in (3, 4):
            ov.append(card(go_panel, "panel"))
        b.clip(t, SESSION, LOOP0 + f0, f1 - f0, overlays=ov)
    # motion planning and control: title, RRT-Connect in the planning world, shortened path and trajectory, real tracking and force
    nums = json.loads((PLOTS / "planning_control_numbers.json").read_text())["planning"]
    b.card(S2(1) - 0.15, card(C.planning_control_card(), "pc_title"))
    keep = C.canvas()
    label = "collision world: tower padded by 5 cm  ·  arm links 12 mm  ·  back wall"
    w, _ = C.pill(C.canvas(), (0, 0), label, C.PANEL, size=28, fg=C.TEXT, weight="medium")
    C.pill(keep, (C.W - 48 - w, 42), label, C.PANEL, size=28, fg=C.TEXT, weight="medium", alpha=235)
    b.clip(S2(3) - 0.1, SIM / "plan_tree.mp4", 0, duration(SIM / "plan_tree.mp4") - 0.05, overlays=[
        card(C.badge("sim", "planning world"), "badge"),
        card(C.chip("Motion planning: RRT-Connect in 7 joints", f"two trees from start and goal ({nums['nodes_start_tree']} + {nums['nodes_goal_tree']} nodes), every step collision-checked"), "chip"),
        card(keep, "keep")])
    b.clip(S2(4) - 0.1, SIM / "plan_path.mp4", 0, duration(SIM / "plan_path.mp4") - 0.05, overlays=[
        card(C.badge("sim", "planning world"), "badge"),
        card(C.chip("Shortened path → quintic trajectory", f"{nums['waypoints_raw']} waypoints → {nums['waypoints_shortened']}  ·  rest to rest  ·  15 % of the speed limits  ·  1 kHz samples"), "chip")])
    b.clip(rest_at, PLOTS / "control_real_push.mp4", 0, duration(PLOTS / "control_real_push.mp4") - 0.05, overlays=[
        card(C.badge("real", "logged data of the probe shown above"), "badge")])
    # 7 how we made it faster
    b.card(S(idx[6][2]), card(C.speed_card(1), "speed1"))
    b.card(S(idx[6][4]), card(C.speed_card(2), "speed2"))
    b.card(S(idx[7][0]), card(C.speed_card(3), "speed3"))
    # 8 recovery on the real robot
    d = S(idx[8][0]) - b.t
    b.clip(S(idx[8][0]), SESSION, RESTACK[0], RESTACK[1] - RESTACK[0], overlays=[
        card(C.badge("real", f"{(RESTACK[1] - RESTACK[0]) / d:.0f}× speed"), "badge"),
        card(C.chip("A neighbour came out with the target", "found in the next scan  →  lifted off  →  restacked"), "chip")])
    # 9 results, 10 note on simulation, hardware and people, end
    b.card(S(idx[9][0]), card(C.results_card(), "results"))
    b.card(S(idx[9][-1]) - 0.2, card(C.disclosure_card(), "disclosure"))
    b.card(total, card(C.end_card(), "end"))

    lst = work / "concat.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in b.segs))
    out = Path(args.out)
    sub = str(ass).replace(":", r"\:")
    run(["-f", "concat", "-safe", "0", "-i", lst, "-i", wav, "-vf",
         f"subtitles='{sub}':fontsdir=/System/Library/Fonts/Supplemental,fade=t=in:st=0:d=0.5,fade=t=out:st={total - 0.8:.2f}:d=0.8",
         "-af", f"afade=t=out:st={total - 0.8:.2f}:d=0.8", "-c:v", "libx264", "-preset", "medium", "-crf", args.crf, "-pix_fmt", "yuv420p", "-r", FPS,
         "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-movflags", "+faststart", "-shortest", out])
    print("written:", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "submission" / "G4_Demo_Video.mp4"))
    ap.add_argument("--work", default=str(HERE / "build"))
    ap.add_argument("--broll", default=str(HERE / "assets" / "broll" / "closeup_tool.mp4"), help="close-up clip of the hand holding the tool (hardware)")
    ap.add_argument("--crf", default="22")
    ap.add_argument("--only", default="", help="comma list: audio,captions (skip the video)")
    a = ap.parse_args()
    a.only = [x for x in a.only.split(",") if x]
    build(a)
