"""Jenga extraction on the real FR3: a dark dashboard in the browser.

    python scripts/jenga_live.py                  # opens http://127.0.0.1:8765 (attaches to a run that is already going)
    python scripts/jenga_live.py --session real8  # the tower / session (default real8)
    python scripts/jenga_live.py --no-browser     # serve only

The page starts and stops the run (scripts/extract_loop.py, the procedure agreed with the operator):
  tool check -> FULL SCAN + reconstruction (tower status: full, or which markers are already out) -> imagine every reachable block, harder snap
  levels for blocks that would stay in -> probe the lowest-risk one 10 mm, tool held -> belief update, imagine again -> go: extract (slow,
  then the snap) / no go: tool back + full rescan -> after an extraction: tool back + full rescan -> next round, until a collapse or Stop.
"Simulate" runs the same loop on a hidden twin (no robot, no camera) in the session <session>-sim, to try the page.

The run is its own process: closing the page or this server does not stop it. Stop = at the next safe point, tool in its socket.
The top-3 candidate videos are rendered in the background (low priority) as soon as a round is planned.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
STATES = ROOT / "results/calibration/states"
PY = sys.executable


# ------------------------------------------------------------------ helpers
def latest_state():
    return max(STATES.glob("state_*.json"), key=lambda p: int(re.search(r"(\d+)", p.name).group(1)))


def next_scan_tag():
    """Above every numbered scan folder: calibration_auto.rescan empties the folder it scans into."""
    tags = [int(m.group(1)) for p in (ROOT / "results").glob("scan-data-*") if (m := re.fullmatch(r"scan-data-(\d+)", p.name))]
    return (max(tags, default=900) // 10 + 1) * 10


def run_pid(session):
    """PID of the extract_loop.py of this session, or None."""
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            args = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        args = [a.decode(errors="replace") for a in args]
        if len(args) > 2 and args[1].endswith("extract_loop.py") and "--session" in args and args[args.index("--session") + 1] == session:
            return int(d.name)
    return None


def tail_lines(path, n, max_bytes=60000):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            return [x for x in f.read().decode(errors="replace").splitlines() if x.strip()][-n:]
    except OSError:
        return []


class Cache:
    """Re-reads a file only when it changes."""

    def __init__(self):
        self.d = {}

    def get(self, path, parse):
        try:
            st = path.stat()
        except OSError:
            return None
        key = (st.st_mtime_ns, st.st_size)
        hit = self.d.get(path)
        if hit and hit[0] == key:
            return hit[1]
        try:
            val = parse(path)
        except (OSError, ValueError):
            return hit[1] if hit else None
        self.d[path] = (key, val)
        return val


CACHE = Cache()


def parse_jsonl(path):
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass  # a line being written
    return out


# ------------------------------------------------------------------ the session
class Session:
    def __init__(self, name, sim=False):
        self.name, self.sim = name, sim
        self.dir = ROOT / "results/extraction" / name
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "vis").mkdir(exist_ok=True)
        self.video = dict(state=None, file=None, rendering=False, error=None)
        self.tower = dict(file=None, rendering=False, error=None)
        self.lock = threading.Lock()
        self.messages = []

    def say(self, text):
        self.messages = (self.messages + [f"{time.strftime('%H:%M:%S')}  {text}"])[-6:]

    # -- actions
    def start(self):
        if run_pid(self.name):
            return "already running"
        (self.dir / "stop_request").unlink(missing_ok=True)
        if self.sim:  # the same loop on a hidden twin: no robot, no camera, no scans
            cmd = [PY, "scripts/extract_loop.py", "--state", str(latest_state()), "--session", self.name, "--simulate", "--never-stop",
                   "--go-force", "1.0", "--approve-rounds", "0", "--max-extractions", "60"]
        else:
            fresh = self.scan_is_fresh()
            cmd = [PY, "scripts/extract_loop.py", "--state", str(latest_state()), "--session", self.name, "--scan-tag", str(next_scan_tag()),
                   "--extracted-from-scan", "--approve-rounds", "0", "--never-stop", "--go-force", "1.0"] + ([] if fresh else ["--rescan-first"])
            if fresh:
                self.say(f"the last thing the robot did was a full scan ({latest_state().name}): starting from it, no new scan")
        out = open(self.dir / f"driver_{time.strftime('%Y%m%d-%H%M%S')}.out", "w")
        subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)  # outlives this server
        msg = "simulation started" if self.sim else "run started on the robot"
        self.say(msg)
        return msg

    def scan_is_fresh(self):
        """True if the last robot action of this session was a completed full scan, and the newest state is that scan (a run stopped
        right after its rescan): then the next run starts from it instead of scanning again."""
        acts = r"scan: blocks gone|tower status:|probe 10 mm|probe stopped|extracting marker|chosen:|re-scan ->|tool check"
        last = next((ln for ln in reversed(tail_lines(self.dir / "run.log", 400)) if re.search(acts, ln)), "")
        if not re.search(r"scan: blocks gone|tower status:", last):
            return False
        log_t = (self.dir / "run.log").stat().st_mtime
        return abs(latest_state().stat().st_mtime - log_t) < 3600 and time.time() - latest_state().stat().st_mtime < 6 * 3600

    def stop(self):
        (self.dir / "stop_request").write_text(time.strftime("%H:%M:%S"))
        self.say("stop requested: the run stops at the next safe point, tool in its socket")
        return "stop requested"

    def cancel_stop(self):
        (self.dir / "stop_request").unlink(missing_ok=True)
        self.say("stop request withdrawn")
        return "stop withdrawn"

    def render(self, kind, forecast_state):
        """Top-3 videos or the tower picture of the latest round, in the background at the lowest CPU priority (the robot's control loop
        must not be starved: timing reflexes)."""
        slot = self.video if kind == "video" else self.tower
        with self.lock:
            if slot["rendering"]:
                return "already rendering"
            slot.update(rendering=True, error=None)
        args = ["--top", "3"] if kind == "video" else ["--tower"]

        def work():
            t0 = time.time()
            r = subprocess.run(["nice", "-n", "19", PY, "scripts/extract_visualize.py", "--session", self.name, *args], cwd=ROOT,
                               capture_output=True, text=True)
            files = [w for w in r.stdout.split() if w.endswith((".mp4", ".png"))]
            with self.lock:
                slot.update(rendering=False, state=forecast_state)  # also on a failure: no retry every second
                if r.returncode == 0 and files:
                    slot.update(file=files[-1], state=forecast_state, seconds=round(time.time() - t0))
                else:
                    slot["error"] = (r.stdout + r.stderr)[-400:] or "no output"
            self.say(f"{'videos' if kind == 'video' else 'tower view'} ready ({time.time() - t0:.0f} s)" if r.returncode == 0 and files
                     else f"{kind} rendering failed")

        threading.Thread(target=work, daemon=True).start()
        return "rendering"

    # -- the page's data
    def snapshot(self):
        d = self.dir
        pid = run_pid(self.name)
        st = CACHE.get(d / "status.json", lambda p: json.loads(p.read_text() or "{}")) or {}
        try:
            since = time.time() - (d / "status.json").stat().st_mtime
        except OSError:
            since = None
        rows = CACHE.get(d / "log.jsonl", parse_jsonl) or []
        log = tail_lines(d / "run.log", 400)
        # tower status and count from the log when the status file does not carry them
        tower = next((m.group(1) for line in reversed(log) if (m := re.search(r"tower status: (.*)", line))), None)
        extracted = st.get("extracted")
        if extracted is None:
            m = next((m for line in reversed(log) if (m := re.search(r"extracted so far: \d+ \[([\d, ]*)\]", line))), None)
            extracted = [int(x) for x in m.group(1).split(",") if x.strip()] if m else []
        # the latest round
        fc = next((r for r in reversed(rows) if r.get("event") == "forecast"), None)
        table, chosen, fstate = [], None, None
        if fc:
            fstate = fc.get("state")
            state = CACHE.get(STATES / fstate, lambda p: json.loads(p.read_text())) if fstate else None
            i = len(rows) - 1 - rows[::-1].index(fc)
            nxt = next((r for r in rows[i + 1:] if r.get("event") in ("probe", "decision", "extraction")), None)
            chosen = nxt.get("marker") if nxt else (st.get("marker") if st.get("round") == fc.get("round") else None)
            tb = fc["table"]
            for m in sorted((m for m, v in tb.items() if v.get("valid")), key=lambda m: tb[m]["risk"])[:10]:
                v = tb[m]
                b = (state or {}).get("blocks", {}).get(str(int(m) // 2), {})
                table.append(dict(marker=int(m), layer=b.get("layer"), slot=b.get("slot"), risk=round(v["risk"]), collapse=v["p_collapse"],
                                  notout=v["p_not_removed"], force=v["p_force_over"], peak=round(v["peak_force_N"], 1), level=v.get("level", 0),
                                  hazard=bool(v.get("hazard"))))
            if fstate and self.video["state"] != fstate and not self.video["rendering"] and table:
                self.render("video", fstate)  # new round: its videos, ready before anyone asks
        events = []
        today = time.strftime("%Y-%m-%d")
        for r in rows[-80:]:
            e = r.get("event")
            r = dict(r, time=r.get("time", "") if r.get("time", "").startswith(today) else r.get("time", "")[5:10] + " " + r.get("time", "")[11:])
            if e == "probe":
                fcast = r.get("forecast_force_N") or [0]
                events.append(dict(t=r["time"][-8:] if len(r["time"]) > 14 and r["time"].startswith(today) else r["time"], label="PROBE", kind="probe", marker=r["marker"],
                                   text=f"{r['observed_force_N']:.2f} N measured, twin {sum(fcast) / len(fcast):.2f} N"))
            elif e == "decision":
                f = r.get("forecast", {})
                events.append(dict(t=r["time"][-8:] if r["time"].startswith(today) else r["time"], label="DECISION", kind="go" if r["go"] else "nogo", marker=r["marker"],
                                   text=("EXTRACT" if r["go"] else "no go") + f"  (collapse {100 * f.get('p_collapse', 0):.0f} %, stays in {100 * f.get('p_not_removed', 0):.0f} %)"))
            elif e == "extraction":
                gone = set(r.get("gone", []))
                own = r["marker"] // 2
                if "gone" in r:
                    others = sorted(gone - {own})
                    events.append(dict(t=r["time"][-8:] if r["time"].startswith(today) else r["time"], label="EXTRACTION", kind="out" if own in gone and not others else "bad", marker=r["marker"],
                                       text=("OUT" if own in gone else "still in the tower") + (f"; also gone: {others}" if others else "")))
            elif e == "probe-failed":
                events.append(dict(t=r["time"][-8:] if r["time"].startswith(today) else r["time"], label="PROBE", kind="bad", marker=r.get("marker"), text="stopped before touching (see the run log)"))
        robot = None
        logs = [p for pat in ("robot_*.log", "probe_extract_m*.log", "extract_m*.log") for p in d.glob(pat)]
        if logs:
            f = max(logs, key=lambda p: p.stat().st_mtime)
            robot = dict(file=f.name, age=round(time.time() - f.stat().st_mtime), lines=tail_lines(f, 14))
        with self.lock:
            video = dict(self.video, url=self.url(self.video["file"]))
            towerimg = dict(self.tower, url=self.url(self.tower["file"]))
        return dict(session=self.name, pid=pid, stop=(d / "stop_request").exists(), status=st, since=since, tower=tower, extracted=extracted,
                    table=table, chosen=chosen, forecast_state=fstate, events=events[::-1][:30], log=log[-120:], robot=robot,
                    video=video, towerimg=towerimg, messages=self.messages[::-1], sim=self.sim)

    def url(self, file):
        if not file:
            return None
        p = Path(file).resolve()
        try:
            return "/files/" + str(p.relative_to(ROOT / "results"))
        except ValueError:
            return None


# ------------------------------------------------------------------ the server
PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Jenga live</title>
<style>
:root{--bg:#0f1115;--panel:#171a21;--line:#262b36;--text:#d7dce5;--dim:#8a93a6;--green:#3ecf8e;--red:#ef5b5b;--amber:#f0a73a;--blue:#5aa2ff;--violet:#a98bff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif}
header{display:flex;gap:16px;align-items:center;padding:14px 18px;border-bottom:1px solid var(--line);background:#12151b;position:sticky;top:0;z-index:2}
.phase{font-weight:700;font-size:20px;padding:8px 14px;border-radius:10px;background:#2a2f3a;min-width:210px;text-align:center;letter-spacing:.5px}
.detail{flex:1;min-width:0}.detail .main{font-size:16px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.detail .sub{color:var(--dim);font-size:13px}
.count{text-align:center;padding:0 10px}.count b{font-size:34px;line-height:1;color:var(--green);display:block}.count span{color:var(--dim);font-size:12px}
button{background:#232833;color:var(--text);border:1px solid #333a48;border-radius:9px;padding:9px 14px;font-size:14px;cursor:pointer}
button:hover{background:#2b3140}button.go{background:#1d4d36;border-color:#2b6d4d}button.stop{background:#5a2323;border-color:#7a3232}
button:disabled{opacity:.4;cursor:default}
main{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:14px;padding:14px 18px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px 14px}
.card h2{margin:0 0 8px;font-size:13px;font-weight:600;color:var(--dim);text-transform:uppercase;letter-spacing:.8px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:5px 6px;text-align:right;border-bottom:1px solid var(--line)}
th{color:var(--dim);font-weight:500;font-size:12px}td:first-child,th:first-child{text-align:left}tr.chosen td{background:#16301f}
.bar{display:inline-block;height:6px;border-radius:3px;background:#2a2f3a;width:46px;vertical-align:middle;margin-left:6px;overflow:hidden}.bar i{display:block;height:100%}
.tag{font-size:11px;padding:1px 6px;border-radius:6px;background:#3a2a12;color:var(--amber)}.lv{color:var(--violet)}
.ev{display:grid;grid-template-columns:100px 120px 1fr;gap:8px;padding:5px 0;border-bottom:1px solid var(--line)}.ev .t{color:var(--dim)}
.k-probe{color:var(--blue)}.k-go,.k-out{color:var(--green)}.k-nogo{color:var(--amber)}.k-bad{color:var(--red)}
pre{margin:0;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace;white-space:pre-wrap;word-break:break-word;max-height:330px;overflow:auto;color:#b9c1cf}
pre .hl{color:var(--green)}pre .bad{color:var(--red)}pre .act{color:var(--blue)}pre .cam{color:var(--amber)}
video,img.view{width:100%;border-radius:8px;background:#000;display:block}.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.muted{color:var(--dim)}.msg{color:var(--dim);font-size:12px}details summary{cursor:pointer;color:var(--dim);font-size:13px;margin:4px 0}
.stack>*+*{margin-top:14px}.banner{display:none;padding:10px 18px;background:#4a2e05;color:#ffd38a;font-weight:600}
.seg{display:flex}.seg button{border-radius:0}.seg button:first-child{border-radius:9px 0 0 9px}.seg button:last-child{border-radius:0 9px 9px 0}.seg button.on{background:#3a4a6b;border-color:#4d6290}
@media (max-width:1000px){main{grid-template-columns:1fr}header{flex-wrap:wrap}}
</style></head><body>
<div class="banner" id="banner"></div>
<header>
  <div class="phase" id="phase">-</div>
  <div class="detail"><div class="main" id="detail">connecting...</div><div class="sub" id="sub"></div></div>
  <div class="count"><b id="count">-</b><span>extracted</span></div>
  <div class="row">
    <div class="seg"><button id="vreal" onclick="setView('real')">Real robot</button><button id="vsim" onclick="setView('sim')" title="the same loop on a hidden twin: no robot, no camera">Simulation</button></div>
    <button class="go" id="start" onclick="act('start')">Start run</button>
    <button class="stop" id="stop" onclick="act('stop')">Stop at safe point</button>
  </div>
</header>
<main>
 <div class="stack">
  <div class="card"><h2>Tower</h2><div id="tower" class="muted">-</div></div>
  <div class="card"><h2>Candidates of the latest round <span class="muted" id="fstate"></span></h2>
   <table><thead><tr><th>marker</th><th>layer</th><th>risk</th><th>collapse</th><th>stays in</th><th>peak N</th><th>snap</th><th></th></tr></thead><tbody id="table"></tbody></table></div>
  <div class="card"><h2>Run log</h2><pre id="log"></pre></div>
 </div>
 <div class="stack">
  <div class="card"><h2>Top 3 in the twin</h2>
   <div class="row" style="margin-bottom:8px"><button onclick="act('video')">Render again</button><span class="msg" id="vstat"></span></div>
   <video id="video" controls muted playsinline></video></div>
  <div class="card"><h2>Results</h2><div id="events" class="muted">nothing yet</div></div>
  <div class="card"><h2>Robot</h2><div class="msg" id="rfile"></div><pre id="robot"></pre>
   <details><summary>Tower view (twin from four sides)</summary><div class="row" style="margin:6px 0"><button onclick="act('tower')">Render</button><span class="msg" id="tstat"></span></div><img class="view" id="towerimg"></details></div>
  <div class="msg" id="messages"></div>
 </div>
</main>
<script>
const COL={'returning the tool':'#2d64b8',scanning:'#2d64b8',planning:'#6b4fc2',imagining:'#6b4fc2',probing:'#b8741a',deciding:'#b8741a',extracting:'#b83a3a','round done':'#23874f',finished:'#3a4150','checking the tool':'#2d64b8',starting:'#3a4150'};
const $=id=>document.getElementById(id);let lastLog='',lastVideo='',lastTower='',lastTable='';let view=localStorage.getItem('view')||'real';
function setView(v){view=v;try{localStorage.setItem('view',v)}catch(e){};lastLog=lastVideo=lastTower=lastTable='';$('log').innerHTML='';$('robot').textContent='';$('video').removeAttribute('src');tick()}
function fmt(s){if(s==null)return'';s=Math.round(s);return s<60?s+' s':Math.floor(s/60)+' min '+(s%60)+' s'}
function bar(p,c){return `<span class="bar"><i style="width:${Math.round(100*p)}%;background:${c}"></i></span>`}
async function act(a){const r=await fetch('/api/'+a+'?view='+view,{method:'POST'});const t=await r.text();$('messages').textContent=t;tick()}
function cls(l){return /chosen:|scan: blocks gone|extracted so far|tower status/.test(l)?'hl':/do not extract|failed|collapsed|stopping|rejecting|surprised/.test(l)?'bad':/CAMERA/.test(l)?'cam':/extracting marker|probe 10 mm|re-scan|rescanning|tool check/.test(l)?'act':''}
async function tick(){
 let s;try{s=await (await fetch('/api/state?view='+view)).json()}catch(e){$('detail').textContent='server not answering';return}
 const st=s.status||{};let ph=s.pid?(st.phase||'running'):(st.phase==='finished'?'finished':'idle');
 if(s.pid&&/camera lost/.test(ph))ph='camera lost';
 $('phase').textContent=ph.toUpperCase();$('phase').style.background=ph==='camera lost'?'#b86a10':(COL[ph]||'#3a4150');
 $('detail').textContent=s.pid?(st.detail||''):(st.detail||'no run going');
 $('sub').textContent=`${s.sim?'SIMULATION':'REAL ROBOT'} · session ${s.session} · `+(s.pid?`run ${s.pid} · ${fmt(s.since)} in this step`:'press Start')+(st.round?` · round ${st.round}`:'')+(s.stop?' · STOP REQUESTED':'');
 $('banner').style.display=(s.pid&&ph==='camera lost')?'block':'none';$('banner').textContent='Camera lost: re-plug it (lsusb -t must show 5000M). The robot holds still and continues by itself.';
 $('vreal').classList.toggle('on',!s.sim);$('vsim').classList.toggle('on',s.sim);$('start').textContent=s.sim?'Start simulation':'Start run';
 document.title=(s.sim?'[SIM] ':'')+'Jenga live';
 $('count').textContent=(s.extracted||[]).length;$('start').disabled=!!s.pid;$('stop').textContent=s.stop?'Cancel stop':'Stop at safe point';
 $('stop').onclick=()=>act(s.stop?'cancel_stop':'stop');$('stop').disabled=!s.pid&&!s.stop;
 const ex=(s.extracted||[]).map(b=>`${2*b}/${2*b+1}`).join(', ');
 $('tower').innerHTML=s.tower&&s.tower.startsWith('FULL')?'<b>Full tower</b> (first scan)':(ex?`<b>${(s.extracted||[]).length} out</b> &nbsp;<span class="muted">markers</span> ${ex}`:'No block extracted yet');
 const tkey=JSON.stringify([s.table,s.chosen]);if(tkey!==lastTable){lastTable=tkey;
  $('table').innerHTML=s.table.map(r=>`<tr class="${r.marker===s.chosen?'chosen':''}"><td><b>${r.marker}</b>${r.marker===s.chosen?' ◀':''}</td><td>${r.layer??''}</td><td>${r.risk}</td>`+
   `<td>${Math.round(100*r.collapse)} %${bar(r.collapse,'#ef5b5b')}</td><td>${Math.round(100*r.notout)} %${bar(r.notout,'#f0a73a')}</td><td>${r.peak}</td>`+
   `<td class="lv">${r.level?'level '+r.level:''}</td><td>${r.hazard?'<span class="tag">touches misplaced</span>':''}</td></tr>`).join('')||'<tr><td colspan=8 class="muted">no round planned yet</td></tr>';}
 $('fstate').textContent=s.forecast_state?'· '+s.forecast_state:'';
 $('events').innerHTML=s.events.length?s.events.map(e=>`<div class="ev"><span class="t">${e.t}</span><span class="k-${e.kind}">${e.label} ${e.marker??''}</span><span>${e.text}</span></div>`).join(''):'nothing yet';
 const lg=s.log.join('\n');if(lg!==lastLog){const el=$('log'),bottom=el.scrollTop+el.clientHeight>=el.scrollHeight-20;lastLog=lg;
  el.innerHTML=s.log.map(l=>`<span class="${cls(l)}">${l.replace(/&/g,'&amp;').replace(/</g,'&lt;')}</span>`).join('\n');if(bottom)el.scrollTop=el.scrollHeight;}
 if(s.robot){$('rfile').textContent=`${s.robot.file} · updated ${fmt(s.robot.age)} ago`;$('robot').textContent=s.robot.lines.join('\n')}
 const v=s.video;$('vstat').textContent=v.rendering?'rendering the new round...':v.error?'render failed (see server terminal)':v.url?`round of ${v.state} · ${v.seconds??''} s to render`:'';
 if(v.url&&v.url!==lastVideo){lastVideo=v.url;$('video').src=v.url;$('video').play().catch(()=>{})}
 const t=s.towerimg;$('tstat').textContent=t.rendering?'rendering...':t.error?'failed':'';if(t.url&&t.url!==lastTower){lastTower=t.url;$('towerimg').src=t.url}
 if(s.messages.length)$('messages').innerHTML=s.messages.join('<br>');
}
tick();setInterval(tick,1000);
</script></body></html>"""


def make_handler(sessions):
    def pick(path):
        q = parse_qs(urlparse(path).query)
        return sessions["sim" if q.get("view", ["real"])[0] == "sim" else "real"]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            body = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                return self.send(200, PAGE, "text/html; charset=utf-8")
            if u.path == "/api/state":
                return self.send(200, json.dumps(pick(self.path).snapshot()))
            if u.path.startswith("/files/"):
                f = (ROOT / "results" / u.path[len("/files/"):]).resolve()
                if not str(f).startswith(str((ROOT / "results").resolve())) or not f.is_file():
                    return self.send(404, "not found", "text/plain")
                return self.send_file(f)
            self.send(404, "not found", "text/plain")

        def send_file(self, f):
            ctype = {".mp4": "video/mp4", ".png": "image/png", ".jpg": "image/jpeg"}.get(f.suffix, "application/octet-stream")
            size = f.stat().st_size
            rng = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            start, end = 0, size - 1
            if rng:
                start = int(rng.group(1) or 0)
                end = int(rng.group(2)) if rng.group(2) else size - 1
            with open(f, "rb") as fh:
                fh.seek(start)
                data = fh.read(end - start + 1)
            self.send_response(206 if rng else 200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(data)))
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            a = urlparse(self.path).path.rsplit("/", 1)[-1]
            session = pick(self.path)
            snap_state = None
            if a in ("video", "tower"):
                snap_state = session.snapshot().get("forecast_state")
            msg = {"start": session.start,
                   "stop": session.stop,
                   "cancel_stop": session.cancel_stop,
                   "video": lambda: session.render("video", snap_state) if snap_state else "no round planned yet",
                   "tower": lambda: session.render("tower", snap_state) if snap_state else "no round planned yet"}.get(a)
            self.send(200 if msg else 404, msg() if msg else "unknown action", "text/plain")

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="real8")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    sessions = dict(real=Session(args.session), sim=Session(args.session + "-sim", sim=True))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(sessions))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Jenga dashboard on {url}  (session {args.session}; Ctrl+C closes the page server, a run keeps going)", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
