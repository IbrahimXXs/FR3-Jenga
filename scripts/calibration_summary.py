"""Table of all analysed calibration pushes (run ``scripts/calibration_analyze_run.py`` on each run first)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = []
for run in sorted((ROOT / "results/calibration/runs").glob("*")):
    a = run / "analysis.json"
    if not a.exists():
        continue
    r = json.loads(a.read_text())
    m = r["meta"]
    disp = [abs(d["along_mm"]) for d in r.get("displacements", []) if abs(d["along_mm"]) < 10]
    rows.append((run.name, m["marker"], m["layer"], m["slot"], m["push_mm"], r.get("bias_N"), r.get("contact_force_N"), max(disp) if disp else float("nan"), m.get("tip_px")))
print("| run | marker | layer | slot | push mm | bias N | contact N | max drag of visible markers mm | rod tip px |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for r in rows:
    print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:.0f} | {r[5]:.2f} | {r[6]:.2f} | {r[7]:.1f} | {r[8]} |")
