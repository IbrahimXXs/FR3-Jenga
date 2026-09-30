"""Plot one or more 08_push_probe.py runs against time (or against travel). Offline, no robot needed.

    python franka/09_plot_push.py                          # newest run in results/, window + PNG
    python franka/09_plot_push.py results/franka-push-A results/franka-push-B   # overlay runs
    python franka/09_plot_push.py A B --x travel           # align runs by tool position instead of time
    python franka/09_plot_push.py --no-show                # only write the PNG

Overlay a free-space run (nothing in front) on a block run to see whether the deviation at the
block is larger than the run-to-run spread. The deviation and lead-force curves are drawn for
the approach and hold only: during the retract the friction bias flips sign and the free-space level no
longer applies, so those values are not forces.
"""

import argparse
import json
from pathlib import Path

import numpy as np

PHASE_APPROACH, PHASE_HOLD, PHASE_RETRACT = 1, 2, 3


def load(run: Path):
    data = np.genfromtxt(run / "push.csv", delimiter=",", names=True)
    summary = json.loads((run / "summary.json").read_text())
    return data, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", type=Path, help="result directories (default: newest in results/)")
    parser.add_argument("--x", choices=["time", "travel"], default="time", help="x axis")
    parser.add_argument("--no-show", action="store_true", help="do not open a window")
    parser.add_argument("--output", type=Path, help="PNG path (default <first run>/push_plot.png)")
    args = parser.parse_args()

    runs = args.runs or sorted(Path("results").glob("franka-push-*"))[-1:]
    if not runs:
        parser.error("no runs found in results/")

    import matplotlib

    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(4, 1, sharex=True, figsize=(10, 10))
    for i, run in enumerate(runs):
        data, summary = load(run)
        colour = f"C{i}"
        label = run.name.replace("franka-push-", "")
        x = data["t_s"] if args.x == "time" else data["s_m"] * 1000
        new_format = "dwell_s" in summary  # older logs had no hold phase: phase 2 was the retract
        approach = data["phase"] <= (PHASE_HOLD if new_format else PHASE_APPROACH)
        mask = lambda column: np.where(approach, data[column], np.nan)  # noqa: E731
        ax[0].plot(x, mask("dev_force_N"), color=colour, label=f"{label}: {summary['stop_reason'][:40]}")
        ax[1].plot(x, mask("lead_force_N"), color=colour)
        ax[2].plot(x, data["contact_force_N"], color=colour, lw=1)
        ax[3].plot(x, data["s_m"] * 1000 if args.x == "time" else data["t_s"], color=colour)
        for marker, phase_id, style in (("stop", PHASE_HOLD, ":"), ("retract", PHASE_RETRACT, "-.")):
            if marker == "retract" and not new_format:
                continue
            found = np.where(data["phase"] == phase_id)[0]
            if len(found):
                for a in ax[:3]:
                    a.axvline(x[found[0]], color=colour, ls=style, lw=1)
        if summary.get("armed_at_travel_mm") is not None:
            k = int(np.argmax(data["s_m"] * 1000 >= summary["armed_at_travel_mm"]))
            for a in ax[:2]:
                a.axvline(x[k], color=colour, ls="--", lw=0.6, alpha=0.6)
        stop = summary["stop_force_N"]
    for a in ax[:2]:
        a.axhline(stop, color="r", ls="--", lw=0.8)
        a.axhline(-stop, color="r", ls="--", lw=0.8)
        a.axhline(0, color="k", lw=0.5)
    ax[0].set_ylabel("force-estimate deviation [N]\n(from free-space level)")
    ax[1].set_ylabel("lead deviation x stiffness [N]\n(second, independent proxy)")
    ax[2].set_ylabel("raw force estimate [N]\n(stationary offset removed;\nfriction bias while moving)")
    ax[3].set_ylabel("travel [mm]" if args.x == "time" else "time [s]")
    ax[3].set_xlabel("time [s]" if args.x == "time" else "travel along push direction [mm]")
    ax[0].legend(fontsize=7, loc="upper left")
    ax[0].set_title("dashed vertical: detection armed; dotted: stop, hold starts; dash-dot: retract starts; red: stop threshold", fontsize=9)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    out = args.output or runs[0] / "push_plot.png"
    fig.savefig(out, dpi=130)
    print("saved", out)
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
