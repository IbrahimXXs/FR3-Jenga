"""Compare a block run against a free-space reference run, offline (no robot needed).

    python franka/10_compare_runs.py results/franka-push-REF results/franka-push-BLOCK
    python franka/10_compare_runs.py REF BLOCK --calib 12 20 --no-show

Both runs must use the same push direction and start from (nearly) the same pose. The reference is
subtracted by travel; the constant offset between the runs is removed over the calibration window
(default 12-20 mm of travel). What remains should be flat within a few tenths of a N until the tool
touches something. The scatter over the quiet stretch (calibration end to --quiet-end) sets the noise;
the onset is the first travel where the deviation stays beyond 3 sigma for 3 consecutive 1 mm bins.
Panels: force-estimate deviation, lead deviation (x stiffness), then the raw curves of both runs.
"""

import argparse
import json
from pathlib import Path

import numpy as np

STIFFNESS_N_PER_MM = 3.0  # 3000 N/m


def profile(run: Path, direction, bin_mm: float = 1.0):
    data = np.genfromtxt(run / "push.csv", delimiter=",", names=True)
    summary = json.loads((run / "summary.json").read_text())
    keep = data["phase"] == 1
    travel = data["s_m"][keep] * 1000
    force = -(data["Fx_N"][keep] * direction[0] + data["Fy_N"][keep] * direction[1] + data["Fz_N"][keep] * direction[2])
    lead = data["pose_error_mm"][keep]
    bins = np.floor(travel / bin_mm).astype(int)
    used = np.unique(bins[travel >= 0])
    grid = (used + 0.5) * bin_mm
    return summary, grid, np.array([force[bins == b].mean() for b in used]), np.array([lead[bins == b].mean() for b in used])


def onset(grid, deviation, threshold, start_mm, bins=3):
    beyond = (np.abs(deviation) > threshold) & (grid > start_mm)
    for i in range(len(grid) - bins + 1):
        if beyond[i : i + bins].all():
            return float(grid[i] - 0.5)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("block", type=Path)
    parser.add_argument("--calib", type=float, nargs=2, default=[12.0, 20.0], metavar=("FROM", "TO"), help="travel window [mm] used to remove the constant offset")
    parser.add_argument("--quiet-end", type=float, default=50.0, help="end [mm] of the stretch used to estimate the noise")
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--output", type=Path, help="PNG path (default <block run>/compare.png)")
    args = parser.parse_args()

    ref_summary = json.loads((args.reference / "summary.json").read_text())
    direction = np.array(ref_summary["direction_base"], float)
    block_summary, g_b, f_b, l_b = profile(args.block, direction)
    _, g_r, f_r, l_r = profile(args.reference, direction)
    if np.dot(block_summary["direction_base"], direction) < 0.999:
        parser.error("the runs used different push directions")
    gap = np.linalg.norm(np.array(block_summary["start_position_m"]) - np.array(ref_summary["start_position_m"])) * 1000
    if gap > 3:
        print(f"warning: the runs start {gap:.1f} mm apart (keep under 3 mm)")

    grid = np.arange(max(g_b[0], g_r[0]), min(g_b[-1], g_r[-1]), 1.0)
    f_ref, f_blk = np.interp(grid, g_r, f_r), np.interp(grid, g_b, f_b)
    l_ref, l_blk = np.interp(grid, g_r, l_r), np.interp(grid, g_b, l_b)
    win = (grid >= args.calib[0]) & (grid <= args.calib[1])
    dev_f = f_blk - f_ref
    dev_f -= dev_f[win].mean()
    dev_l = (l_blk - l_ref) * STIFFNESS_N_PER_MM
    dev_l -= dev_l[win].mean()
    quiet = (grid > args.calib[1]) & (grid < args.quiet_end)
    sigma_f, sigma_l = max(dev_f[quiet].std(), 0.05), max(dev_l[quiet].std(), 0.05)
    onset_f = onset(grid, dev_f, 3 * sigma_f, args.calib[1])
    onset_l = onset(grid, dev_l, 3 * sigma_l, args.calib[1])
    print(f"noise over {args.calib[1]:.0f}-{args.quiet_end:.0f} mm: force {sigma_f:.2f} N, lead {sigma_l:.2f} N")
    print(f"force-estimate onset (beyond 3 sigma = {3 * sigma_f:.2f} N): {onset_f} mm")
    print(f"lead onset (beyond 3 sigma = {3 * sigma_l:.2f} N): {onset_l} mm")
    if onset_f is not None:
        after = dev_f[grid >= onset_f]
        print(f"deviation after onset: peak {after[np.argmax(np.abs(after))]:+.2f} N, mean {after.mean():+.2f} N ({abs(after.mean()) / sigma_f:.1f} sigma)")

    import matplotlib

    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(4, 1, sharex=True, figsize=(10, 11))
    for a, dev, sigma, name, found in ((ax[0], dev_f, sigma_f, "force-estimate deviation [N]", onset_f), (ax[1], dev_l, sigma_l, "lead deviation x stiffness [N]", onset_l)):
        a.plot(grid, dev, lw=1.8)
        a.axhspan(-3 * sigma, 3 * sigma, color="0.85", label="+-3 sigma of the quiet stretch")
        a.axhline(0, color="k", lw=0.5)
        a.axvspan(*args.calib, color="tab:green", alpha=0.1, label="offset calibration")
        if found is not None:
            a.axvline(found, color="r", ls="--", label=f"onset {found:.0f} mm")
        a.set_ylabel(name)
        a.legend(fontsize=7, loc="upper left")
    ax[2].plot(grid, f_ref, label="reference")
    ax[2].plot(grid, f_blk, label="block run")
    ax[2].set_ylabel("raw force estimate [N]")
    ax[2].legend(fontsize=7)
    ax[3].plot(grid, l_ref, label="reference")
    ax[3].plot(grid, l_blk, label="block run")
    ax[3].set_ylabel("lead [mm]")
    ax[3].set_xlabel("travel along push direction [mm]")
    ax[3].legend(fontsize=7)
    ax[0].set_title(f"{args.block.name} minus reference {args.reference.name}", fontsize=10)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    out = args.output or args.block / "compare.png"
    fig.savefig(out, dpi=130)
    print("saved", out)
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
