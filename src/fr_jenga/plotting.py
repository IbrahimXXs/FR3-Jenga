"""Export force/motion traces for fixture comparison and calibration."""
from pathlib import Path
import csv


def plot_trace(source: Path, destination: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with Path(source).open() as f:
        rows = list(csv.DictReader(f))
    t = [float(r["time_s"]) for r in rows]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
    for field, label in [("resisting_force_N", "Contact resistance"), ("actuator_effort_N", "Commanded axial force")]:
        axes[0].plot(t, [float(r[field]) for r in rows], label=label)
    axes[0].set_ylabel("Force (N)")
    for field, label in [("tool_travel_m", "Tool"), ("target_displacement_m", "Target block")]:
        axes[1].plot(t, [float(r[field]) * 1000 for r in rows], label=label)
    axes[1].set_ylabel("Axial motion (mm)")
    axes[2].plot(t, [float(r["neighbor_max_displacement_m"]) * 1000 for r in rows], label="Largest non-target motion")
    axes[2].set_ylabel("Neighbor motion (mm)")
    axes[2].set_xlabel("Simulation time (s)")
    previous = None
    for row in rows:
        if row["stage"] != previous:
            for ax in axes:
                ax.axvline(float(row["time_s"]), color="0.7", lw=0.6)
            axes[0].text(float(row["time_s"]), 1.01, row["stage"], rotation=35,
                         transform=axes[0].get_xaxis_transform(), fontsize=7)
            previous = row["stage"]
    for ax in axes:
        ax.legend(loc="best")
        ax.grid(alpha=0.2)
    fig.savefig(destination, dpi=160)
    plt.close(fig)
