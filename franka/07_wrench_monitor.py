"""Read-only live graphs of the estimated external force. The robot does not move.

Window layout
  left   force [N] (Fx Fy Fz and |F|), moment [Nm], and the 7 joint external torques [Nm] vs time
  right  the arm drawn from the measured joint angles: each joint is coloured by the size of its
         estimated external torque, the force vector is drawn at the tool; below it a bar chart
         of the signed external torque of each joint.

The FR3 has no force/torque sensor at the tool. The robot *estimates* the external torque at
each joint from its joint torque sensors and dynamic model (`tau_ext_hat_filtered`) and maps
it to a Cartesian force at the tool (`O_F_ext_hat_K`, base frame, the force the environment
exerts on the robot). A push on the tool shows up mostly in the joints nearest the lever arm
of the force. All values are shown relative to a "tare" (offset with the tool untouched),
taken at start and again whenever you press `t` in the window.

    python franka/07_wrench_monitor.py                 # live window, Ctrl+C / close to finish
    python franka/07_wrench_monitor.py --no-gui --seconds 20   # no window, save the figure only

On exit it saves wrench.csv and wrench.png to results/franka-wrench-<time>/.
"""

import csv
import threading
import time
from pathlib import Path

import numpy as np
import pylibfranka as pf

from franka_common import describe_margins, make_parser

# FR3 modified-DH parameters (Franka documentation): a, d, alpha for frames 1..7 and the flange.
DH_A = [0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088, 0.0]
DH_D = [0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0, 0.107]
DH_ALPHA = [0.0, -np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2, np.pi / 2, 0.0]
COLUMNS = ["t_s", "Fx_N", "Fy_N", "Fz_N", "Mx_Nm", "My_Nm", "Mz_Nm"] + [f"tau_ext_J{i}_Nm" for i in range(1, 8)]


def arm_points(q) -> np.ndarray:
    """Base, joint-frame origins 1..7 and the flange in the base frame, shape (9, 3)."""
    T, pts = np.eye(4), [np.zeros(3)]
    for i in range(8):
        theta = q[i] if i < 7 else 0.0
        ca, sa, ct, st = np.cos(DH_ALPHA[i]), np.sin(DH_ALPHA[i]), np.cos(theta), np.sin(theta)
        T = T @ np.array([[ct, -st, 0, DH_A[i]], [st * ca, ct * ca, -sa, -sa * DH_D[i]], [st * sa, ct * sa, ca, ca * DH_D[i]], [0, 0, 0, 1]])
        pts.append(T[:3, 3].copy())
    return np.array(pts)


class Sampler(threading.Thread):
    """Reads the robot state in the background and stores raw samples."""

    def __init__(self, robot):
        super().__init__(daemon=True)
        self.robot, self.stop_flag = robot, threading.Event()
        self.t0 = time.monotonic()
        self.rows, self.arm = [], None  # raw rows (COLUMNS order); latest (q, tool position)

    def run(self):
        while not self.stop_flag.is_set():
            state = self.robot.read_once()
            row = [time.monotonic() - self.t0, *state.O_F_ext_hat_K, *state.tau_ext_hat_filtered]
            self.arm = (np.array(state.q), np.array(state.O_T_EE)[12:15])
            self.rows.append(row)
            time.sleep(0.005)


def build_figure(tau_scale: float):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14, 8.5))
    grid = fig.add_gridspec(3, 2, width_ratios=[1.25, 1], height_ratios=[1, 1, 1], hspace=0.35, wspace=0.18)
    ax_f, ax_m, ax_t = (fig.add_subplot(grid[i, 0]) for i in range(3))
    ax_arm = fig.add_subplot(grid[:2, 1], projection="3d")
    ax_bar = fig.add_subplot(grid[2, 1])
    lines = {}
    for ax, names, unit in ((ax_f, ["Fx", "Fy", "Fz"], "force [N]"), (ax_m, ["Mx", "My", "Mz"], "moment [Nm]"), (ax_t, [f"J{i}" for i in range(1, 8)], "joint ext. torque [Nm]")):
        for n in names:
            (lines[(unit, n)],) = ax.plot([], [], lw=1.2, label=n)
        ax.set_ylabel(unit)
        ax.grid(alpha=0.3)
        ax.legend(ncol=7, fontsize=7, loc="upper left")
    (lines[("force [N]", "|F|")],) = ax_f.plot([], [], "k--", lw=1.0, label="|F|")
    ax_f.legend(ncol=4, fontsize=7, loc="upper left")
    ax_t.set_xlabel("time [s]")
    ax_f.set_title("estimated external force / torque (tare removed)", fontsize=10)
    bars = ax_bar.bar([f"J{i}" for i in range(1, 8)], np.zeros(7), color="tab:blue")
    ax_bar.set_ylabel("ext. torque [Nm]")
    ax_bar.set_ylim(-tau_scale, tau_scale)
    ax_bar.axhline(0, color="k", lw=0.6)
    ax_bar.grid(alpha=0.3, axis="y")
    ax_arm.set(xlim=(-0.2, 0.8), ylim=(-0.5, 0.5), zlim=(0, 1.0), xlabel="x [m]", ylabel="y [m]", zlabel="z [m]")
    ax_arm.set_box_aspect((1, 1, 1))
    ax_arm.set_title("where the estimate sits: joint colour = |ext. torque|, arrow = force on the tool", fontsize=9)
    fig.axes_all = dict(f=ax_f, m=ax_m, t=ax_t, arm=ax_arm, bar=ax_bar)
    return fig, lines, bars


def render(fig, lines, bars, data, offset, arm, window_s, tau_scale, live=True):
    """data: (n, 14) raw rows; offset: (13,) tare for columns 1..13; arm: (q, tool_pos)."""
    from matplotlib import cm

    ax = fig.axes_all
    t = data[:, 0]
    rel = data[:, 1:] - offset
    force = rel[:, :3]
    groups = {"force [N]": (["Fx", "Fy", "Fz"], force), "moment [Nm]": (["Mx", "My", "Mz"], rel[:, 3:6]), "joint ext. torque [Nm]": ([f"J{i}" for i in range(1, 8)], rel[:, 6:])}
    for unit, (names, values) in groups.items():
        for k, n in enumerate(names):
            lines[(unit, n)].set_data(t, values[:, k])
    lines[("force [N]", "|F|")].set_data(t, np.linalg.norm(force, axis=1))
    lo, hi = (t[-1] - window_s, t[-1]) if live else (t[0], t[-1])
    for key in ("f", "m", "t"):
        ax[key].set_xlim(lo, max(hi, lo + 1e-3))
        ax[key].relim()
        ax[key].autoscale_view(scalex=False)
    q, tool = arm
    tau_now, f_now = rel[-1, 6:], force[-1]
    if not live:  # saved figure: draw the arm at the moment of the largest force
        k = int(np.argmax(np.linalg.norm(force, axis=1)))
        tau_now, f_now = rel[k, 6:], force[k]
    pts = arm_points(q)
    a = ax["arm"]
    for artist in list(getattr(a, "_dyn", [])):
        artist.remove()
    chain = np.vstack([pts, tool])
    colours = cm.plasma(np.clip(np.abs(tau_now) / tau_scale, 0, 1))
    dyn = [a.plot(*chain.T, "-", color="0.35", lw=5, solid_capstyle="round")[0]]
    dyn.append(a.scatter(*pts[1:8].T, c=colours, s=260, edgecolors="k", depthshade=False))
    for i in range(7):
        dyn.append(a.text(*(pts[i + 1] + [0.03, 0, 0.03]), f"J{i + 1}", fontsize=8))
    length = min(0.04 * np.linalg.norm(f_now), 0.3)  # 4 cm per N, capped
    if np.linalg.norm(f_now) > 0.05:
        u = f_now / np.linalg.norm(f_now) * length
        dyn.append(a.quiver(*tool, *u, color="red", linewidth=3, arrow_length_ratio=0.25))
    dyn.append(a.text2D(0.02, 0.90, f"|F| = {np.linalg.norm(f_now):.2f} N   strongest joint: J{int(np.argmax(np.abs(tau_now))) + 1}\n{describe_margins(q)}", transform=a.transAxes, fontsize=9))
    a._dyn = dyn
    for bar, value in zip(bars, tau_now):
        bar.set_height(value)
        bar.set_color(cm.plasma(min(abs(value) / tau_scale, 1)))


def save(out: Path, data: np.ndarray, offset: np.ndarray, fig) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "wrench.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(COLUMNS)
        writer.writerows(np.column_stack([data[:, 0], data[:, 1:] - offset]).tolist())
    fig.savefig(out / "wrench.png", dpi=130)
    print("saved", out)


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0 = until you close the window / Ctrl+C)")
    parser.add_argument("--window", type=float, default=20.0, help="seconds of history in the live plots")
    parser.add_argument("--tau-scale", type=float, default=2.0, help="joint torque [Nm] that maps to full colour / bar range")
    parser.add_argument("--tare-seconds", type=float, default=2.0, help="initial tare time with the tool untouched")
    parser.add_argument("--no-gui", action="store_true", help="record without a window and save the figure")
    parser.add_argument("--output", type=Path, help="result directory (default results/franka-wrench-<time>)")
    parser.add_argument("--load-mass", type=float, help="tool mass [kg] to set before reading")
    parser.add_argument("--load-com", type=float, nargs=3, default=[0.0, 0.0, 0.05], metavar=("X", "Y", "Z"), help="tool centre of mass in the flange frame [m]")
    args = parser.parse_args()
    if args.no_gui and args.seconds <= 0:
        parser.error("--no-gui needs --seconds")
    out = args.output or Path("results") / time.strftime("franka-wrench-%Y%m%d-%H%M%S")
    if out.exists():
        parser.error(f"{out} already exists")

    import matplotlib

    if args.no_gui:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    robot = pf.Robot(args.ip, pf.RealtimeConfig.kIgnore)
    if args.load_mass is not None:
        robot.set_load(args.load_mass, args.load_com, (np.eye(3) * 1e-4).flatten().tolist())
    sampler = Sampler(robot)
    sampler.start()
    print(f"Keep the tool untouched for {args.tare_seconds:.0f} s (tare)...")
    time.sleep(args.tare_seconds)
    offset = np.mean(np.array(list(sampler.rows))[:, 1:], axis=0)
    print("tare done. Poke the tool gently. Press 't' in the window to tare again.")

    fig, lines, bars = build_figure(args.tau_scale)

    def snapshot(last=None):
        rows = sampler.rows[-last:] if last else sampler.rows
        return np.array(rows), sampler.arm

    try:
        if args.no_gui:
            time.sleep(args.seconds)
            data, arm = snapshot()
            render(fig, lines, bars, data, offset, arm, args.window, args.tau_scale, live=False)
        else:
            from matplotlib.animation import FuncAnimation

            def on_key(event):
                nonlocal offset
                if event.key == "t":
                    offset = np.mean(snapshot(20)[0][:, 1:], axis=0)
                    print("re-tared")

            def frame(_):
                data, arm = snapshot(int(args.window * 200))
                render(fig, lines, bars, data, offset, arm, args.window, args.tau_scale)

            fig.canvas.mpl_connect("key_press_event", on_key)
            fig.canvas.mpl_connect("close_event", lambda _event: sampler.stop_flag.set())
            fig.anim = FuncAnimation(fig, frame, interval=100, cache_frame_data=False)  # keep a reference
            if args.seconds > 0:
                timer = fig.canvas.new_timer(interval=int(args.seconds * 1000))
                timer.single_shot = True
                timer.add_callback(plt.close, fig)
                timer.start()
            plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        sampler.stop_flag.set()
    data, arm = snapshot()
    render(fig, lines, bars, data, offset, arm, args.window, args.tau_scale, live=False)
    save(out, data, offset, fig)
    rel = data[:, 1:4] - offset[:3]
    print(f"peak |F| above tare: {np.linalg.norm(rel, axis=1).max():.2f} N; noise (std of first {args.tare_seconds:.0f} s): {np.round(data[data[:, 0] < args.tare_seconds, 1:4].std(axis=0), 3)} N")


if __name__ == "__main__":
    main()
