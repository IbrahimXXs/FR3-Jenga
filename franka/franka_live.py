"""Live force-feedback window for 08_push_probe.py.

Runs in its own process: the control loop sends decimated samples through a queue and never
waits for the GUI, so drawing cannot delay the 1 kHz robot loop. Import-light on purpose
(numpy + matplotlib only), because the spawned process re-imports this module.

Sample message: ("s", t, phase, travel_mm, deviation_N, lead_force_N, raw_force_N, lead_mm, Fx, Fy, Fz)
End message:    ("end", summary_dict)
"""

import queue as queue_module
import time

import numpy as np

PHASES = ["calibrating (holding still)", "moving / calibrating", "HOLDING at the stop position", "RETRACTING", "done"]


def run_viewer(data_queue, config: dict) -> None:
    import matplotlib

    matplotlib.use("Agg" if config.get("headless_png") else "TkAgg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    stop = config["stop_force"]
    rows, state = [], {"armed_t": None, "stop_t": None, "end": None, "end_clock": None}

    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(11, 8.5))
    (l_dev,) = ax[0].plot([], [], color="C0", lw=2, label="force-estimate deviation")
    (l_lead,) = ax[0].plot([], [], color="C1", lw=1.5, label="lead x stiffness (2nd proxy)")
    for sign in (1, -1):
        ax[0].axhline(sign * stop, color="r", ls="--", lw=0.9)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_ylabel("deviation from free-space\nlevel [N]")
    ax[0].legend(loc="upper left", fontsize=8)
    (l_raw,) = ax[1].plot([], [], color="0.4", lw=1.5, label="raw estimate along push (stationary offset removed)")
    (l_fx,) = ax[1].plot([], [], color="C2", lw=0.8, label="Fx")
    (l_fy,) = ax[1].plot([], [], color="C3", lw=0.8, label="Fy")
    (l_fz,) = ax[1].plot([], [], color="C4", lw=0.8, label="Fz")
    ax[1].set_ylabel("raw force [N]\n(includes friction bias)")
    ax[1].legend(loc="upper left", fontsize=7, ncol=2)
    (l_s,) = ax[2].plot([], [], color="C0", lw=2, label="travel [mm]")
    ax[2].axhline(config["runup_mm"], color="g", ls="--", lw=0.8, label=f"detection armed after {config['runup_mm']:.0f} mm")
    ax[2].set_ylabel("travel [mm]")
    ax[2].set_xlabel("time [s]")
    ax2 = ax[2].twinx()
    (l_lead_mm,) = ax2.plot([], [], color="C1", lw=1, label="lead [mm]")
    ax2.set_ylabel("commanded - measured [mm]")
    ax[2].legend(loc="upper left", fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    header = fig.suptitle("waiting for the robot...", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    def drain():
        try:
            while True:
                message = data_queue.get_nowait()
                if message[0] == "s":
                    rows.append(message[1:])
                    t, phase = message[1], message[2]
                    if phase == 1 and state["armed_t"] is None and not np.isnan(message[4]):
                        state["armed_t"] = t
                    if phase == 2 and state["stop_t"] is None:
                        state["stop_t"] = t
                else:
                    state["end"] = message[1]
        except queue_module.Empty:
            pass

    def frame(_):
        drain()
        if not rows:
            return
        d = np.array(rows, float)
        t = d[:, 0]
        for line, col in ((l_dev, 3), (l_lead, 4), (l_raw, 5), (l_fx, 7), (l_fy, 8), (l_fz, 9), (l_s, 2)):
            line.set_data(t, d[:, col])
        l_lead_mm.set_data(t, d[:, 6])
        for a in (*ax, ax2):
            a.relim()
            a.autoscale_view()
        data = np.concatenate([d[:, 3][~np.isnan(d[:, 3])], d[:, 4][~np.isnan(d[:, 4])], [stop * 1.4, -stop * 1.4]])
        ax[0].set_ylim(min(data.min(), -stop * 1.4) * 1.1, max(data.max(), stop * 1.4) * 1.1)
        ax[0].set_xlim(0, max(t[-1], 5.0))
        for key, colour, style in (("armed_t", "g", "--"), ("stop_t", "r", ":")):
            if state[key] is not None and not getattr(frame, key, False):
                for a in ax:
                    a.axvline(state[key], color=colour, ls=style, lw=1.2)
                setattr(frame, key, True)
        last = rows[-1]
        phase = int(last[1])
        dev, lead = last[3], last[4]
        armed = not np.isnan(dev)
        text = f"{PHASES[phase]}   travel {last[2]:5.1f} mm"
        if armed and phase in (1, 2):
            text += f"   deviation {dev:+.2f} N   lead force {lead:+.2f} N   (stop at +-{stop} N)"
        colour = "tab:red" if phase >= 2 else ("tab:green" if armed else "tab:orange")
        if state["end"] is not None:
            text = f"{state['end']['stop_reason']}   (max travel {state['end']['max_travel_mm']:.1f} mm) - close window to exit"
            colour = "tab:red"
            if config.get("auto_close_s") and state["end_clock"] is None:
                state["end_clock"] = fig.canvas.new_timer(interval=int(config["auto_close_s"] * 1000))
                state["end_clock"].single_shot = True
                state["end_clock"].add_callback(plt.close, fig)
                state["end_clock"].start()
        header.set_text(text)
        header.set_color(colour)

    if config.get("headless_png"):  # test hook: no window, render when the run ends
        while state["end"] is None:
            frame(None)
            time.sleep(0.05)
        frame(None)
        fig.savefig(config["headless_png"], dpi=110)
        return
    fig.anim = FuncAnimation(fig, frame, interval=80, cache_frame_data=False)
    plt.show()
