"""Gentle guarded push along one direction, logging the estimated contact force.

Setup: hand-guide the tool (ROS free-drive demo, then Ctrl+C) so its tip is at least 20 mm in
front of the face of the block, and choose --direction as the unit vector from the tip into
the block in the ROBOT BASE frame (x forward, y left, z up; check with 00_check_connection.py).

Why the run-up: joint friction holds the arm still until the commanded pose leads enough,
and while it moves the force estimate carries a bias of a few N that flips sign with the
direction of motion (measured here: about -2.3 N moving up, +2.2 N moving down, with
nothing touching the tool). A gentle push is far smaller than that bias, so the script
measures the bias while moving in free space and then looks for deviations from it.

  1. holds still for 1 s (stationary offset and noise),
  2. creeps along the direction at --speed (Cartesian velocity, internal Cartesian impedance);
     the first --runup metres (default 25 mm) are a free-space calibration: the moving force level
     settles after breakaway and drifts with travel, so a line is fitted over the last 8 mm of it
     (also for the commanded-minus-measured pose lead) and extrapolated,
  3. after the run-up it stops as soon as the force estimate deviates from that line by
     --stop-force (the lead channel only with --lead-stop), or --max-travel is reached, or the tool leaves
     the push line, or the tool stops following the command,
  4. holds still for --dwell seconds at the stop position (the force keeps being logged),
  5. retracts to where it started,

and writes a CSV, a JSON summary and a plot to results/franka-push-<time>/. `--runup 0`
skips the moving calibration and uses the stationary offset (only useful for very slow pushes).

Force is `O_F_ext_hat_K`, an estimate from the joint torque sensors (the FR3 has no tool
force sensor). The commanded-minus-measured lead is a second, independent proxy: the impedance
controller is a spring, so extra lead means extra force beyond what friction needs.
"""

import argparse
import csv
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np
import pylibfranka as pf

from franka_common import LIMIT_MARGIN, confirm, describe_margins, joint_margins, make_parser, set_impedance

A_MAX = 0.02  # m/s^2 limit on commanded-velocity change
A_STOP = 0.2  # m/s^2 once a stop is triggered: cut the commanded pose's overshoot (the tool trails it by the friction lead)
BASELINE_S = 1.0
LATERAL_LIMIT = 0.005  # m off the push line before the script retracts
MAX_PUSH_TRAVEL = 0.10  # m, hard cap on --max-travel
JOINT_STOP_MARGIN = 0.05  # rad: retract when any joint gets this close to a limit
ABORT_FORCE = 10.0  # N away from the stationary force before detection is armed (friction alone reaches 5-6 N while moving)
ABORT_DEVIATION = 3.0  # N away from the moving baseline once armed (raised to twice --stop-force if that is larger)
RUNUP_WINDOW = 0.008  # m at the end of the run-up used to fit the moving force baseline (level and trend)
PHASES = ["baseline", "approach", "hold", "retract", "done"]


def load_reference(run: Path, direction, p0, bin_mm: float = 0.5):
    """Free-space reference from an earlier run: raw force along the push and lead versus travel.

    Returns (travel_mm grid, raw force, lead, max travel of the reference in mm). Raises ValueError if the
    run was made in another direction or from a different start pose.
    """
    data = np.genfromtxt(run / "push.csv", delimiter=",", names=True)
    summary = json.loads((run / "summary.json").read_text())
    if np.dot(summary["direction_base"], direction) < 0.999:
        raise ValueError("the reference run used a different push direction")
    gap = float(np.linalg.norm(np.array(summary["start_position_m"]) - p0))
    if gap > 0.003:
        raise ValueError(f"the tool starts {gap * 1000:.1f} mm away from the reference start (limit 3 mm): return to the same start pose")
    keep = data["phase"] == 1
    travel = data["s_m"][keep] * 1000
    force = -(data["Fx_N"][keep] * direction[0] + data["Fy_N"][keep] * direction[1] + data["Fz_N"][keep] * direction[2])
    lead = data["pose_error_mm"][keep]
    bins = np.floor(travel / bin_mm).astype(int)
    keep_bins = np.unique(bins[travel >= 0])
    grid = (keep_bins + 0.5) * bin_mm
    return (
        grid,
        np.array([force[bins == b].mean() for b in keep_bins]),
        np.array([lead[bins == b].mean() for b in keep_bins]),
        float(travel.max()),
    )


def save_results(out: Path, log: dict, summary: dict, stop_force: float) -> None:
    out.mkdir(parents=True, exist_ok=False)
    keys = list(log)
    with open(out / "push.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(keys)
        writer.writerows(zip(*[log[k] for k in keys]))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    t = np.array(log["t_s"])
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(9, 8))
    ax[0].plot(t, log["contact_force_N"], color="0.7", label="force estimate (stationary offset removed; includes friction)")
    ax[0].plot(t, log["dev_force_N"], label="deviation from free-space level (force estimate)")
    ax[0].plot(t, log["lead_force_N"], label="deviation, commanded-vs-measured lead x stiffness")
    ax[0].axhline(stop_force, color="r", ls="--", lw=0.8, label="stop threshold")
    ax[0].axhline(-stop_force, color="r", ls="--", lw=0.8)
    ax[0].set_ylabel("N along push")
    ax[0].legend(fontsize=7)
    ax[1].plot(t, np.array(log["s_m"]) * 1000)
    ax[1].set_ylabel("travel [mm]")
    ax[2].plot(t, log["pose_error_mm"])
    ax[2].set_ylabel("commanded - measured [mm]")
    ax[2].set_xlabel("time [s]")
    for a in ax:
        a.grid(alpha=0.3)
        phase = np.array(log["phase"])
        for name, colour in (("approach", "tab:green"), ("retract", "tab:orange")):
            idx = np.where(phase == PHASES.index(name))[0]
            if len(idx):
                a.axvspan(t[idx[0]], t[idx[-1]], color=colour, alpha=0.08)
    fig.tight_layout()
    fig.savefig(out / "push.png", dpi=130)


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--direction", type=float, nargs=3, default=[1.0, 0.0, 0.0], metavar=("DX", "DY", "DZ"), help="push direction in the base frame (normalised)")
    parser.add_argument("--speed", type=float, default=0.01, help="approach speed [m/s], max 0.01")
    parser.add_argument("--max-travel", type=float, default=0.08, help="max travel from the start pose [m], up to 0.10")
    parser.add_argument("--stop-force", type=float, default=1.0, help="stop when contact force above offset reaches this [N], max 5")
    parser.add_argument("--stiffness", type=float, default=3000.0, help="Cartesian translational stiffness of the internal controller [N/m], max 3000")
    parser.add_argument("--max-pose-error", type=float, default=6.0, help="retract if the commanded pose leads the measured pose by this much [mm]")
    parser.add_argument("--reference", type=Path, help="earlier free-space run (same start pose and direction) to subtract by travel; cancels the friction drift, sensitivity about 0.5 N")
    parser.add_argument("--runup", type=float, default=None, help="free-space distance [m] used to calibrate the moving force baseline before detection is armed (default 0.025, or 0.020 with --reference); 0 = use the stationary offset instead")
    parser.add_argument("--lead-stop", action="store_true", help="also stop on the commanded-vs-measured lead (off by default: stick-slip makes it twitchy; it is still logged and plotted)")
    parser.add_argument("--dwell", type=float, default=2.0, help="seconds to stay still at the stop position before retracting (0-30)")
    parser.add_argument("--no-live", action="store_true", help="do not open the live force window")
    parser.add_argument("--live-autoclose", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--live-png", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help="result directory (default results/franka-push-<time>)")
    parser.add_argument("--load-mass", type=float, help="tool mass [kg] to set before the run")
    parser.add_argument("--load-com", type=float, nargs=3, default=[0.0, 0.0, 0.05], metavar=("X", "Y", "Z"))
    args = parser.parse_args()

    direction = np.array(args.direction, float)
    if np.linalg.norm(direction) < 1e-9:
        parser.error("--direction must be non-zero")
    direction /= np.linalg.norm(direction)
    if not 0 < args.speed <= 0.01:
        parser.error("--speed must be in (0, 0.01] m/s")
    if not 0 < args.max_travel <= MAX_PUSH_TRAVEL:
        parser.error(f"--max-travel must be in (0, {MAX_PUSH_TRAVEL}] m")
    if not 0 <= args.dwell <= 30:
        parser.error("--dwell must be in [0, 30] s")
    if args.runup is None:
        args.runup = 0.020 if args.reference else 0.025
    if args.reference and args.runup == 0:
        parser.error("--reference needs a run-up (it calibrates the offset to the reference)")
    if not 0 <= args.runup < args.max_travel:
        parser.error("--runup must be in [0, max-travel)")
    if not 0 < args.max_pose_error <= 10:
        parser.error("--max-pose-error must be in (0, 10] mm")
    if not 100 <= args.stiffness <= 3000:
        parser.error("--stiffness must be in [100, 3000] N/m")
    if not 0 < args.stop_force <= 5.0:
        parser.error("--stop-force must be in (0, 5] N")
    out = args.output or Path("results") / time.strftime("franka-push-%Y%m%d-%H%M%S")
    if out.exists():
        parser.error(f"{out} already exists")

    robot = pf.Robot(args.ip, pf.RealtimeConfig.kIgnore)
    robot.automatic_error_recovery()
    if args.load_mass is not None:
        robot.set_load(args.load_mass, args.load_com, (np.eye(3) * 1e-4).flatten().tolist())
    set_impedance(robot, args.stiffness)
    robot.set_collision_behavior([10.0] * 7, [20.0] * 7, [8.0] * 6, [15.0] * 6)
    state0 = robot.read_once()
    p0 = np.array(state0.O_T_EE)[12:15]
    margins = joint_margins(state0.q)
    if margins.min() < LIMIT_MARGIN + 0.05:
        worst = int(np.argmin(margins))
        parser.error(
            f"joint {worst + 1} is {margins[worst]:+.3f} rad from its limit (need at least {LIMIT_MARGIN + 0.05:.2f}); "
            "the robot cannot follow a Cartesian motion there. Hand-guide the arm to a posture with all joints away from their limits, then retry."
        )
    ref = None
    if args.reference:
        try:
            ref = load_reference(args.reference, direction, p0)
        except (ValueError, OSError, KeyError) as exc:
            parser.error(f"--reference: {exc}")
        if args.max_travel * 1000 > ref[3] - 1.0:
            args.max_travel = (ref[3] - 1.0) / 1000
            print(f"max travel limited to {args.max_travel * 1000:.0f} mm, the extent of the reference run")
        if args.runup >= args.max_travel:
            parser.error("the reference run is too short for the requested run-up")
    confirm(
        f"Tool tip at {np.round(p0, 3)} m (base frame), {describe_margins(state0.q)}. Push direction {np.round(direction, 3)}, "
        f"speed {args.speed * 1000:.1f} mm/s, max travel {args.max_travel * 1000:.0f} mm, "
        f"stop at {args.stop_force} N away from the free-space level, then hold still {args.dwell:g} s and retract. Stiffness {args.stiffness:.0f} N/m.\n"
        + (
            f"Reference run {args.reference.name} is subtracted by travel; the first {args.runup * 1000:.0f} mm only calibrate the offset to it: "
            f"the block face must be at least {args.runup * 1000 + 6:.0f} mm ahead of the tip.\n"
            if args.reference
            else f"The first {args.runup * 1000:.0f} mm are a free-space calibration run (joint friction adds a force of a few N while moving): "
            f"the block face must be at least {args.runup * 1000 + 6:.0f} mm ahead of the tip.\n"
            if args.runup
            else "Stationary-offset mode: the tip should be a few mm from the block face.\n"
        )
        + "Check: the tower is clear of the arm and nothing else can be hit along the line.",
        args.yes,
    )

    viewer, data_queue = None, None
    if not args.no_live:
        from franka_live import run_viewer

        ctx = multiprocessing.get_context("spawn")
        data_queue = ctx.Queue(maxsize=5000)
        config = {"stop_force": args.stop_force, "runup_mm": args.runup * 1000, "auto_close_s": args.live_autoclose, "headless_png": args.live_png}
        viewer = ctx.Process(target=run_viewer, args=(data_queue, config), daemon=True)
        viewer.start()
        time.sleep(0.5 if args.live_png else 2.5)  # let the window open before the control loop starts

    log = {k: [] for k in ["t_s", "phase", "s_m", "lateral_mm", "Fx_N", "Fy_N", "Fz_N", "contact_force_N", "dev_force_N", "lead_force_N", "pose_error_mm", "v_cmd_mm_s", "tau_ext_norm_Nm"]}
    base_samples, base_force, recent, recent_lead = [], [], [], []
    mov_s, mov_f, mov_lead = [], [], []
    armed, sigma_lead = False, 0.1
    fit_f, fit_lead, level_f, level_lead = (0.0, 0.0), (0.0, 0.0), 0.0, 0.0  # (slope per mm, intercept)
    armed_s, peak_lead, trigger_s = None, 0.0, None
    force_ref = np.zeros(3)
    offset, sigma = 0.0, 0.05
    phase, v_cmd, t, t_phase = 0, 0.0, 0.0, 0.0
    stop_reason, s_max, peak, error = "", 0.0, 0.0, None
    last_print, last_send, step_count = -1.0, -1.0, 0

    control = robot.start_cartesian_velocity_control(pf.ControllerMode.CartesianImpedance)
    try:
        while True:
            state, period = control.readOnce()
            dt = period.to_sec()
            t, t_phase = t + dt, t_phase + dt
            pos = np.array(state.O_T_EE)[12:15]
            force = np.array(state.O_F_ext_hat_K[:3])
            s = float(np.dot(pos - p0, direction))
            lateral = float(np.linalg.norm((pos - p0) - s * direction))
            raw = float(-np.dot(force, direction))  # force the block exerts against the push
            pose_err = float(np.dot(np.array(state.O_T_EE_d)[12:15] - pos, direction)) * 1000
            s_max = max(s_max, s)
            joint_margin = float(joint_margins(state.q).min())

            if phase == 0:
                base_samples.append(raw)
                base_force.append(force)
                v_target = 0.0
                if t_phase >= BASELINE_S:
                    offset, sigma = float(np.mean(base_samples)), max(float(np.std(base_samples)), 0.05)
                    force_ref = np.mean(base_force, axis=0)
                    phase, t_phase = 1, 0.0
                    armed = args.runup == 0
            contact = raw - offset
            if ref is not None:  # signal minus the reference run at the same travel
                measured_f = raw - float(np.interp(s * 1000, ref[0], ref[1]))
                measured_lead = pose_err - float(np.interp(s * 1000, ref[0], ref[2]))
            else:
                measured_f, measured_lead = contact, pose_err
            if phase == 1 and not armed:
                if s >= args.runup - RUNUP_WINDOW:
                    mov_s.append(s * 1000)
                    mov_f.append(measured_f)
                    mov_lead.append(measured_lead)
                if s >= args.runup and len(mov_f) > 50:
                    # the moving force level drifts with travel (and is still settling after breakaway): fit a line
                    deg = 0 if ref else 1  # with a reference only a constant offset to it remains
                    fit_f, fit_lead = np.polyfit(mov_s, mov_f, deg), np.polyfit(mov_s, mov_lead, deg)
                    level_f, level_lead = float(np.polyval(fit_f, s * 1000)), float(np.polyval(fit_lead, s * 1000))
                    sigma = max(float(np.std(np.array(mov_f) - np.polyval(fit_f, mov_s))), 0.05)
                    sigma_lead = max(float(np.std(np.array(mov_lead) - np.polyval(fit_lead, mov_s))) * args.stiffness / 1000, 0.1)
                    armed, armed_s = True, s
                    recent, recent_lead = [], []
            dev_f = measured_f - float(np.polyval(fit_f, s * 1000)) if armed else 0.0
            lead_force = (measured_lead - float(np.polyval(fit_lead, s * 1000))) * args.stiffness / 1000 if armed else 0.0
            recent = (recent + [dev_f])[-10:]
            recent_lead = (recent_lead + [lead_force])[-10:]
            if armed and phase == 1:
                peak = max(peak, abs(float(np.mean(recent))))
                peak_lead = max(peak_lead, abs(float(np.mean(recent_lead))))

            if phase == 1:
                v_target = args.speed
                reason = ""
                if armed and abs(np.mean(recent)) >= args.stop_force:
                    reason = "stop-force reached (force estimate)"
                elif armed and args.lead_stop and abs(np.mean(recent_lead)) >= args.stop_force:
                    reason = "stop-force reached (commanded-vs-measured lead)"
                elif not armed and np.linalg.norm(force - force_ref) > ABORT_FORCE:
                    reason = "force abort"
                elif armed and abs(dev_f) > max(ABORT_DEVIATION, 2 * args.stop_force):
                    reason = "force abort"
                elif s >= args.max_travel:
                    reason = "max travel reached without reaching the stop force"
                elif pose_err > args.max_pose_error:
                    reason = "tool not following the commanded motion (blocked, stuck or at a joint limit)"
                elif joint_margin < JOINT_STOP_MARGIN:
                    reason = "approaching a joint limit"
                elif lateral > LATERAL_LIMIT:
                    reason = "left the push line"
                elif t_phase > 2 * args.max_travel / args.speed + 5:
                    reason = "timeout"
                if reason:
                    stop_reason, phase, t_phase, trigger_s = reason, 2, 0.0, s
            if phase == 2:  # hold still at the stop position
                v_target = 0.0
                if t_phase >= args.dwell and abs(v_cmd) < 1e-4:
                    phase, t_phase = 3, 0.0
            if phase == 3:  # retract to the start
                v_target = 0.0 if s < 0.0005 else -max(min(0.01, 2.0 * s), 0.002)
                if s < 0.0005 and abs(v_cmd) < 1e-4:
                    phase = 4
            if phase == 4:
                v_target = 0.0

            if t - last_print >= 0.25:
                last_print = t
                print(f"t={t:5.2f}s {PHASES[phase]:<8} travel={s * 1000:+7.2f} mm  lead={pose_err:+6.2f} mm  contact={contact:+6.2f} N  deviation={dev_f:+6.2f} N  lead-force={lead_force:+6.2f} N" + ("" if armed else "  (calibrating)"), flush=True)

            if data_queue is not None and t - last_send >= 0.01:
                last_send = t
                shown = armed and phase in (1, 2)
                try:
                    data_queue.put_nowait(("s", t, phase, s * 1000, dev_f if shown else float("nan"), lead_force if shown else float("nan"), contact, pose_err, *force))
                except Exception:  # queue full or viewer closed: never block the control loop
                    pass

            step = (A_STOP if phase >= 2 else A_MAX) * max(dt, 1e-4)
            v_cmd += float(np.clip(v_target - v_cmd, -step, step))
            for key, value in zip(log, [t, phase, s, lateral * 1000, *force, contact, dev_f, lead_force, pose_err, v_cmd * 1000, float(np.linalg.norm(state.tau_ext_hat_filtered))]):
                log[key].append(value)

            command = pf.CartesianVelocities((v_cmd * direction).tolist() + [0.0, 0.0, 0.0])
            command.motion_finished = phase == 4
            control.writeOnce(command)
            if command.motion_finished:
                break
    except pf.ControlException as exc:
        error = str(exc)
        stop_reason = f"libfranka error: {exc}"

    hint = None
    if "not following" in stop_reason and s_max < 0.0005:
        hint = (
            "The tool did not move: joint friction holds it until the commanded pose leads far enough. "
            "Test in free space (tool well away from the tower) with --stiffness 3000 --speed 0.01 --max-pose-error 6 "
            "to see where it breaks free before trying near the tower."
        )
    summary = {
        "hint": hint,
        "direction_base": direction.tolist(),
        "start_position_m": p0.tolist(),
        "speed_m_s": args.speed,
        "stop_force_N": args.stop_force,
        "dwell_s": args.dwell,
        "stop_reason": stop_reason,
        "force_offset_N": offset,
        "force_noise_sigma_N": sigma,
        "peak_deviation_before_stop_N": peak,
        "max_travel_mm": s_max * 1000,
        "libfranka_error": error,
    }
    s_arr = np.array(log["s_m"])
    summary.update(
        moving_baseline_armed=armed,
        free_space_force_level_N=level_f if armed else None,
        free_space_force_trend_N_per_mm=float(fit_f[0]) if armed and not ref else None,
        reference_run=str(args.reference) if args.reference else None,
        free_space_lead_mm=level_lead if armed else None,
        armed_at_travel_mm=armed_s * 1000 if armed_s else None,
        peak_lead_force_N=peak_lead,
    )
    summary.update(
        detected_force_estimate=stop_reason.startswith("stop-force reached (force estimate)"),
        detected_lead=stop_reason.startswith("stop-force reached (commanded") if args.lead_stop else None,
        detection_travel_mm=trigger_s * 1000 if trigger_s is not None and stop_reason.startswith("stop-force") else None,
        noise_sigma_about_trend_N=sigma,
    )
    save_results(out, log, summary, args.stop_force)
    print(json.dumps(summary, indent=2))
    print("saved to", out)
    if viewer is not None:
        data_queue.put(("end", {"stop_reason": stop_reason or "finished", "max_travel_mm": s_max * 1000}))
        print("Live window stays open: close it to exit.")
        viewer.join()
    if error:
        print("The robot stopped with an error; run automatic_error_recovery (any script does this at start) before continuing.")


if __name__ == "__main__":
    main()
