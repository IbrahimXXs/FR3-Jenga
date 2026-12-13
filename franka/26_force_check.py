"""Read-only check of the robot's external force estimate (no motion is commanded).

    python franka/26_force_check.py [--ip 172.16.0.2] [--n 200]

(2026-11-16, marker 17 at 17:12: every Fx..Mz sample of the probe was exactly 0.000 while the joints moved normally; earlier probes the same
day read 3-6 N.) A live estimate is never exactly zero: it carries noise and a model bias of a few tenths of a newton even with nothing touching
the arm. This prints O_F_ext_hat_K, tau_ext_hat_filtered, the measured joint torques and the load the controller assumes, over n readings,
and the wrench fr_jenga.dual.ext_wrench uses (the robot's, or solved from the joint torques when the robot's is exactly zero).
Found 2026-11-16 17:2x: O_F_ext_hat_K and K_F_ext_hat_K exactly zero, tau_ext_hat_filtered alive (a fault after the 16:49 reflex).
Exit 0: robot wrench alive; 2: robot wrench zero but computed from the joint torques; 3: both dead.
"""
import argparse
import sys

import numpy as np
import pylibfranka as pf

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "src"))
from fr_jenga.dual import ext_wrench  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ip", default="172.16.0.2")
ap.add_argument("--n", type=int, default=200)
args = ap.parse_args()

robot = pf.Robot(args.ip, pf.RealtimeConfig.kIgnore)
model = robot.load_model()
rows, used = [], []
for _ in range(args.n):
    s = robot.read_once()
    rows.append(np.r_[s.O_F_ext_hat_K, s.tau_ext_hat_filtered, s.tau_J])
    w, src = ext_wrench(s, model)
    Jz = np.array(model.zero_jacobian(s)).reshape(7, 6).T
    used.append(np.r_[w, src, np.linalg.lstsq(Jz.T, np.array(s.tau_ext_hat_filtered), rcond=None)[0]])
s = robot.read_once()
A = np.array(rows)
F, T, J = A[:, :6], A[:, 6:13], A[:, 13:20]
np.set_printoptions(precision=3, suppress=True)
print("robot mode:", s.robot_mode)
for name in ("m_ee", "m_load", "m_total", "F_x_Cload", "F_x_Ctotal", "F_T_EE", "EE_T_K"):
    if hasattr(s, name):
        print(f"{name}: {np.array(getattr(s, name))}")
for name in ("current_errors", "last_motion_errors"):
    if hasattr(s, name):
        print(f"{name}: {getattr(s, name)}")
print("O_F_ext_hat_K   mean", F.mean(0), " std", F.std(0), " max|.|", np.abs(F).max())
print("tau_ext_hat     mean", T.mean(0), " std", T.std(0), " max|.|", np.abs(T).max())
print("tau_J (measured) mean", J.mean(0))
U = np.array(used)
print("wrench used     mean", U[:, :6].mean(0), " std", U[:, :6].std(0), " source:", "computed from joint torques" if U[:, 6].any() else "robot")
print("from joint torq. mean", U[:, 7:13].mean(0), " (always computed: compare with O_F_ext_hat_K when the robot's is alive)")
robot_alive, joints_alive = np.abs(F).max() > 0.0, np.abs(T).max() > 0.0
if robot_alive:
    print("verdict: the robot's force estimate is alive")
elif joints_alive:
    print("verdict: the robot's hand wrench is exactly zero (fault); the joint torque estimate is alive, so the force is computed from it")
else:
    print("verdict: BOTH estimates exactly zero: restart the robot's control in Franka Desk before any push")
sys.exit(0 if robot_alive else 2 if joints_alive else 3)
