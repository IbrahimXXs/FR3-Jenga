"""Shared helpers for the FR3 examples: connection settings, limits, confirmation."""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROBOT_IP = os.environ.get("FRANKA_IP", "172.16.0.2")

# FR3 joint limits [rad] from the Franka documentation.
Q_MIN = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159])
Q_MAX = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])
LIMIT_MARGIN = 0.10  # rad kept clear of every joint limit

# The examples refuse larger excursions; raise them deliberately if you need to.
MAX_JOINT_DELTA = 0.20  # rad
MAX_CARTESIAN_DELTA = 0.03  # m


def make_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--ip", default=ROBOT_IP, help="robot/FCI address (env FRANKA_IP, default %(default)s)")
    parser.add_argument("-y", "--yes", action="store_true", help="skip the confirmation prompt")
    return parser


def check_joint_target(q_target, q_start) -> None:
    """Raise ValueError if a joint target is large or near a joint limit."""
    q_target, q_start = np.asarray(q_target, float), np.asarray(q_start, float)
    if np.max(np.abs(q_target - q_start)) > MAX_JOINT_DELTA:
        raise ValueError(f"joint excursion above {MAX_JOINT_DELTA} rad refused")
    if np.any(q_target < Q_MIN + LIMIT_MARGIN) or np.any(q_target > Q_MAX - LIMIT_MARGIN):
        raise ValueError("target is within %.2f rad of a joint limit" % LIMIT_MARGIN)


def joint_margins(q) -> np.ndarray:
    """Distance [rad] to the nearest limit per joint; negative means outside the limit."""
    q = np.asarray(q, float)
    return np.minimum(q - Q_MIN, Q_MAX - q)


def describe_margins(q) -> str:
    margins = joint_margins(q)
    worst = int(np.argmin(margins))
    return f"smallest joint-limit margin: J{worst + 1} {margins[worst]:+.3f} rad"


def set_impedance(robot, translational: float = 2000.0, rotational: float = 200.0) -> None:
    """Set the internal controllers' stiffness explicitly (pylibfranka robot).

    These settings persist on the robot between sessions, so a leftover low value (for example from
    another program) makes it sit still while the commanded pose runs ahead, then jump. libfranka's
    own examples always set them before a motion. Limits: 3000 N/m and 300 Nm/rad (Cartesian).
    """
    robot.set_joint_impedance([3000.0, 3000.0, 3000.0, 2500.0, 2500.0, 2000.0, 2000.0])
    robot.set_cartesian_impedance([translational] * 3 + [rotational] * 3)


def check_cartesian_delta(delta) -> None:
    if np.linalg.norm(np.asarray(delta, float)) > MAX_CARTESIAN_DELTA:
        raise ValueError(f"Cartesian excursion above {MAX_CARTESIAN_DELTA} m refused")


def confirm(plan: str, assume_yes: bool = False) -> None:
    """Describe the motion and require the operator to type 'go' (keep a hand on the stop button)."""
    print("\n" + plan)
    print("Keep the external enabling device / user-stop button in reach.")
    if assume_yes:
        return
    if input("Type 'go' to move the robot: ").strip().lower() != "go":
        sys.exit("Aborted, robot not moved.")
