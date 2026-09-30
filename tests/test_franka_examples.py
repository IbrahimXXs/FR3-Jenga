import py_compile
import sys
from pathlib import Path

import numpy as np
import pytest

FRANKA_DIR = Path(__file__).resolve().parents[1] / "franka"
sys.path.insert(0, str(FRANKA_DIR))

import franka_common as fc  # noqa: E402

MID = 0.5 * (fc.Q_MIN + fc.Q_MAX)


@pytest.mark.parametrize("script", sorted(FRANKA_DIR.glob("0*.py")), ids=lambda p: p.name)
def test_scripts_compile(script, tmp_path):
    py_compile.compile(str(script), cfile=str(tmp_path / "x.pyc"), doraise=True)


def test_joint_target_limits():
    target = MID.copy()
    target[6] += 0.1
    fc.check_joint_target(target, MID)
    target[6] = MID[6] + 0.5
    with pytest.raises(ValueError, match="refused"):
        fc.check_joint_target(target, MID)
    near_limit = fc.Q_MAX - 0.05
    with pytest.raises(ValueError, match="joint limit"):
        fc.check_joint_target(near_limit, near_limit - 0.01)


def test_cartesian_limit():
    fc.check_cartesian_delta([0.0, 0.0, 0.02])
    with pytest.raises(ValueError):
        fc.check_cartesian_delta(np.array([0.03, 0.03, 0.0]))


def test_confirm_requires_go(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "no")
    with pytest.raises(SystemExit):
        fc.confirm("plan")
    monkeypatch.setattr("builtins.input", lambda _: "go")
    fc.confirm("plan")
    fc.confirm("plan", assume_yes=True)
