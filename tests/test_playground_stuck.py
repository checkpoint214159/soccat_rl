"""Told to turn but sliding instead, the robot stands, lowers its arms and tries again (playground/sim.py _mind_stuck)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "playground"))
from policies import PolicyRegistry  # noqa: E402
from sim import SimCore, wrap  # noqa: E402


@pytest.fixture(scope="module")
def core(tmp_path_factory):
    policies = PolicyRegistry(ROOT / "playground" / "policies_v15.json")
    if "v15-unasked" not in policies.names():
        pytest.skip("the trained models are not here")
    import tempfile
    tempfile.tempdir = str(tmp_path_factory.mktemp("stuck"))
    c = SimCore(policies, seed=3, firm_floor=True)
    c.log = lambda *_: None
    yield c
    tempfile.tempdir = None


def turn(core, wz, seconds):
    core.set_command(0.0, 0.0, wz, duration=seconds)
    turned, last = 0.0, core.robot_xy_yaw()[2]
    for _ in range(int(seconds * 50)):
        core.step()
        yaw = core.robot_xy_yaw()[2]
        turned, last = turned + wrap(yaw - last), yaw
    return turned


def test_an_ordinary_turn_is_left_alone(core):
    for wz in (0.8, -0.4):
        core.reset_robot(0.0, 0.0, 0.0)
        assert abs(turn(core, wz, 8.0)) > 0.6 * abs(wz) * 8
    assert core.stuck_count == 0


def test_gets_out_of_it(core):
    core.reset_robot(0.0, 0.0, 0.0)
    core.set_upper_pose({"left_shoulder_pitch": 0.5, "left_shoulder_roll": 1.4, "right_shoulder_pitch": -1.2,
                         "right_shoulder_roll": 0.9}, hold=True)
    for _ in range(60):
        core.step()
    assert turn(core, -0.8, 12.0) < -math.radians(200)
    assert core.stuck_count >= 1 and not core.fallen
    import tempfile
    saved = np.load(next(Path(tempfile.gettempdir()).glob("soccat-stuck-*.npz")))
    assert len(saved["qpos"]) == core.model.nq and "1.4" in str(saved["arms"])
