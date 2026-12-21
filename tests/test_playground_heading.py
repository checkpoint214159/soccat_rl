"""Told to walk without turning, the robot keeps its heading (playground/sim.py _hold_heading)."""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "playground"))
from policies import PolicyRegistry  # noqa: E402
from sim import SimCore, wrap  # noqa: E402


@pytest.fixture(scope="module")
def core():
    policies = PolicyRegistry(ROOT / "playground" / "policies_v15.json")
    if "v15-unasked" not in policies.names():
        pytest.skip("the trained models are not here")
    c = SimCore(policies, seed=3, firm_floor=True)
    c.log = lambda *_: None
    c.ledge_guard = False
    return c


def run(core, seconds):
    for _ in range(int(seconds * 50)):
        core.step()
        assert not core.fallen


@pytest.mark.parametrize("mirrored", [False, True])
def test_walks_straight(core, mirrored):
    core.reset_robot(0.0, 0.0, 0.0)
    run(core, 1.5)
    core.policy.mirrored = mirrored
    yaw = core.robot_xy_yaw()[2]
    core.set_command(0.2, 0.0, 0.0, source="gui")
    run(core, 10)
    assert core.cmd.tolist() == pytest.approx([0.2, 0, 0])          # still reports what was asked
    x, y, now = core.robot_xy_yaw()
    assert abs(math.degrees(wrap(now - yaw))) < 5 and x > 1.5 and abs(y) < 0.2


def test_keeps_the_new_heading_after_a_turn(core):
    core.reset_robot(0.0, 0.0, 0.0)
    core.set_command(0.15, 0.0, 0.6, source="gui")
    run(core, 3)
    core.set_command(0.2, 0.0, 0.0, source="gui")
    run(core, 1)
    yaw = core.robot_xy_yaw()[2]
    assert math.degrees(yaw) > 45                                   # it did not steer back to before the turn
    run(core, 6)
    assert abs(math.degrees(wrap(core.robot_xy_yaw()[2] - yaw))) < 10


def test_turns_are_left_alone(core):
    core.reset_robot(0.0, 0.0, 0.0)
    core.set_command(0.1, 0.0, 0.5, source="gui")
    core.step()
    assert core._hold_heading(float(core.data.time)) is core.cmd
