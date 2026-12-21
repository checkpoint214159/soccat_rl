"""Copying a person: the robot stands still, and the copy model drives while it does."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "playground"))
from policies import PolicyRegistry  # noqa: E402
from sim import COPY_POLICY, SimCore  # noqa: E402

ARMS = [f"{s}_shoulder_{k}" for s in ("left", "right") for k in ("pitch", "roll")]


@pytest.fixture(scope="module")
def core():
    policies = PolicyRegistry(ROOT / "playground" / "policies_v15.json")
    if not policies.specs or COPY_POLICY not in policies.names():
        pytest.skip("the trained models are not here")
    c = SimCore(policies, seed=3, firm_floor=True)
    c.log = lambda *_: None
    return c


def test_copying_stands_still_with_the_copy_model(core):
    core.reset_robot(0.0, 0.0, 0.0)
    core.set_command(0.2, 0.0, 0.0, duration=10.0)
    for _ in range(50):
        core.step()
    core.set_mimic(True)
    assert core.behavior is None                       # the walk was cancelled
    with pytest.raises(RuntimeError, match="copying"):
        core.set_command(0.2, 0.0, 0.0, duration=2.0)
    with pytest.raises(RuntimeError, match="copying"):
        core.walk_to(1.0, 0.0)
    assert core.set_command(0.2, 0.0, 0.0, source="gui")["command"] == [0.0, 0.0, 0.0]
    for _ in range(50):                                # come to a stop
        core.step()
    x0, y0, _ = core.robot_xy_yaw()
    rng = np.random.default_rng(0)
    for k in range(300):                               # 6 s of a person waving their arms about
        if k % 25 == 0:
            core.set_upper_pose(dict(zip(ARMS, rng.uniform([-1.5, 0, -1.5, 0], [2, 1.4, 2, 1.4]).tolist())))
        core.step()
        assert not core.fallen
    assert core._driving.name == COPY_POLICY
    x1, y1, _ = core.robot_xy_yaw()
    assert math.hypot(x1 - x0, y1 - y0) < 0.06
    core.wave()                                        # gestures in place are still fine


def test_walking_again_after_copying(core):
    core.reset_robot(0.0, 0.0, 0.0)
    core.set_mimic(True)
    for _ in range(25):
        core.step()
    core.set_mimic(False)
    assert core.upper_goal == {}
    core.set_command(0.2, 0.0, 0.0, duration=3.0)
    for _ in range(150):
        core.step()
    assert core._driving is core.policy and core._driving.name != COPY_POLICY
    assert core.robot_xy_yaw()[0] > 0.25
