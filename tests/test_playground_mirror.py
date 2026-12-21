"""The walker is run as its own mirror image on the side it is bad at (playground/sim.py _pick_side)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "playground"))
from policies import SPEC, PolicyRegistry  # noqa: E402
from sim import SimCore  # noqa: E402


@pytest.fixture(scope="module")
def core():
    policies = PolicyRegistry(ROOT / "playground" / "policies_v15.json")
    if "v15-unasked" not in policies.names():
        pytest.skip("the trained models are not here")
    c = SimCore(policies, seed=3, firm_floor=True)
    c.log = lambda *_: None
    c.ledge_guard = False
    return c


def ready(core):
    core.reset_robot(0.0, 0.0, 0.0)
    core.set_upper_pose(None)
    for _ in range(75):
        core.step()


def test_same_tables_as_training(core):
    from mjlab_microduck.tasks.symmetry import joint_mirror, obs_mirror
    order, sign, joints, joint_sign = core._mirror
    jp, js = joint_mirror(core.model, list(SPEC.joint_names))
    op, os_ = obs_mirror(len(jp), jp, js, SPEC.command)
    assert joints.tolist() == jp and joint_sign.tolist() == js
    assert order.tolist() == op and sign.tolist() == os_
    assert np.allclose(core.default_policy[joints] * joint_sign, core.default_policy, atol=1e-3)


@pytest.mark.parametrize("arm", ["left", "right"])
def test_waving_does_not_slide(core, arm):
    ready(core)
    x0, y0, _ = core.robot_xy_yaw()
    core.wave(arm)
    for _ in range(300):
        core.step()
    x, y, _ = core.robot_xy_yaw()
    assert core.policy.mirrored == (arm == "right")
    assert math.hypot(x - x0, y - y0) < 0.015


@pytest.mark.parametrize("vy", [0.1, -0.1])
def test_sidesteps_both_ways(core, vy):
    ready(core)
    core.set_command(0.0, vy, 0.0, duration=6.0)
    for _ in range(300):
        core.step()
        assert not core.fallen
    assert core.robot_xy_yaw()[1] * np.sign(vy) > 0.15


@pytest.mark.parametrize("deg", [40, -40])
def test_walks_with_its_head_turned_either_way(core, deg):
    ready(core)
    core.look(deg, 0, 1e9)
    for _ in range(40):
        core.step()
    core.set_command(0.18, 0.0, 0.0, duration=5.0)
    for _ in range(245):
        core.step()
        assert not core.fallen
    x, y, _ = core.robot_xy_yaw()
    assert math.hypot(x, y) > 0.6
    assert math.degrees(core.data.qpos[core.qadr[10]]) == pytest.approx(deg, abs=8)
