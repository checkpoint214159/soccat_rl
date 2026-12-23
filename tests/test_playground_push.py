"""Pushing props: lining up again steps back instead of turning round, steps are never too slow for the walker, and
small things go in front of one foot."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "playground"))
from policies import PolicyRegistry  # noqa: E402
from sim import MIN_SPEED, PushObject, SimCore  # noqa: E402


@pytest.fixture(scope="module")
def core():
    policies = PolicyRegistry(ROOT / "playground" / "policies_v15.json")
    if not policies.specs:
        pytest.skip("the trained models are not here")
    c = SimCore(policies, seed=4, firm_floor=True)
    c.log = lambda *_: None
    return c


def test_a_spot_just_behind_is_reached_backwards(core):
    core.reset_robot(0, 0, 0)
    core.clear_objects()
    oid = core.spawn("big_box", 0.5, 0)["id"]
    p = PushObject(core, oid, 0.3, 0.0)
    cmd, _ = p._goto(core, -0.15, 0.02, 0.0)
    assert cmd[0] < 0 and abs(cmd[2]) < 0.2                  # backwards, not turning round
    cmd, _ = p._goto(core, 0.05, 0.0, 0.0)                    # a short way: still fast enough to move
    assert math.hypot(cmd[0], cmd[1]) >= MIN_SPEED
    assert p._goto(core, 0.01, 0.0, 0.0)[0] is None


def test_small_things_go_in_front_of_a_foot(core):
    core.reset_robot(0, 0, 0)
    core.clear_objects()
    small, big = core.spawn("small_cube", 0.5, 0.1)["id"], core.spawn("crate", 0.5, -0.4)["id"]
    assert PushObject(core, big, None, 0.0).lane == 0.0
    p = PushObject(core, small, None, 0.0)
    p.command(core)
    assert abs(p.lane) == PushObject.FOOT_Y


def test_the_small_cube_moves(core):
    core.reset_robot(0, 0, 0)
    core.clear_objects()
    oid = core.spawn("small_cube", 0.4, 0.0)["id"]
    p0 = core.object_xy(oid).copy()
    core.push_object(oid, None)
    for _ in range(50 * 30):
        core.step()
    core.stop()
    assert np.linalg.norm(core.object_xy(oid) - p0) > 0.4    # was 0.1-0.2 m in 40 s, between the feet


def test_it_kicks_whatever_it_is_told_to(core):
    """No kind lookup: a screwdriver (not a playground prop the skills know) is kicked, and the foot reaches it."""
    core.reset_robot(0, 0, 0)
    core.clear_objects()
    oid = core.spawn("screwdriver", 0.5, 0.0)["id"]
    p0 = core.object_xy(oid).copy()
    assert core.object_half(oid, vertical=True) < 0.02 and core.object_half(oid) > 0.07   # its measured shape
    core.kick(oid)
    for _ in range(50 * 30):
        if core.behavior is None or core.behavior.status != "running":
            break
        core.step()
    assert np.linalg.norm(core.object_xy(oid) - p0) > 0.03
    assert not core.fallen
