"""The greeter with stand-in people (playground/greeter.py)."""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "playground"))
from policies import PolicyRegistry  # noqa: E402
from sim import SimCore  # noqa: E402


@pytest.fixture(scope="module")
def core():
    policies = PolicyRegistry(ROOT / "playground" / "policies_v15.json")
    if not policies.specs:
        pytest.skip("the trained models are not here")
    return SimCore(policies, seed=3, firm_floor=True)


def greet(core, name, x, y, seconds, leave=False):
    said, near = [], math.inf
    core.log = lambda m, *_: said.append(str(m))
    for n in list(core.people):
        core.place_person(n, remove=True)
    core.reset_robot(0.0, 0.0, 0.0)
    core.place_person(name, x, y)
    core.greet_people()
    b = core.behavior
    for _ in range(int(seconds * 50)):
        core.step()
        assert not core.fallen
        rx, ry, _yaw = core.robot_xy_yaw()
        near = min(near, math.hypot(x - rx, y - ry) - 0.12)
        if leave and b.state == "approach":
            core.place_person(name, remove=True)
        if b.count:
            break
    return b, [m for m in said if "says" in m], near, said


def test_walks_up_to_someone_it_knows(core):         # to the robot's right, where the walker used to freeze
    b, says, near, _ = greet(core, "Ada", 0.7, -1.9, 40)
    assert b.count == 1 and says == ['robot says: "Hello Ada!"']
    assert 0.4 < near < 0.65


def test_waves_at_a_stranger_from_where_it_stands(core):
    b, says, near, _ = greet(core, "stranger", 2.0, 0.5, 30)
    assert b.count == 1 and says == ['robot says: "Hello!"'] and near > 1.7


def test_gives_up_when_they_leave(core):
    b, says, _, log = greet(core, "Ben", 2.5, 0.0, 25, leave=True)
    assert b.count == 0 and not says and any("they have gone" in m for m in log)
    assert b.status == "running"
