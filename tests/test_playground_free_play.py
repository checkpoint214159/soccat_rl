"""Free play (playground/llm/free_play.py) and copying a person do not run together, and play stays where the robot is."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "playground"), str(ROOT / "playground" / "llm")]
from free_play import options  # noqa: E402
from policies import PolicyRegistry  # noqa: E402
from sim import SimCore  # noqa: E402


@pytest.fixture(scope="module")
def core():
    policies = PolicyRegistry(ROOT / "playground" / "policies_v15.json")
    if not policies.specs:
        pytest.skip("the trained models are not here")
    c = SimCore(policies, seed=3, firm_floor=True)
    c.log = lambda *_: None
    return c


def test_the_last_mode_asked_for_wins(core):
    core.set_mimic(True)
    core.set_free_play(True)
    assert core.free_play and not core.mimic_on
    core.walk_to(0.5, 0.0)                              # not refused
    core.set_mimic(True)
    assert core.mimic_on and not core.free_play
    core.set_mimic(False)


def test_plays_where_it_is(core):
    core.reset_robot(3.0, -2.0, 0.0)
    core.set_free_play(True)
    st = core.state()
    assert st["play_home"] == pytest.approx([3.0, -2.0], abs=0.05)
    assert "wave" in options(st, [], st["play_home"])   # more to do than walk home
    far = [st["play_home"][0] + 2.0, st["play_home"][1]]
    assert list(options(st, [], far)) == ["walk back home"]
    core.stop()
    assert not core.free_play
