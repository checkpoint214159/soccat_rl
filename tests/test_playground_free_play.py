"""Free play (playground/llm/free_play.py) and copying a person do not run together, and play stays where the robot is."""
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "playground"), str(ROOT / "playground" / "llm")]
from free_play import interactions, options  # noqa: E402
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
    assert "look around" in options(st, [], st["play_home"])   # more to do than walk home
    assert list(options(st, [], [st["play_home"][0] + 3.0, st["play_home"][1]])) == ["walk back home"]
    core.stop()
    assert not core.free_play


def thing(kind, x, y):
    return {"id": f"{kind}_red", "kind": kind, "position": [x, y, 0], "relative_to_robot": {"distance_m": (x * x + y * y) ** 0.5}}


def test_mostly_people_and_toys():
    st = {"robot": {"position": [0, 0, 0], "posture": "stand"}, "person_looking_s": 5, "webcam": True, "person_seen_s_ago": 3,
          "objects": [thing("ball", 1, 0), thing("crate", 0.8, 0.5), thing("big_box", 1, 1), thing("cube", 6, 0)]}
    want = {"kick ball_red", "push crate_red", "wave at the person", "copy what the person does", "say hello to the person I saw"}
    assert set(interactions(st)) == want
    rng = random.Random(1)
    offered = [set(options(st, ["kick ball_red"], rng=rng)) for _ in range(400)]
    toys = sum(o == {"push crate_red"} for o in offered)
    people = sum(o == {w for w in want if "person" in w} for o in offered)
    assert 120 < toys < 200 and 120 < people < 200 and all("look around" in o for o in offered if not o & want)
    st.update(objects=[], person_looking_s=0, webcam=False, person_seen_s_ago=None)
    assert "look around" in options(st, [], rng=rng)            # nothing known: go and look


def test_copying_as_a_game_ends_by_itself(core):
    core.reset_robot(0.0, 0.0, 0.0)
    core.set_free_play(True)
    core.set_mimic(True, seconds=1.0)
    assert core.mimic_on and core.free_play
    for _ in range(60):
        core.step()
    assert not core.mimic_on and core.free_play
    core.set_mimic(True, seconds=30.0)
    core.walk_to(0.3, 0.0)                              # a command goes first
    assert not core.mimic_on
    core.set_mimic(True, seconds=30.0)
    core.stop()
    assert not core.mimic_on and not core.free_play


def test_greets_one_person_and_is_done(core):
    core.reset_robot(0.0, 0.0, 0.0)
    core.place_person("stranger", 1.8, 0.0)
    core.set_free_play(True)
    for _ in range(60):
        core.step()
    assert core.state()["person_seen_s_ago"] < 2
    core.greet_people(count=1)
    b = core.behavior
    for _ in range(50 * 60):
        core.step()
        if b.status != "running":
            break
    assert b.status == "done" and b.count == 1
    core.place_person("stranger", remove=True)
