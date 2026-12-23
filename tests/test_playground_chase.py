"""Chasing a ball (the big one too) from the LLM's command language down to the simulator, and the one-command launcher."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "playground"), str(ROOT / "playground" / "llm")]
import start  # noqa: E402
from planner import scene_grammar  # noqa: E402
from skills import ParseError, Step, check_plan, is_ball, parse, resolve_object  # noqa: E402


def plan(utterance, text, ids):
    return [str(s) for s in check_plan(utterance, parse(text, ids), ids)]


def test_big_balls_are_balls():
    assert is_ball("ball_red") and is_ball("big_ball_blue")
    assert not is_ball("cube_red") and not is_ball("big_box_green")


def test_the_ball_means_the_nearest_or_the_plain_one():
    assert resolve_object("ball", ["big_ball_blue", "cube_red"]) == "big_ball_blue"
    assert resolve_object("ball", ["ball_red", "ball_blue"]) == "ball_red"          # nearest first
    assert resolve_object("ball", ["big_ball_blue", "ball_red"]) == "ball_red"      # "ball" with both kinds: the plain one
    assert resolve_object("big_ball", ["ball_red", "big_ball_blue"]) == "big_ball_blue"


def test_chase_is_a_command():
    assert plan("chase it", "chase big_ball_blue", ["big_ball_blue"]) == ["chase big_ball_blue"]
    assert plan("chase a ball", "chase", []) == ["chase"]
    assert plan("chase the cube", "chase cube_red", ["cube_red"]) == ["chase cube_red"]     # anything can be chased


def test_chase_read_as_walking_up_or_one_kick_becomes_a_chase():
    ids = ["cube_red", "big_ball_red"]
    assert plan("chase the big ball in front of you", "go big_ball_red", ids) == ["chase big_ball_red"]
    assert plan("chase the ball", "kick big_ball_red\nkick big_ball_red\nstop", ids) == ["chase big_ball_red"]
    assert plan("chase the ball and then come back to me", "go big_ball_red\ncome", ids) == ["chase big_ball_red", "come"]
    assert plan("let's play football", "say I can't do that.", ids) == ["chase big_ball_red"]
    assert plan("stop chasing the ball", "stop", ids) == ["stop"]
    assert plan("walk to the ball", "go big_ball_red", ids) == ["go big_ball_red"]


def test_anything_can_be_kicked():
    assert plan("kick the big ball", "kick big_ball_red", ["big_ball_red"]) == ["kick big_ball_red"]
    assert plan("kick the screwdriver", "kick screwdriver_1", ["screwdriver_1"]) == ["kick screwdriver_1"]
    assert plan("kick the screwdriver", "go screwdriver_1", ["screwdriver_1"]) == ["kick screwdriver_1"]   # not a push
    assert plan("kick the crate", "push crate_red", ["crate_red"]) == ["kick crate_red"]
    assert plan("push the crate", "kick crate_red", ["crate_red"]) == ["push crate_red"]


def test_a_looping_model_walks_up_once():
    assert plan("go to the red cube", "go cube_red\n" * 8, ["cube_red"]) == ["go cube_red"]


def test_grammar_offers_chase():
    g = scene_grammar("Objects: big_ball_red 0.5 m ahead (+0 deg).", "chase it", ["big_ball_red"])
    assert '"chase" (" " name)?' in g and '"kick " name' in g and "chase |" in g     # any object it sees
    g = scene_grammar("Objects: none.", "chase a ball", [])
    assert 'chase  ::= "chase"' in g            # it can still look around for one


def test_launcher_options():
    p = start.parse(["--voice", "--camera", "--seed", "42", "--port", "9000"])
    assert p.listen and p.voice and p.camera == 0 and p.port == 9000 and p.run_args == ["--seed", "42", "--port", "9000"]
    with pytest.raises(SystemExit):
        start.parse(["--copy"])                              # copying needs the camera
    with pytest.raises(SystemExit):
        start.parse(["--camera", "--copy", "--free-play"])    # one mode at a time
    names = [n for n, _ in start.commands(start.parse(["--listen"]))]
    assert names == ["playground", "language model"]


def test_launcher_questions():
    answers = iter(["", "y", "y", "1", "n", ""])
    p = start.ask(inp=lambda _: next(answers), out=lambda *_: None)
    assert p.listen and p.voice and p.camera == 1 and not p.copy and not p.free_play


# ---- in the simulator ------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def core():
    from policies import PolicyRegistry
    from sim import SimCore
    policies = PolicyRegistry(ROOT / "playground" / "policies_v15.json")
    if not policies.specs or "v15-kick" not in policies.specs:
        pytest.skip("the trained models are not here")
    c = SimCore(policies, seed=2, firm_floor=True)
    c.log = lambda *_: None
    return c


def _run(core, seconds):
    for _ in range(int(seconds * 50)):
        if core.behavior is None or core.behavior.status != "running":
            return
        core.step()


def test_chase_takes_the_big_ball_in_front(core):
    core.reset_robot(0, 0, 0)
    core.clear_objects()
    big = core.spawn("big_ball", 0.6, 0.05)["id"]
    small = core.spawn("ball", -0.5, 0.6)["id"]
    p0 = {k: core.object_xy(k).copy() for k in (big, small)}
    core.chase_ball(1)
    _run(core, 40)
    assert np.linalg.norm(core.object_xy(big) - p0[big]) > 0.5
    assert np.linalg.norm(core.object_xy(small) - p0[small]) < 0.05
    assert not core.fallen
    with pytest.raises(KeyError):
        core.chase_ball(1, "cube_red")                       # not there
