"""Going around things and searching for something (playground/navigate.py, sim.py WalkTo and Find)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "playground"))
from navigate import KEEP_OFF, Field, ObstacleMap, SeenFloor  # noqa: E402
from policies import PolicyRegistry  # noqa: E402
from sim import SimCore, WalkTo  # noqa: E402
from steer import Steerer, filled, predict  # noqa: E402


def wall(x0, y0, x1, y1):
    n = int(math.dist((x0, y0), (x1, y1)) / 0.04) + 2
    return np.stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)], -1)


def test_way_goes_around_and_keeps_off():
    points = wall(1.0, -0.5, 1.0, 0.5)
    f = Field((0, 0), [(2, 0)], points)
    assert not f.open_line((0, 0), (2, 0))
    way = f.way((2, 0))
    assert math.dist(way[-1], (2, 0)) < 0.05
    assert min(np.hypot(*(points - p).T).min() for p in way) > KEEP_OFF - 0.05
    assert f.open_line((0, 0), f.aim(way))


def test_no_way_into_a_closed_box():
    box = np.vstack([wall(1, -1, 2, -1), wall(1, 1, 2, 1), wall(1, -1, 1, 1), wall(2, -1, 2, 1)])
    assert Field((0, 0), [(1.5, 0)], box).way((1.5, 0)) is None


def test_it_can_leave_from_right_beside_something():
    f = Field((0, 0), [(-1, 0)], wall(0.08, -0.5, 0.08, 0.5))
    assert f.way((-1, 0)) is not None and f.open_line((0, 0), (-1, 0))


def frame(pos, block=None):
    """A level sensor's rays from pos over a floor, with a block (x, height) across the way."""
    a = (np.arange(8) + 0.5) / 8 * math.radians(45) - math.radians(22.5)
    el, az = np.meshgrid(a, a, indexing="ij")
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1).reshape(-1, 3)
    r = np.where(d[:, 2] < 0, -pos[2] / np.minimum(d[:, 2], -1e-9), np.inf)
    if block:
        t = (block[0] - pos[0]) / d[:, 0]
        r = np.where((t > 0) & (pos[2] + t * d[:, 2] < block[1]) & (t < r), t, r)
    return d, r


def test_map_keeps_what_it_saw_and_forgets_what_has_gone():
    m, pos, rng = ObstacleMap(), np.array([0, 0, 0.24]), np.random.default_rng(0)
    for k in range(20):
        d, r = frame(pos)
        m.look(pos, d, r * (1 + 0.02 * rng.standard_normal(64)), 0.0, 0.1 * k)
    assert not len(m.points())                                   # a bare floor is no obstacle
    for k in range(5):
        d, r = frame(pos, (0.9, 0.16))
        m.look(pos, d, r, 0.0, 2 + 0.1 * k)
    assert abs(m.points()[:, 0].mean() - 0.9) < 0.05 and 0.8 < m.ahead(0, 0, 0.0)["centre"] < 1.0
    for k in range(20):
        d, r = frame(pos)
        m.look(pos, d, r, 0.0, 3 + 0.1 * k)
    assert not len(m.points())


def test_seen_floor_stops_at_a_wall():
    s, w = SeenFloor((0, 0), 1.5), wall(0.8, -1, 0.8, 1)
    before = s.gain(w, (0, 0))
    s.mark(w, (0, 0), 0.0)
    assert s.new_from(w, (0, 0))[0] < 0.02 < s.new_from(w, (0, 0))[9]      # ahead is done, behind is not
    assert s.gain(w, (0, 0)) < before and s.gain(w, (1.2, 0)) > 0.2       # behind the wall is not either

def test_seen_floor_waits_for_the_sensor_to_find_the_wall():
    f = SeenFloor((0, 0), 2.0)
    behind = tuple(np.floor((np.array([1.3, 0.0]) - f.lo) / f.STEP).astype(int))
    wall = np.array([(0.8, y) for y in np.arange(-0.6, 0.61, 0.05)])
    f.look(0.0, np.zeros((0, 2)), (0, 0), 0.0)                   # the first look: the map is still empty
    for t in np.arange(0.1, 1.0, 0.1):
        f.look(t, wall, (0, 0), 0.0)
    assert not f.seen[behind]


def test_reweighting_needs_the_length_of_the_way_not_the_crow_flies():
    """A long wall between robot and target: with the distance map the commands lead round its end, with the straight line into it."""
    points, start, goal = wall(-1.0, 0.0, 1.0, 0.0), (0.4, 0.4, 0.0), (0.4, -0.4)
    f = Field(start, [(-2, -1), (2, 1)], points, margin=0.1)
    limits = {"vx": (-0.15, 0.25), "vy": (-0.1, 0.1), "wz": (-0.85, 0.85)}
    ends = {}
    for name, togo in (("way", filled(Field(goal, [(-2, -1), (2, 1)], points, margin=0.1).cost)),
                       ("straight", np.hypot(f.xy[..., 0] - goal[0], f.xy[..., 1] - goal[1]))):
        s, pose, vel = Steerer(0), np.array(start), np.zeros(3)
        for _ in range(150):
            to = goal
            if name == "way":                                       # p is around what a path follower would do, as in sim.py
                g = Field(pose, [(-2, -1), (2, 1)], points, margin=0.1)
                to = goal if g.open_line(pose, goal) else g.aim(g.way(goal))
            b = math.atan2(to[1] - pose[1], to[0] - pose[0]) - pose[2]
            b = (b + math.pi) % (2 * math.pi) - math.pi
            u = s.command(pose, vel, np.array([0.15 * (abs(b) < 0.7), 0, np.clip(1.8 * b, -0.7, 0.7)]), limits, f, togo)
            pose, vel = predict(pose, vel, np.asarray(u)[None, None])[0, 0], np.array([u[0] * 0.95, u[1] * 0.5, u[2]])
        ends[name] = math.dist(pose[:2], goal)
    assert ends["way"] < 0.25 < 0.4 < ends["straight"]


def test_no_command_over_an_edge():
    f = Field((0, 0), [(1, 0)], [], margin=0.5, edge=lambda x, y: 0.2 - x)
    togo = np.hypot(f.xy[..., 0] - 1.0, f.xy[..., 1])                 # the target lures it over the edge at x = 0.2
    s, pose, vel = Steerer(0), np.zeros(3), np.zeros(3)
    limits = {"vx": (-0.15, 0.25), "vy": (-0.1, 0.1), "wz": (-0.85, 0.85)}
    for _ in range(60):
        u = s.command(pose, vel, np.array([0.2, 0, 0]), limits, f, togo, f.edge)
        u = np.zeros(3) if u is None else u
        pose, vel = predict(pose, vel, np.asarray(u)[None, None])[0, 0], np.asarray(u) * [0.95, 0.5, 0.95]
    assert pose[0] < 0.12


@pytest.fixture(scope="module")
def core():
    policies = PolicyRegistry(ROOT / "playground" / "policies_v15.json")
    if "v15-unasked" not in policies.names():
        pytest.skip("the trained models are not here")
    c = SimCore(policies, seed=3, firm_floor=True)
    c.auto_perceive = c.auto_getup = c.greet = False
    return c


@pytest.fixture
def room(core):
    if core.behavior is not None:
        core.stop()
    core.set_odometry(None)
    core.perception_mode = "truth"
    core.memory.clear()
    core.clear_objects()
    core.place_walls([])
    core.reset_robot(0.0, 0.0, 0.0)
    return core


def run(core, seconds, each=None):
    for k in range(int(seconds * 50)):
        if core.behavior is None:
            break
        if each:
            each(k)
        core.step()
        assert not core.fallen
    return core.last_behavior


def test_walks_around_a_crate_it_was_not_told_about(room):
    room.spawn("crate", 0.8, 0.0, color="red")
    room.perception_mode = "eye"                                # and has not looked: only the distance sensor knows
    room.walk_to(1.6, 0.0)
    assert run(room, 40).status == "done"
    assert np.allclose(room.data.xpos[room._slot("crate_red")["body"]][:2], [0.8, 0.0], atol=0.005)


def test_walks_straight_when_nothing_is_in_the_way(room):
    room.walk_to(1.0, 0.0)
    side = []
    run(room, 20, lambda k: side.append(abs(room.robot_xy_yaw()[1])))
    assert room.last_behavior.status == "done" and max(side) < 0.12


def test_gives_up_when_shut_in(room):
    room.place_walls([dict(x=x, y=y, yaw_deg=a, length=1.2) for x, y, a in ((0.6, 0, 90), (-0.6, 0, 90), (0, 0.6, 0), (0, -0.6, 0))])
    room.walk_to(1.5, 0.0)
    b = run(room, 60)
    assert b.status == "failed" and "no way" in b.message
    assert max(map(abs, room.robot_xy_yaw()[:2])) < 0.5


def test_somebody_steps_into_the_way(room):
    room.walk_to(1.8, 0.0)
    near = []

    def step_in(k):
        if k == 100:
            room.place_person("Ben", 1.1, 0.0)
        near.append(math.dist(room.robot_xy_yaw()[:2], (1.1, 0.0)) if k > 100 else 9)
    assert run(room, 50, step_in).status == "done"
    room.place_person("Ben", remove=True)
    assert min(near) > 0.12 + 0.07                               # the column's radius and the robot's half width


@pytest.mark.parametrize("ranging", ["depth", "floor"])
def test_finds_a_ball_behind_a_wall_with_its_own_eye(room, ranging):
    room.place_walls([dict(x=0.8, y=0.0, yaw_deg=90, length=1.2)])
    room.spawn("ball", 1.3, 0.0, color="red")
    room.perception_mode, room.eye_ranging = "eye", ranging
    try:
        room.perceive()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no offscreen rendering here: {e}")
    room.find(kind="ball", color="red", radius=2.0)
    b = run(room, 200, lambda k: room.perceive() if k % 12 == 0 else None)
    room.eye_ranging = "depth"
    assert b.status == "done" and b.params["found"] == "ball_red"
    assert math.dist(room.robot_xy_yaw()[:2], room.data.xpos[room._slot("ball_red")["body"]][:2]) < 0.28


def test_find_says_when_it_is_not_there(room):
    room.find(color="red", radius=1.0)
    b = run(room, 200)
    assert b.status == "failed" and "red" in b.message
    with pytest.raises(KeyError):
        room.find(kind="unicorn")


def test_plain_walk_is_still_there(room):
    room.spawn("crate", 0.6, 0.0, color="red")
    room.walk_to(1.0, 0.0, avoid=False)
    assert isinstance(room.behavior, WalkTo) and not room.behavior.avoid
    run(room, 6)
    assert room.data.xpos[room._slot("crate_red")["body"]][0] > 0.65     # pushed out of the way, as before


def test_drifting_sense_of_place(room):
    room.set_odometry(distance=0.9, turn=1.0, drift_deg_s=0.0)
    room.walk_to(0.9, 0.0)
    assert run(room, 30).status == "done"
    assert abs(room.robot_xy_yaw()[0] - 0.9) < 0.07 and abs(room.true_xy_yaw()[0] - 1.0) < 0.09
