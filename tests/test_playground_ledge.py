"""The playground's edge guard (playground/ledge.py): edges stop the robot, small steps and sensor noise do not."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "playground"))
from ledge import LOOK_DOWN, SENSOR_HEIGHT, LedgeGuard  # noqa: E402


def walk(guard, floor, x0=-1.0, x1=0.0, pitch=0.0):
    """Look at a floor whose height is floor(x) while going from x0 to x1; -> [(x, what the guard says), ...]."""
    R, out = np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1.0, 0], [-math.sin(pitch), 0, math.cos(pitch)]]), []
    for x in np.arange(x0, x1, 0.02):
        feet = np.array([x, 0.0, floor(x)])
        pos = feet + [0.04, 0, SENSOR_HEIGHT]

        def cast(dirs):
            r = np.full(len(dirs), np.inf)
            for i, v in enumerate(dirs):
                for s in np.arange(0.2, 2.0, 0.004):
                    if pos[2] + s * v[2] <= floor(pos[0] + s * v[0]):
                        r[i] = s
                        break
            return r
        guard.look(pos, R, feet, cast)
        out.append((x, guard.check(x, 0.0, 0.0, 0.2, 0.0) or guard.step_ahead(x, 0.0, 0.0, 0.2, 0.0)))
    return out


@pytest.mark.parametrize("depth", [0.02, 0.03, 0.04, 0.05, 0.06, 0.1, 0.75])
def test_stops_before_an_edge(depth):
    said = walk(LedgeGuard(), lambda x: 0.0 if x < 0 else -depth)
    first = next(x for x, w in said if w == "edge")
    assert -0.45 < first < -0.12


@pytest.mark.parametrize("pitch", [0.0, LOOK_DOWN])
def test_small_step_down_is_allowed(pitch):
    for seed in range(5):
        said = [w for _, w in walk(LedgeGuard(seed), lambda x: 0.0 if x < 0 else -0.008, x1=0.3, pitch=pitch)]
        assert "edge" not in said
        assert pitch == 0.0 or "step" in said       # with the head level the readings are too few to be sure of 8 mm


def test_somebody_beyond_the_edge_is_no_floor():
    def scene(x):                                   # a table's edge at 0, a person 0.3 m further on
        return 0.0 if x < 0 else 1.0 if 0.3 < x < 0.5 else -0.75
    for pitch in (0.0, LOOK_DOWN):
        said = walk(LedgeGuard(), scene, pitch=pitch)
        assert next(x for x, w in said if w) < -0.12


def test_flat_floor_is_left_alone():
    for seed in range(5):
        assert {w for _, w in walk(LedgeGuard(seed), lambda x: 0.0, x1=0.5)} == {None}


def test_unseen_floor_counts_only_once_an_edge_was_seen():
    g = LedgeGuard()
    assert g.check(0, 0, 0, -0.1, 0) is None
    g.careful = True
    assert g.check(0, 0, 0, -0.1, 0) == "unseen"
