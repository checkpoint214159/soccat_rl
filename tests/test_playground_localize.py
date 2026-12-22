"""Keeping track of the place on a table without tags (playground/localize.py)."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "playground"))
from localize import Localizer  # noqa: E402

STATIONS = np.array([[x, y] for x in (-0.75, -0.25, 0.25, 0.75) for y in (0.05, -0.19)])


def edge(x, y):
    return np.minimum(0.69 - np.abs(y), 3.0 - np.abs(x))


def frame(x, y, yaw):
    """The 8x8 distance sensor 24 cm above an empty table, in the robot's frame."""
    a = (np.arange(8) + 0.5) / 8 * math.radians(45) - math.radians(22.5)
    el, az = np.meshgrid(a - 0.17, a, indexing="ij")
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1).reshape(-1, 3)
    r = np.where(d[:, 2] < -0.02, -0.24 / np.minimum(d[:, 2], -1e-9), np.inf)
    q = d[:, :2] * np.where(np.isfinite(r), r, 0)[:, None]
    wx, wy = x + math.cos(yaw) * q[:, 0] - math.sin(yaw) * q[:, 1], y + math.sin(yaw) * q[:, 0] + math.cos(yaw) * q[:, 1]
    return np.array([0, 0, 0.24]), d, np.where((edge(wx, wy) > 0) & (r < 2.0), r, np.inf)


def walk(see):
    """2.4 m along the table and back while counting 10 % too little way and 3 % too much turn. -> how far off at the end (m)"""
    rng, true = np.random.default_rng(0), np.array([-1.2, 0.4, 0.0])
    loc = Localizer(true + [0.03, -0.04, 0.05], edge, STATIONS, STATIONS)
    for k in range(1700):
        v, w = (0.0, math.pi / 5) if 800 <= k < 1050 else (0.15, 0.0)
        true += [0.02 * v * math.cos(true[2]), 0.02 * v * math.sin(true[2]), 0.02 * w]
        loc.moved(0.9 * 0.02 * v, 0.0, 1.03 * 0.02 * w)
        if see and k % 5 == 0:
            pos, d, r = frame(*true)
            loc.distances(pos, d, r * (1 + 0.02 * rng.standard_normal(64)), 2.0)
        if see and k % 12 == 0:
            rel = STATIONS - true[:2]
            b = (np.arctan2(rel[:, 1], rel[:, 0]) - true[2] + math.pi) % (2 * math.pi) - math.pi
            loc.sightings([(b[i] + 0.03 * rng.standard_normal(), np.hypot(*rel[i]) * (1 + 0.1 * rng.standard_normal()))
                           for i in range(len(STATIONS)) if abs(b[i]) < 0.7 and np.hypot(*rel[i]) < 2.0])
    return math.dist(loc.pose[:2], true[:2])


def test_what_it_sees_corrects_the_drift():
    assert walk(see=True) < 0.08 < 0.12 < walk(see=False)
