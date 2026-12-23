"""Where on the tables is it? Without tags, from what stands and ends where it always does (PROTOTYPE).

The robot's own count of steps and turns drifts. This keeps a few hundred guesses of its pose, moves them all along with that
count, and prefers those that fit what it senses to the map of the place:
- the 8x8 distance sensor: where it finds table there must be table, where it finds none the table must have ended, and what it
  hits should be the divider or a station (or some thing the map does not know, so that counts for little);
- the camera: every station in view, by bearing and rough distance. They all look alike, so each sighting may be any of them.
It follows a robot whose start is roughly known; it does not find one that was put down anywhere (the place is symmetric)."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

GUESSES = 400
START = np.array([0.05, 0.05, math.radians(5)])      # how well the start is known (standard deviation: m, m, rad)
STEP_ERR, SLIDE_ERR, TURN_ERR = 0.15, 0.10, 0.06     # error of the counted steps: share of the way, sideways, share of the turn
EDGE_SOFT, HIT_SOFT, STRANGER = 0.04, 0.05, 0.7      # m, m; how likely a hit is something the map does not know (at 0.3 a box passed for a station)
MISSING = 0.5                                        # how likely a station that should be in plain view is not reported
BEARING, RANGE = math.radians(4), 0.15               # of a station sighting: rad, share of the distance
TRUST = 0.15                                         # rays of one frame err together: each counts only this much


class Localizer:
    def __init__(self, start, edge, things, stations, seed=0):
        """edge: f(x, y) -> m inside the table's edge; things: points on everything fixed that sticks up; stations: (k, 2)"""
        self.rng = np.random.default_rng(seed)
        self.p = np.asarray(start, float) + START * self.rng.standard_normal((GUESSES, 3))
        self.w = np.full(GUESSES, 1 / GUESSES)
        self.edge, self.tree, self.stations = edge, cKDTree(things), np.asarray(stations, float)
        self._mean()

    def _mean(self):
        x, y = self.w @ self.p[:, :2]
        self.pose = [float(x), float(y), math.atan2(self.w @ np.sin(self.p[:, 2]), self.w @ np.cos(self.p[:, 2]))]

    def moved(self, forward, left, turn):
        """The robot counts having gone this far, in its own frame, since the last call."""
        n, way = self.rng.standard_normal((GUESSES, 3)), math.hypot(forward, left)
        # called 50 times a second: errors that are to add up to a share of the way need the root of the step
        k = math.sqrt(max(way, 1e-9) * 0.1)
        f, s = forward + STEP_ERR * k * n[:, 0], left + SLIDE_ERR * k * n[:, 1]
        c, q = np.cos(self.p[:, 2]), np.sin(self.p[:, 2])
        self.p[:, 0] += c * f - q * s
        self.p[:, 1] += q * f + c * s
        self.p[:, 2] += turn + TURN_ERR * math.sqrt(abs(turn) * 0.5) * n[:, 2] + 0.0005 * n[:, 0]
        self._mean()

    def _weigh(self, log):
        w = self.w * np.exp(log - log.max())
        self.w = w / w.sum()
        if 1 / (self.w ** 2).sum() < GUESSES / 2:
            i = np.searchsorted(np.cumsum(self.w), (np.arange(GUESSES) + self.rng.random()) / GUESSES).clip(0, GUESSES - 1)
            self.p, self.w = self.p[i], np.full(GUESSES, 1 / GUESSES)
        self._mean()

    def _place(self, q):
        """Points in the robot's frame (k, 2) -> where each guess has them (guesses, k, 2)"""
        c, s = np.cos(self.p[:, 2])[:, None], np.sin(self.p[:, 2])[:, None]
        return np.stack([self.p[:, :1] + c * q[:, 0] - s * q[:, 1], self.p[:, 1:2] + s * q[:, 0] + c * q[:, 1]], -1)

    def distances(self, pos, dirs, dist, reach):
        """One frame of the distance sensor in the robot's frame, heights above the table; inf = nothing within reach."""
        ok = ~np.isnan(dist)
        dirs, dist, log = dirs[ok], dist[ok], np.zeros(GUESSES)
        end = pos + dirs * np.minimum(dist, reach)[:, None]
        down = dirs[:, 2] < -0.05
        cross = np.where(down, -pos[2] / np.where(down, dirs[:, 2], -1), np.inf)       # where it would meet the tabletop
        hit = np.isfinite(dist) & (end[:, 2] > 0.035)
        table = np.isfinite(dist) & (np.abs(end[:, 2]) < 0.03)
        gone = down & (cross < reach) & (dist > cross + 0.12)
        for which, sign, at in ((table, 1, end[:, :2]), (gone, -1, pos[:2] + dirs[:, :2] * np.where(np.isfinite(cross), cross, 0)[:, None])):
            if which.any():
                g = self._place(at[which])
                e = sign * self.edge(g[..., 0], g[..., 1])
                log += np.log(0.05 + 0.95 / (1 + np.exp(-e / (0.4 * EDGE_SOFT)))).sum(1)
        if hit.any():
            d = self.tree.query(self._place(end[hit, :2]))[0]
            log += np.log(STRANGER + (1 - STRANGER) * np.exp(-0.5 * (d / HIT_SOFT) ** 2)).sum(1)
        self._weigh(TRUST * log)

    def sightings(self, seen):
        """Stations in the camera's view: [(bearing, distance)] from the robot's centre."""
        log = np.zeros(GUESSES)
        dx, dy = self.stations[:, 0] - self.p[:, :1], self.stations[:, 1] - self.p[:, 1:2]
        r, b = np.hypot(dx, dy), np.arctan2(dy, dx) - self.p[:, 2:]
        found = np.zeros(r.shape, bool)
        for bearing, dist in seen:
            e = (b - bearing + math.pi) % (2 * math.pi) - math.pi
            fit = np.exp(-0.5 * ((e / BEARING) ** 2 + ((r - dist) / (RANGE * r + 0.02)) ** 2))
            log += np.log(0.05 + fit.max(1))
            found |= fit > 0.05
        # well inside the picture and not far, but not seen: a hint against being there (something may hide it, though)
        b = (b + math.pi) % (2 * math.pi) - math.pi
        log += math.log(MISSING) * ((np.abs(b) < 0.5) & (r > 0.25) & (r < 1.3) & ~found).sum(1)
        self._weigh(0.5 * log)
