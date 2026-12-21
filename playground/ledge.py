"""Keeps the robot from walking off an edge (a table), while small steps down stay allowed.

Works from the head's 8x8 distance sensor only (simulated here by 64 rays; the real one needs its driver, MicroSocCat#23).
Facing forward it sees the floor from about 45 cm ahead, never at the feet, so the floor already seen is remembered in a
grid. Before every step of a walk the grid is read along the way the robot is going:
- a drop of more than MAX_STEP: stop, whatever asked for the walk;
- a step of up to MAX_STEP (the stairs walker manages 8 mm): go on, with the stairs walker;
- floor never seen: stop too, once any edge has been seen since the last reset. Before that the robot assumes a room floor.

It cannot help against shoves, rolling off while getting up, or an edge close behind a robot that has not looked there."""

from __future__ import annotations

import math

import numpy as np

# sensor in the head_pitch body's frame at STAND (robot.yaml: right eye); facing forward, field of view and noise are assumptions
SENSOR = np.array([0.039, -0.0256, 0.005])
ZONES, FOV, RANGE = 8, math.radians(45), 2.0
NOISE = 0.02                        # standard deviation, share of the distance
CELL = 0.04
SENSOR_HEIGHT = 0.243
MAX_STEP = 0.012                    # m: a bigger drop between neighbouring stretches of floor is an edge
UP_BAND, DOWN_BAND = 0.03, 0.045    # m above / below the feet that one reading may show and still be floor (a few small steps, noise)
REACH, HALF_WIDTH = 0.17, 0.07      # trunk centre to the nearest allowed edge (feet 3 cm, stopping 6 cm, spare); half the path's width
LOOK_DOWN = 0.17                    # head pitch while careful (rad, the joint's limit)


class LedgeGuard:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.h: dict[tuple, list] = {}      # cell -> [height, times measured]; 0 times = filled in between
        self.drops: dict[tuple, int] = {}   # cell -> times no floor was found there
        self.careful = False                # an edge has been seen

    @staticmethod
    def cell(x, y):
        return round(x / CELL), round(y / CELL)

    # -- seeing ----------------------------------------------------------------------------------------
    def look(self, pos, mat, feet, cast):
        """One sensor frame. pos, mat: sensor pose in the world (x forward, z up); feet: (x, y, z) under the robot;
        cast(dirs) -> distances, inf = nothing in range, nan = the robot's own body."""
        a = (np.arange(ZONES) + 0.5) / ZONES * FOV - FOV / 2
        el, az = np.meshgrid(a, a, indexing="ij")                       # row 0 looks lowest
        d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1).reshape(-1, 3) @ mat.T
        r = cast(d)
        r = np.where(r > RANGE, np.inf, r * (1 + NOISE * self.rng.standard_normal(len(r))))
        d, r = d.reshape(ZONES, ZONES, 3), r.reshape(ZONES, ZONES)
        for c in range(ZONES):
            last = np.array(feet, float)
            for k in range(ZONES):
                v, dist = d[k, c], r[k, c]
                if math.isnan(dist) or v[2] > -0.05:
                    break
                p = pos + v * min(dist, RANGE)
                z = p[2] - feet[2]
                if not math.isinf(dist) and z > UP_BAND:              # something stands there: says nothing about the floor
                    break                                              # (it may stand beyond the edge)
                if math.isinf(dist) or z < -DOWN_BAND:                   # no floor where this ray meets the floor's height
                    t = (feet[2] - pos[2]) / v[2]
                    if t < RANGE:
                        q = pos + v * t
                        i = self.cell(q[0], q[1])
                        self.drops[i] = self.drops.get(i, 0) + 1
                        self.careful |= self.drops[i] >= 3
                    break
                self._fill(last, p)
                i = self.cell(p[0], p[1])
                h, n = self.h.get(i, (p[2], 0))
                n = min(n, 30)
                self.h[i] = [(h * n + p[2]) / (n + 1), n + 1]
                last = p

    def _fill(self, a, b):
        k = int(np.hypot(*(b - a)[:2]) / (CELL / 2))
        for t in np.linspace(0, 1, k + 1)[:-1]:
            p = a + t * (b - a)
            self.h.setdefault(self.cell(p[0], p[1]), [p[2], 0])

    # -- deciding --------------------------------------------------------------------------------------
    def _at(self, x, y):
        """-> (height or None if never seen, is it a drop)"""
        i = self.cell(x, y)
        h, n = self.h.get(i, (None, 0))
        if self.drops.get(i, 0) >= 2 and self.drops[i] * 2 > n:
            return None, True
        if h is None or n == 0:          # rays are further apart than cells: ask the neighbours
            near = [self.h[j] for j in ((i[0] + a, i[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1))
                    if j in self.h and self.drops.get(j, 0) * 2 <= self.h[j][1] + 1]
            seen = [q for q in near if q[1]]
            if seen:
                h = sum(q[0] * q[1] for q in seen) / sum(q[1] for q in seen)
            elif near:
                h = near[0][0]
        return h, False

    def check(self, x, y, yaw, vx, vy) -> str | None:
        """Going (vx, vy) in the robot's frame from (x, y): None = fine, "edge" or "unseen" = do not."""
        v = math.hypot(vx, vy)
        if v < 1e-3:
            return None
        a = yaw + math.atan2(vy, vx)
        fx, fy = math.cos(a), math.sin(a)
        out = None
        for side in (0.0, -HALF_WIDTH, HALF_WIDTH):
            for s in np.arange(0.06, REACH + 0.01, 0.02):
                h, drop = self._at(x + s * fx - side * fy, y + s * fy + side * fx)
                if drop:
                    return "edge"
                if h is None and self.careful:
                    out = "unseen"
        return out

    def step_ahead(self, x, y, yaw, vx, vy) -> str | None:
        """Change of floor height on the way: "edge" (down more than MAX_STEP), "step" (a small one, up or down) or None.
        One reading is off by about NOISE x the sensor's height (5 mm), so it compares averages of many."""
        if math.hypot(vx, vy) < 1e-3:
            return None
        a = yaw + math.atan2(vy, vx)
        fx, fy = math.cos(a), math.sin(a)
        rows = []                                          # (distance, readings, their mean height), every 4 cm ahead
        for s in np.arange(-0.12, REACH + 0.29, CELL):
            cells = {self.cell(x + s * fx - t * fy, y + s * fy + t * fx) for t in (-0.12, -0.08, -0.04, 0.0, 0.04, 0.08, 0.12)}
            got = [self.h[c] for c in cells if c in self.h and self.h[c][1]]
            n = sum(q[1] for q in got)
            if n:                                          # right behind a drop nothing can be seen: skip the gap
                rows.append((s, n, sum(q[0] * q[1] for q in got) / n))
        out = None
        for k in range(1, len(rows)):
            (na, a_), (nb, b_) = self._mean(rows[max(0, k - 3):k]), self._mean(rows[k:k + 3])
            if min(na, nb) < 6:
                continue
            err = NOISE * SENSOR_HEIGHT * math.sqrt(1 / na + 1 / nb)
            if b_ - a_ < -(MAX_STEP + 2 * err) and rows[k - 1][0] <= REACH + CELL:
                return "edge"
            if abs(b_ - a_) > 0.004 + 2 * err:
                out = "step"
        return out

    @staticmethod
    def _mean(rows):
        n = sum(r[1] for r in rows)
        return n, (sum(r[1] * r[2] for r in rows) / n if n else 0.0)
