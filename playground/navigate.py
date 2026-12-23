"""Getting somewhere without walking into things, and searching a room for something (PROTOTYPE).

The walking model knows nothing about obstacles, and does not have to: this layer decides where to go and hands the walker the
same (vx, vy, wz) it always gets. Three parts, all of them plain geometry that also runs on a small board:
- ObstacleMap: the head's 8x8 distance sensor, remembered in a 5 cm floor grid. It sees only 45 degrees and nothing right in
  front of the feet, so the remembering matters. What is seen through is cleared again, so things may move.
- Field: shortest ways over that grid that keep the robot's width from everything known. Floor never seen counts as free; the way is
  worked out anew twice a second and as soon as something turns up in it.
- SeenFloor: which floor a search has looked at, and from where most of the rest could be seen.

What stands lower than 3.5 cm is not an obstacle here (steps, cables, a 3 cm cube): the sensor cannot tell it from the floor
reliably while the head sways."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

CELL = 0.05
LOW, HIGH = 0.035, 0.35            # m above the floor: lower is floor or a small step, higher it walks under
SURE = 3                           # a cell counts from two hits on (each +2, seen through: -1)
KEEP_OFF, SHY = 0.13, 0.25         # m from the trunk's centre: never nearer than this; rather not nearer than this
EDGE_OFF = 0.19                    # m from the trunk's centre to an edge it knows of (the ledge guard stops at 0.17)
LOOK_AHEAD = 0.6                   # m: how far along the way it aims at most
FORGET_S = 120.0                   # what was not seen again for this long may be gone


class ObstacleMap:
    def __init__(self):
        self.cells: dict[tuple, list] = {}      # cell -> [count, highest hit above the floor, when last hit]

    def clear(self):
        self.cells.clear()

    @staticmethod
    def cell(x, y):
        return math.floor(x / CELL), math.floor(y / CELL)

    def look(self, pos, dirs, dist, floor, t, robot=None, reach=2.0):
        """One sensor frame: from pos along dirs (world), distances (inf = nothing in reach, nan = own body)."""
        dist = np.asarray(dist, float)
        ok = ~np.isnan(dist)
        dirs, dist = np.asarray(dirs)[ok], dist[ok]
        hit = dist <= reach
        end = np.where(hit, dist, reach)
        if self.cells:                           # seen through: nothing (that high) stands there any more
            s = np.arange(0.05, reach, CELL)
            p = pos + dirs[:, None, :] * s[None, :, None]
            free = (s[None, :] < end[:, None] - 1.5 * CELL) & (p[..., 2] > floor)
            q = p[free]
            through: dict[tuple, float] = {}
            for i, j, z in zip(np.floor(q[:, 0] / CELL).astype(int).tolist(), np.floor(q[:, 1] / CELL).astype(int).tolist(),
                               (q[:, 2] - floor).tolist()):
                if (i, j) in self.cells:
                    through[i, j] = min(z, through.get((i, j), math.inf))
            for c, z in through.items():
                if z < self.cells[c][1] + 0.002:
                    self.cells[c][0] -= 1
        p = pos + dirs[hit] * dist[hit][:, None]
        h = p[:, 2] - floor
        for (x, y, _), z in zip(p.tolist(), h.tolist()):
            if LOW < z < HIGH:
                c = self.cells.setdefault(self.cell(x, y), [0, z, t])
                c[0], c[1], c[2] = min(c[0] + 2, 12), max(c[1], z), t
        for c in [c for c, v in self.cells.items() if v[0] <= 0 or t - v[2] > FORGET_S]:
            del self.cells[c]
        if robot is not None:                    # where the robot stands, nothing else does
            self.remove(robot[0], robot[1], 0.07)

    def remove(self, x, y, r):
        for c in [c for c in self.cells if math.hypot((c[0] + 0.5) * CELL - x, (c[1] + 0.5) * CELL - y) < r]:
            del self.cells[c]

    def points(self, least=SURE, without=()) -> np.ndarray:
        """Centres of the occupied cells; without: discs (x, y, r) to leave out (the thing it wants to get to)."""
        p = np.array([[(i + 0.5) * CELL, (j + 0.5) * CELL] for (i, j), v in self.cells.items() if v[0] >= least]).reshape(-1, 2)
        for x, y, r in without:
            p = p[np.hypot(p[:, 0] - x, p[:, 1] - y) >= r]
        return p

    def ahead(self, x, y, yaw, reach=1.0) -> dict:
        """Distance from the robot's centre to the nearest obstacle ahead-left, ahead and ahead-right (None: nothing within reach)."""
        p = self.points() - [x, y]
        d, a = np.hypot(p[:, 0], p[:, 1]), np.arctan2(p[:, 1], p[:, 0]) - yaw
        a = (a + math.pi) % (2 * math.pi) - math.pi
        out = {}
        for name, lo, hi in (("left", 0.35, 1.05), ("centre", -0.35, 0.35), ("right", -1.05, -0.35)):
            m = (a >= lo) & (a < hi) & (d < reach)
            out[name] = round(float(d[m].min()), 2) if m.any() else None
        return out


class Field:
    """Ways from `start` over a window of floor that holds everything in `around`, past `points` and `discs` (x, y, radius).
    edge: f(x, y) -> how far inside the edge of a table that is; it keeps EDGE_OFF from that."""

    def __init__(self, start, around, points, discs=(), margin=1.5, edge=None):
        xy = np.vstack([np.asarray(around, float).reshape(-1, 2), np.asarray(start, float)[None, :2]])
        self.lo = np.floor((xy.min(0) - margin) / CELL) * CELL
        self.shape = tuple(np.ceil((xy.max(0) + margin - self.lo) / CELL).astype(int) + 1)
        gx, gy = np.meshgrid(*[self.lo[k] + (np.arange(self.shape[k]) + 0.5) * CELL for k in (0, 1)], indexing="ij")
        self.xy = np.stack([gx, gy], -1)
        occ = np.zeros(self.shape, bool)
        if len(points):
            i = np.floor((np.asarray(points) - self.lo) / CELL).astype(int)
            i = i[((i >= 0) & (i < self.shape)).all(1)]
            occ[i[:, 0], i[:, 1]] = True
        self.clear = ndimage.distance_transform_edt(~occ) * CELL if occ.any() else np.full(self.shape, 9.0)
        for x, y, r in discs:
            self.clear = np.minimum(self.clear, np.maximum(np.hypot(gx - x, gy - y) - r, 0.0))
        self.clear_things, self.edge = self.clear, None if edge is None else edge(gx, gy)
        if edge is not None:
            self.clear = np.clip(np.minimum(self.clear, self.edge - EDGE_OFF + KEEP_OFF), 0.0, None)
        self.start = np.asarray(start, float)[:2]
        self.cost, self.prev = self._solve()

    def index(self, p):
        return tuple(np.clip(np.floor((np.asarray(p)[:2] - self.lo) / CELL).astype(int), 0, np.array(self.shape) - 1))

    def _solve(self):
        n, m = self.shape
        c = self.clear
        ids = np.arange(n * m).reshape(n, m)
        dear = 1.0 + 4.0 * np.clip((SHY - c) / (SHY - KEEP_OFF), 0.0, 1.5)
        src, dst, w = [], [], []
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1), (-1, 0), (0, -1), (-1, -1), (-1, 1)):
            a = (slice(max(0, -di), n - max(0, di)), slice(max(0, -dj), m - max(0, dj)))
            b = (slice(max(0, di), n - max(0, -di)), slice(max(0, dj), m - max(0, -dj)))
            ok = (c[b] >= KEEP_OFF) | (c[b] > c[a] + 1e-6)          # too near already: only away from it
            src.append(ids[a][ok])
            dst.append(ids[b][ok])
            w.append((0.5 * (dear[a] + dear[b]) * math.hypot(di, dj) * CELL)[ok])
        g = csr_matrix((np.concatenate(w), (np.concatenate(src), np.concatenate(dst))), shape=(n * m, n * m))
        d, prev = dijkstra(g, indices=int(ids[self.index(self.start)]), return_predecessors=True)
        return d.reshape(n, m), prev

    def way(self, goal, stop=0.0, slack=0.12) -> np.ndarray | None:
        """Points (k, 2) from the start to within `stop` of the goal, or as near as it gets if that is within `slack` of it."""
        far = np.hypot(self.xy[..., 0] - goal[0], self.xy[..., 1] - goal[1])
        off = np.abs(far - stop) if stop else far
        near = np.isfinite(self.cost) & (off < CELL)
        if not near.any():
            near = np.isfinite(self.cost) & (off < slack)
            if not near.any():
                return None
            near &= off <= off[near].min() + 1e-6
        k = int(np.where(near, self.cost, np.inf).argmin())
        out = [k]
        while self.prev[out[-1]] >= 0:
            out.append(int(self.prev[out[-1]]))
        return np.vstack([self.start, self.xy.reshape(-1, 2)[out[::-1]][1:]])

    def open_line(self, a, b, keep=KEEP_OFF) -> bool:
        """Can it go straight from a to b? (Right at a it may be nearer to something, if it moves away from it.)"""
        a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
        n = max(2, int(np.hypot(*(b - a)) / (0.5 * CELL)) + 1)
        c = np.array([self.clear[self.index(a + t * (b - a))] for t in np.linspace(0, 1, n)])
        low = c < keep - 0.5 * CELL
        return not low[1:].any() or (low[0] and bool((np.diff(c)[low[1:]] >= -1e-6).all()))

    def aim(self, way) -> np.ndarray:
        """The furthest point of the way, up to LOOK_AHEAD along it, that it can go straight to."""
        best, gone = way[min(1, len(way) - 1)], 0.0
        for a, b in zip(way[:-1], way[1:]):
            gone += float(np.hypot(*(b - a)))
            if gone > LOOK_AHEAD:
                break
            if self.open_line(self.start, b):
                best = b
        return best


class SeenFloor:
    """The floor a search has looked at, `radius` m around where it began, in 10 cm cells."""

    STEP, REACH, HALF = 0.1, 1.8, math.radians(20)      # the camera sees wider than this, but only here the walls are known too
    SETTLE = 0.5                                        # s a view waits, until the sensor has told what stood in it

    def __init__(self, centre, radius):
        self.n = int(math.ceil(radius / self.STEP))
        self.lo = np.asarray(centre, float)[:2] - self.n * self.STEP
        g = (np.arange(2 * self.n) + 0.5) * self.STEP - self.n * self.STEP
        self.seen = np.hypot(*np.meshgrid(g, g, indexing="ij")) > radius      # outside: none of its business
        self.views: list = []                           # (when, from where, which way) not counted yet

    def _rays(self, points, at, bearings):
        """-> per ray the cells it sees, up to the first obstacle: index arrays (rays, steps, 2) and a mask."""
        wall = np.zeros_like(self.seen)
        if len(points):
            i = np.floor((points - self.lo) / self.STEP).astype(int)
            i = i[((i >= 0) & (i < 2 * self.n)).all(1)]
            wall[i[:, 0], i[:, 1]] = True
            # the sensor's rays are up to 18 cm apart at the far end: a wall must not look like a fence one can see through
            wall = ndimage.binary_closing(np.pad(wall, 2), np.ones((3, 3), bool))[2:-2, 2:-2]
        s = np.arange(0.0, self.REACH, 0.5 * self.STEP)
        p = np.asarray(at)[:2] + np.stack([np.cos(bearings), np.sin(bearings)], -1)[:, None, :] * s[None, :, None]
        i = np.floor((p - self.lo) / self.STEP).astype(int)
        ok = ((i >= 0) & (i < 2 * self.n)).all(-1)
        i = np.where(ok[..., None], i, 0)
        ok &= np.cumsum(wall[i[..., 0], i[..., 1]] & ok & (s > 0.15), axis=1) == 0
        return i, ok

    def mark(self, points, at, yaw):
        i, ok = self._rays(points, at, yaw + np.linspace(-self.HALF, self.HALF, 15))
        self.seen[i[ok][:, 0], i[ok][:, 1]] = True

    def look(self, now, points, at, yaw):
        """Remember this view, and mark the ones old enough: at first a wall is not in the map, and what is behind it is not seen."""
        self.views.append((now, tuple(at), yaw))
        while self.views and now - self.views[0][0] >= self.SETTLE:
            self.mark(points, *self.views.pop(0)[1:])

    def new_from(self, points, at, sectors=18) -> np.ndarray:
        """How much floor would be new (m2), looking from `at` in each of `sectors` directions."""
        k = 4
        b = np.arange(sectors * k) * 2 * math.pi / (sectors * k)
        i, ok = self._rays(points, at, b)
        out = np.zeros(sectors)
        for q in range(sectors):
            c = i[q * k:(q + 1) * k][ok[q * k:(q + 1) * k]]
            c = np.unique(c[~self.seen[c[:, 0], c[:, 1]]], axis=0)
            out[q] = len(c) * self.STEP ** 2
        return out

    def gain(self, points, at) -> float:
        """How much floor would be new (m2), looking all around from `at`."""
        i, ok = self._rays(points, at, np.arange(48) * 2 * math.pi / 48)
        new = np.zeros_like(self.seen)
        new[i[ok][:, 0], i[ok][:, 1]] = True
        return float((new & ~self.seen).sum()) * self.STEP ** 2
