#!/usr/bin/env python3
"""Walking to a soldering station on the other side of the divider, on the lab's tables with things lying about. Headless:

    uv run playground/eval_lab.py --steer none        # follow the planned way
    uv run playground/eval_lab.py --steer straight    # reweight commands by the straight-line distance to go (steer.py)
    uv run playground/eval_lab.py --steer way         # reweight commands by the length of the planned way to go

The tabletop's outline and the divider are given; everything else on it only the distance sensor finds. Where the station is comes
from a stand-in detector: a first guess 12 cm off, then sightings with 2 deg, 10 % and 20 % missed (assumed, not measured).
5 things per layout, 3 of them near the way it would take on an empty table, always with a way left.
Arrived: within 12 cm of the spot in front of the station. Touching: any contact with a station, the divider or a thing."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from policies import PolicyRegistry  # noqa: E402
from sim import OBJECT_KINDS, SimCore, WalkTo, makers_lab  # noqa: E402

THINGS = (("crate", "red"), ("big_box", "red"), ("big_box", "green"), ("cube", "green"), ("cube", "red"))
SPOT = 0.20                     # m from the station's centre to where the robot shall stand, on the side away from the divider


def layout(sim, rng):
    """-> start (x, y, yaw), station geom name, spot (x, y), things [(kind, colour, x, y)]"""
    stations = {g[1]: g[2] for g in makers_lab._items() if g[1].startswith("station")}
    fixed = np.array([[c[0] + a, c[1] + b] for c in stations.values() for a in (-0.05, 0, 0.05) for b in (-0.03, 0.03)])
    while True:
        side = rng.choice(["l", "r"])
        name = f"station_{side}{rng.integers(4)}"
        c, out = stations[name], 1 if side == "l" else -1
        spot = (c[0], c[1] + out * SPOT)
        start = (float(rng.uniform(-0.9, 0.9)), -out * 0.40, float(rng.uniform(-math.pi, math.pi)))
        way = sim.field(start, [spot], fixed, ()).way(spot)
        if way is None:
            continue
        things = []
        for i, (kind, color) in enumerate(THINGS):
            for _ in range(200):
                p = way[rng.integers(len(way))] + rng.normal(0, 0.10, 2) if i < 3 else rng.uniform((-2.4, -0.6), (2.4, 0.6))
                r = OBJECT_KINDS[kind]["half"]
                if (sim.lab_edge(*p) > r + 0.05 and math.dist(p, start[:2]) > 0.35 and math.dist(p, spot) > 0.30
                        and min(math.dist(p, t[2:]) for t in things + [(0, 0, 9, 9)]) > 0.25
                        and np.hypot(*(np.vstack([fixed, sim.lab_divider()]) - p).T).min() > r * 1.5 + 0.02):
                    things.append((kind, color, float(p[0]), float(p[1])))
                    break
        discs = [(x, y, OBJECT_KINDS[k]["half"] * 1.42) for k, _, x, y in things]
        if len(things) == len(THINGS) and sim.field(start, [spot], fixed, discs).way(spot) is not None:
            return start, name, spot, things


class Detector:
    """Stands in for a station detector on the head camera."""

    def __init__(self, sim, name, rng):
        self.sim, self.rng, self.geom = sim, rng, sim.model.geom(name).id
        self.at = sim.data.geom_xpos[self.geom].copy()
        a = rng.uniform(-math.pi, math.pi)
        self.guess, self.sure, self.seen = self.at[:2] + 0.12 * np.array([math.cos(a), math.sin(a)]), 0.12, 0

    def look(self):
        m, d = self.sim.model, self.sim.data
        cid, hit = m.camera("eye").id, np.zeros(1, np.int32)
        pos, R = d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3)
        v = self.at + [0, 0, 0.04] - pos
        dist, c = float(np.linalg.norm(v)), R.T @ v
        if c[2] > -0.05 or dist > 2.0 or abs(math.atan2(c[0], -c[2])) > 0.72 or abs(math.atan2(c[1], -c[2])) > 0.58 or self.rng.random() < 0.2:
            return
        mujoco.mj_ray(m, d, pos, v / dist, None, 1, m.body("head_pitch").id, hit)
        if hit[0] != self.geom:
            return
        r = math.hypot(v[0], v[1]) * (1 + 0.10 * self.rng.standard_normal())
        b = math.atan2(v[1], v[0]) + math.radians(2) * self.rng.standard_normal()
        s = 0.02 + 0.10 * r
        k = self.sure ** 2 / (self.sure ** 2 + s ** 2)
        self.guess = (1 - k) * self.guess + k * (pos[:2] + r * np.array([math.cos(b), math.sin(b)]))
        self.sure, self.seen = max(0.02, math.sqrt(1 - k) * self.sure), self.seen + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steer", choices=["none", "straight", "way"], default="way")
    ap.add_argument("--layouts", type=int, default=24)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--trace", type=Path, help="write the robot's states here (.npz), for a video")
    ap.add_argument("--vin", type=float, default=5.0, help="servo supply, V; the robot has a regulated 5 V (the walker was trained at 6.5-8.2)")
    a = ap.parse_args()
    s = SimCore(PolicyRegistry(HERE / "policies_v15.json"), seed=1, firm_floor=True, lab=True, vin=a.vin)
    s.auto_perceive = s.auto_getup = s.greet = False
    s.perception_mode = "eye"                    # no list of objects from the simulator
    m, d = s.model, s.data
    robot = m.body_rootid[m.geom_bodyid] == s.trunk
    rows, trace = [], []
    for k in range(a.first, a.first + a.layouts):
        rng = np.random.default_rng(500 + k)
        start, name, spot, things = layout(s, rng)
        s.clear_objects()
        s.reset_robot(start[0], start[1], math.degrees(start[2]))
        others = np.array([m.geom(i).name.startswith(("station", "bar")) for i in range(m.ngeom)])
        for kind, color, x, y in things:
            s.spawn(kind, x, y, color=color)
            others[m.geom(f"obj_{kind}_{color}").id] = True
        for _ in range(25):
            s.step()
        eye, out = Detector(s, name, rng), 1 if name[8] == "l" else -1
        s._start(WalkTo("walk_to", {"station": name}, lambda: (float(eye.guess[0]), float(eye.guess[1]) + out * SPOT), -out * math.pi / 2,
                        0.05, 0.2, timeout=80.0, steer=None if a.steer == "none" else a.steer))
        n = touched = stops = 0
        held, t0 = False, time.time()
        while s.behavior is not None and not s.fallen:
            if n % 12 == 0:
                eye.look()
            s.step()
            n += 1
            c = d.contact.geom[:d.ncon]
            touched += bool(((robot[c[:, 0]] & others[c[:, 1]]) | (robot[c[:, 1]] & others[c[:, 0]])).any())
            stops += s._blocked is not None and not held
            held = s._blocked is not None
            if a.trace and n % 5 == 0:
                trace.append(d.qpos.copy())
        x, y, _ = s.true_xy_yaw()
        b = s.last_behavior
        row = {"layout": k, "arrived": bool(math.dist((x, y), spot) < 0.12 and not s.fallen), "left_m": round(math.dist((x, y), spot), 2),
               "said": b.status, "why": b.message, "fell": s.fallen, "off_table": not s.on_table(), "touch_s": round(touched * 0.02, 1),
               "edge_stops": stops, "sightings": eye.seen, "time_s": round(n * 0.02, 1), "took_s": round(time.time() - t0, 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    if a.trace:
        np.savez_compressed(a.trace, qpos=np.array(trace))


if __name__ == "__main__":
    main()
