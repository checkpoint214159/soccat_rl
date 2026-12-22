#!/usr/bin/env python3
"""Walking to a soldering station on the other side of the divider, on the lab's tables with things lying about. Headless:

    uv run playground/eval_lab.py --steer none        # follow the planned way
    uv run playground/eval_lab.py --steer straight    # reweight commands by the straight-line distance to go (steer.py)
    uv run playground/eval_lab.py --steer way         # reweight commands by the length of the planned way to go

The tabletop, the divider and the stations are on a map; the things lying about only the distance sensor finds. --place: how it
knows where it is on that map: "exact"; "drift" = by counting steps and turns alone, which are up to 15 % and 4 % off; "map" = that,
corrected by what it sees (localize.py), with a stand-in for a station detector: 2 deg, 10 % of the distance, 20 % missed. The start
is known to about 5 cm and 5 deg. All these errors are assumed, not measured.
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


def sightings(sim, rng):
    """Stands in for a station detector on the head camera: [(bearing, distance)] from the robot's centre, not which one it is."""
    m, d, out, hit = sim.model, sim.data, [], np.zeros(1, np.int32)
    cid = m.camera("eye").id
    pos, R = d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3)
    x, y, yaw = sim.true_xy_yaw()
    for g in range(m.ngeom):
        if not m.geom(g).name.startswith("station"):
            continue
        at = d.geom_xpos[g]
        v = at + [0, 0, 0.04] - pos
        dist, c = float(np.linalg.norm(v)), R.T @ v
        if c[2] > -0.05 or dist > 2.0 or abs(math.atan2(c[0], -c[2])) > 0.72 or abs(math.atan2(c[1], -c[2])) > 0.58 or rng.random() < 0.2:
            continue
        mujoco.mj_ray(m, d, pos, v / dist, None, 1, m.body("head_pitch").id, hit)
        if hit[0] == g:
            b = math.atan2(at[1] - y, at[0] - x) - yaw + math.radians(2) * rng.standard_normal()
            out.append(((b + math.pi) % (2 * math.pi) - math.pi, math.hypot(at[0] - x, at[1] - y) * (1 + 0.10 * rng.standard_normal())))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steer", choices=["none", "straight", "way"], default="way")
    ap.add_argument("--layouts", type=int, default=24)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--place", choices=["exact", "drift", "map"], default="exact")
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
        out = 1 if name[8] == "l" else -1
        s.set_odometry(None)
        s.localizer = None
        if a.place != "exact":
            s.set_odometry(float(rng.uniform(0.85, 1.15)), float(rng.uniform(0.96, 1.04)), float(rng.uniform(-0.15, 0.15)))
            off = rng.standard_normal(3) * [0.05, 0.05, math.radians(5)]
            guess = [float(v) for v in np.array(s.true_xy_yaw()) + off]
            s.odometry["now"] = guess
            if a.place == "map":
                s.localize(tuple(guess), seed=k)
            s.map.clear()
            s.guard.reset()
        s._start(WalkTo("walk_to", {"station": name}, lambda: spot, -out * math.pi / 2,
                        0.05, 0.2, timeout=80.0, steer=None if a.steer == "none" else a.steer))
        n = touched = stops = 0
        lost = []
        held, t0 = False, time.time()
        while s.behavior is not None and not s.fallen:
            if n % 12 == 0:
                if s.localizer is not None:
                    s.localizer.sightings(sightings(s, rng))
            s.step()
            n += 1
            c = d.contact.geom[:d.ncon]
            touched += bool(((robot[c[:, 0]] & others[c[:, 1]]) | (robot[c[:, 1]] & others[c[:, 0]])).any())
            stops += s._blocked is not None and not held
            held = s._blocked is not None
            lost.append(math.dist(s.robot_xy_yaw()[:2], s.true_xy_yaw()[:2]))
            if a.trace and n % 5 == 0:
                trace.append(d.qpos.copy())
        x, y, _ = s.true_xy_yaw()
        b = s.last_behavior
        row = {"layout": k, "arrived": bool(math.dist((x, y), spot) < 0.12 and not s.fallen), "left_m": round(math.dist((x, y), spot), 2),
               "said": b.status, "why": b.message, "fell": s.fallen, "off_table": not s.on_table(), "touch_s": round(touched * 0.02, 1),
               "edge_stops": stops, "off_mean_m": round(float(np.mean(lost)), 3), "off_max_m": round(max(lost), 3), "off_end_m": round(lost[-1], 3), "time_s": round(n * 0.02, 1), "took_s": round(time.time() - t0, 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    if a.trace:
        np.savez_compressed(a.trace, qpos=np.array(trace))


if __name__ == "__main__":
    main()
