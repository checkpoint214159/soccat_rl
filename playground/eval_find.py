#!/usr/bin/env python3
"""Does it find things and get to them without walking into others? Random rooms, headless (no server needed):

    MUJOCO_GL=egl uv run playground/eval_find.py --mode walk --plain      # straight walks through clutter, as before navigate.py
    MUJOCO_GL=egl uv run playground/eval_find.py --mode walk              # the same walks, going around
    MUJOCO_GL=egl uv run playground/eval_find.py --mode find              # search for a red ball with its own eye
    MUJOCO_GL=egl uv run playground/eval_find.py --mode find --floor --drift    # distances from the picture alone, drifting position
    MUJOCO_GL=egl uv run playground/eval_find.py --mode find --plain      # as before: turn once, then walk straight at it

A room is 3.6 x 3.6 m with walls around, 3 walls inside, 6 things standing about and one red ball,
never in a straight line without something in between. Touching: any contact of the robot
with a wall or a thing that is not the target. Arrived: its centre within 25 cm of the ball's surface (30 cm for a point)."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from policies import PolicyRegistry  # noqa: E402
from sim import OBJECT_KINDS, SimCore  # noqa: E402

HALF, LOOK_EVERY = 1.8, 12          # m; control steps between two pictures (4 Hz)


def room(rng):
    """-> walls, things [(kind, colour, x, y)], ball (x, y). Always with something on the straight line to the ball,
    and always with a way around it."""
    from navigate import Field
    walls = [dict(x=0, y=s * HALF, yaw_deg=0, length=2 * HALF) for s in (-1, 1)] + [dict(x=s * HALF, y=0, yaw_deg=90, length=2 * HALF) for s in (-1, 1)]
    while True:
        inner = [dict(x=float(rng.uniform(-1.2, 1.2)), y=float(rng.uniform(-1.2, 1.2)), yaw_deg=float(rng.choice([0, 90])),
                      length=float(rng.uniform(0.6, 1.3))) for _ in range(3)]
        line = [(w["x"] + t * math.cos(math.radians(w["yaw_deg"])), w["y"] + t * math.sin(math.radians(w["yaw_deg"])))
                for w in walls + inner for t in np.arange(-w["length"] / 2, w["length"] / 2 + 0.01, 0.04)]
        if min(math.hypot(*p) for p in line) < 0.35:
            continue
        kinds = [("crate", "blue"), ("crate", "green"), ("big_box", "blue"), ("big_box", "green"), ("big_crate", "blue"), ("cube", "green")]
        spots = [(0.0, 0.0)]
        while len(spots) < len(kinds) + 2:
            p = tuple(rng.uniform(-1.5, 1.5, 2).tolist())
            if min(math.dist(p, q) for q in spots) > 0.40 and min(math.dist(p, q) for q in line) > 0.20:
                spots.append(p)
        ball, things = spots[1], [(k, c, *p) for (k, c), p in zip(kinds, spots[2:])]
        f = Field((0, 0), [(-HALF, -HALF), (HALF, HALF)], np.array(line), [(x, y, OBJECT_KINDS[k]["half"] * 1.4) for k, _, x, y in things], margin=0.1)
        if math.hypot(*ball) > 1.0 and f.way(ball, 0.16) is not None and not f.open_line((0, 0), ball, 0.08):
            return walls + inner, things, ball


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["walk", "find"], default="find")
    ap.add_argument("--plain", action="store_true", help="without going around and without searching")
    ap.add_argument("--floor", action="store_true", help="distances from the colour picture alone instead of an exact depth image")
    ap.add_argument("--drift", action="store_true", help="the robot's sense of place drifts (sim.set_odometry)")
    ap.add_argument("--rooms", type=int, default=20)
    ap.add_argument("--first", type=int, default=0)
    a = ap.parse_args()
    s = SimCore(PolicyRegistry(HERE / "policies_v15.json"), seed=1, firm_floor=True)
    s.auto_perceive, s.auto_getup, s.greet = False, False, False
    s.eye_ranging = "floor" if a.floor else "depth"
    m, d = s.model, s.data
    robot = m.body_rootid[m.geom_bodyid] == s.trunk
    rows = []
    for k in range(a.first, a.first + a.rooms):
        walls, things, ball = room(np.random.default_rng(1000 + k))
        s.perception_mode = "truth"
        s.set_odometry(None)
        s.clear_objects()
        s.place_walls(walls)
        s.reset_robot(0.0, 0.0, 0.0)
        for kind, color, x, y in things:
            s.spawn(kind, x, y, color=color)
        if a.mode == "find":
            s.spawn("ball", *ball, color="red")
        if a.drift:
            s.set_odometry()
        s.memory.clear()
        others = np.zeros(m.ngeom, bool)
        for g in [f"wall{i}" for i in range(len(walls))] + [f"obj_{kind}_{color}" for kind, color, *_ in things]:
            others[m.geom(g).id] = True
        for _ in range(25):
            s.step()
        start = {o: s.data.xpos[s._slot(o)["body"]][:2].copy() for o in s.active if o != "ball_red"}
        touched, n, wall_clock = 0, 0, time.time()

        def go():
            nonlocal touched, n
            while s.behavior is not None and not s.fallen:
                if s.perception_mode == "eye" and n % LOOK_EVERY == 0:
                    s.perceive()
                s.step()
                n += 1
                c = d.contact.geom[:d.ncon]
                touched += bool(((robot[c[:, 0]] & others[c[:, 1]]) | (robot[c[:, 1]] & others[c[:, 0]])).any())
        if a.mode == "walk":
            s.perception_mode = "truth"
            avoid = not a.plain
            if avoid:                                      # it may use its sensor, not the simulator's list
                s.perception_mode = "eye"
            s.walk_to(*ball, avoid=avoid)
            go()
        else:
            s.perception_mode = "eye"
            if a.plain:
                s.look_around(1.0)
                go()
                if "ball_red" in s.memory.objects and not s.fallen:
                    s.go_to_object("ball_red", avoid=False)
                    go()
            else:
                s.find(kind="ball", color="red")
                go()
        x, y, _ = s.true_xy_yaw()
        goal = ball if a.mode == "walk" else d.xpos[s._slot("ball_red")["body"]][:2]
        left = math.dist((x, y), goal)
        b = s.last_behavior
        row = {"room": k, "arrived": bool(left < (0.30 if a.mode == "walk" else 0.28) and not s.fallen), "said": b.status, "why": b.message, "left_m": round(left, 2),
               "touch_s": round(touched * 0.02, 1), "moved_m": round(max(float(np.hypot(*(d.xpos[s._slot(o)["body"]][:2] - p))) for o, p in start.items()), 2),
               "fell": s.fallen, "time_s": round(n * 0.02, 1), "took_s": round(time.time() - wall_clock, 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
        if s.behavior is not None:
            s.stop()
    ok = [r for r in rows if r["arrived"]]
    print(f"{a.mode}{' plain' if a.plain else ''}{' floor' if a.floor else ''}{' drift' if a.drift else ''}: arrived {len(ok)}/{len(rows)}, "
          f"without touching anything {sum(r['touch_s'] == 0 for r in ok)}, touched something in {sum(r['touch_s'] > 0 for r in rows)}, "
          f"fell {sum(r['fell'] for r in rows)}, median time when arrived {np.median([r['time_s'] for r in ok]) if ok else float('nan'):.0f} s")


if __name__ == "__main__":
    main()
