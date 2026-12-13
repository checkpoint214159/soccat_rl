#!/usr/bin/env python3
"""Synthetic (scene, command -> program) pairs for fine-tuning the small planner.

Scenes are random object layouts around the robot (+ optionally the person); commands come from
paraphrase templates over the skills; the program is computed from the scene, so references like
"the closest one" or "the thing on your left" are resolved correctly. Exact sentences of the eval set
(commands.jsonl) are dropped from the output.

    python playground/llm/gen_data.py --n 6000 --out train.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from skills import parse, scene_summary  # noqa: E402

KINDS = {"cube": ["cube", "block", "box"], "small_cube": ["small cube", "little cube", "small block", "tiny cube"],
         "big_box": ["big box", "large box", "big cube", "large crate"], "ball": ["ball", "sphere"]}
COLORS = ["red", "blue", "green", "yellow", "purple", "orange"]


def rand_scene(rng):
    objs, used = [], set()
    for _ in range(rng.choice([0, 1, 1, 2, 2, 3, 3, 4])):
        kind = rng.choice(list(KINDS))
        color = rng.choice(COLORS)
        oid = f"{kind}_{color}"
        if oid in used:
            continue
        used.add(oid)
        r, b = rng.uniform(0.2, 1.8), math.radians(rng.uniform(-180, 180))
        objs.append([oid, round(r * math.cos(b), 2), round(r * math.sin(b), 2)])
    person = None
    if rng.random() < 0.6:
        r, b = rng.uniform(0.5, 2.5), math.radians(rng.uniform(-180, 180))
        person = [round(r * math.cos(b), 2), round(r * math.sin(b), 2)]
    return objs, person


def state_of(objs, person):
    st = {"objects": [{"id": i, "relative_to_robot": {"forward_m": f, "left_m": l, "distance_m": math.hypot(f, l)}}
                      for i, f, l in objs]}
    if person:
        st["camera"] = {"camera_relative_to_robot": {"forward_m": person[0], "left_m": person[1],
                                                      "distance_m": math.hypot(*person)}}
    return st


def g(v: float) -> str:
    return f"{v:g}"


# -- distances / angles in words ---------------------------------------------------------------
def dist_phrase(rng, m):
    cm = int(round(m * 100))
    opts = [f"{cm} cm", f"{cm} centimeters", f"{cm} centimetres", f"{g(m)} m", f"{g(m)} meters", f"{g(m)} metres"]
    words = {0.5: ["half a meter", "half a metre"], 1.0: ["one meter", "a meter", "a metre"],
             0.1: ["ten centimeters", "10 cm"], 0.2: ["twenty centimeters"], 0.3: ["thirty centimeters"],
             0.25: ["a quarter of a meter"], 1.5: ["one and a half meters"], 2.0: ["two meters"]}
    opts += words.get(round(m, 2), [])
    return rng.choice(opts)


def rand_dist(rng, lo=0.1, hi=1.5):
    return rng.choice([v for v in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 0.8, 1.0, 1.2, 1.5) if lo <= v <= hi])


A_BIT = ["a bit", "a little", "a little bit", "slightly", "a touch"]


# -- intents: each returns (phrase, [program lines]) -----------------------------------------
def i_move(rng, objs, person):
    d = rand_dist(rng)
    dirn = rng.choice(["fwd", "fwd", "back", "left", "right"])
    if rng.random() < 0.25:
        d, dp = 0.2, rng.choice(A_BIT)
    else:
        dp = dist_phrase(rng, d)
    vec = {"fwd": (d, 0), "back": (-d, 0), "left": (0, d), "right": (0, -d)}[dirn]
    tmpl = {"fwd": ["walk forward {d}", "go forward {d}", "move ahead {d}", "step forward {d}", "walk {d} forward",
                    "move forward by {d}", "go straight {d}", "advance {d}", "walk ahead {d}"],
            "back": ["walk back {d}", "back up {d}", "move backward {d}", "step back {d}", "reverse {d}",
                     "go backwards {d}", "back off {d}"],
            "left": ["step left {d}", "move {d} to the left", "sidestep left {d}", "strafe left {d}",
                     "shuffle to the left {d}", "move sideways to the left by {d}", "slide left {d}"],
            "right": ["step right {d}", "move {d} to the right", "sidestep right {d}", "strafe right {d}",
                      "shuffle to the right {d}", "move sideways to the right by {d}", "slide right {d}"]}[dirn]
    return rng.choice(tmpl).format(d=dp), [f"move {g(vec[0])} {g(vec[1])}"]


def i_turn(rng, objs, person):
    r = rng.random()
    if r < 0.3:
        side = rng.choice([1, -1])
        w = "left" if side > 0 else "right"
        return rng.choice([f"turn {w}", f"turn to the {w}", f"rotate {w}", f"face {w}", f"look {w}",
                           f"make a quarter turn to the {w}", f"turn 90 degrees {w}"]), [f"turn {90 * side}"]
    if r < 0.45:
        return rng.choice(["turn around", "turn back", "face the other way", "do a u-turn", "about face",
                           "spin around", "turn 180 degrees"]), ["turn 180"]
    if r < 0.55:
        return rng.choice(["spin in a circle", "do a full turn", "turn all the way around", "do a 360",
                           "spin around once"]), ["turn 360"]
    deg = rng.choice([10, 15, 20, 30, 45, 60, 90, 120, 135, 150])
    side = rng.choice([1, -1])
    w = "left" if side > 0 else "right"
    if rng.random() < 0.2:
        return rng.choice([f"turn {w} {rng.choice(A_BIT)}", f"rotate {rng.choice(A_BIT)} to the {w}"]), [f"turn {20 * side}"]
    return rng.choice([f"turn {deg} degrees {w}", f"turn {w} {deg} degrees", f"rotate {deg} degrees to the {w}",
                       f"turn {deg} deg to the {w}", f"rotate {w} by {deg} degrees"]), [f"turn {deg * side}"]


def obj_phrase(rng, oid, objs):
    kind, color = oid.rsplit("_", 1)
    noun = rng.choice(KINDS[kind])
    same_kind = [o for o in objs if o[0].rsplit("_", 1)[0] == kind]
    same_color = [o for o in objs if o[0].rsplit("_", 1)[1] == color]
    opts = [f"the {color} {noun}"]
    if len(same_kind) == 1:
        opts.append(f"the {noun}")
    if len(same_color) == 1:
        opts += [f"the {color} one", f"the {color} thing"]
    return rng.choice(opts)


def rel_phrase(rng, objs):
    """A relational reference that picks out exactly one object, or None."""
    if len(objs) < 2:
        return None
    d = {o[0]: math.hypot(o[1], o[2]) for o in objs}
    b = {o[0]: math.degrees(math.atan2(o[2], o[1])) for o in objs}
    cands = []
    near = min(d, key=d.get)
    if sorted(d.values())[1] - d[near] > 0.15:
        cands.append((rng.choice(["the closest one", "the nearest object", "whatever is closest",
                                  "the closest thing", "the nearest one"]), near))
    far = max(d, key=d.get)
    if d[far] - sorted(d.values())[-2] > 0.15:
        cands.append((rng.choice(["the farthest one", "the furthest object", "the one farthest away"]), far))
    for name, test in (("on your left", lambda x: 45 < x < 135), ("on your right", lambda x: -135 < x < -45),
                       ("behind you", lambda x: abs(x) > 135), ("in front of you", lambda x: abs(x) < 30)):
        hits = [k for k in b if test(b[k])]
        if len(hits) == 1:
            cands.append((rng.choice([f"the thing {name}", f"the object {name}", f"the one {name}"]), hits[0]))
    return rng.choice(cands) if cands else None


def pick_obj(rng, objs):
    if not objs:
        return None
    rp = rel_phrase(rng, objs) if rng.random() < 0.35 else None
    if rp:
        return rp
    o = rng.choice(objs)[0]
    return obj_phrase(rng, o, objs), o


def i_go(rng, objs, person):
    p = pick_obj(rng, objs)
    if not p:
        return None
    ph, o = p
    return rng.choice(["go to {o}", "walk to {o}", "walk over to {o}", "approach {o}", "head to {o}",
                       "go over to {o}", "move to {o}", "get close to {o}", "go find {o}"]).format(o=ph), [f"go {o}"]


def i_push(rng, objs, person):
    p = pick_obj(rng, objs)
    if not p:
        return None
    ph, o = p
    r = rng.random()
    if r < 0.35:
        return rng.choice(["push {o}", "kick {o}", "shove {o}", "bump {o}"]).format(o=ph), [f"push {o} 0.2"]
    if r < 0.55:
        return rng.choice(["push {o} {b}", "nudge {o} {b}", "push {o} {b} forward"]).format(
            o=ph, b=rng.choice(A_BIT)), [f"push {o} 0.2"]
    d = rng.choice([0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0])
    return rng.choice(["push {o} {d}", "push {o} forward {d}", "shove {o} {d}", "move {o} {d} by pushing it"]).format(
        o=ph, d=dist_phrase(rng, d)), [f"push {o} {g(d)}"]


def i_face(rng, objs, person):
    if person and (not objs or rng.random() < 0.4):
        return rng.choice(["face me", "look at me", "turn towards me", "turn to me", "look over here"]), ["face person"]
    p = pick_obj(rng, objs)
    if not p:
        return None
    ph, o = p
    return rng.choice(["look at {o}", "face {o}", "turn towards {o}", "turn to face {o}", "point at {o}"]).format(o=ph), \
        [f"face {o}"]


def i_come(rng, objs, person):
    if not person:
        return None
    return rng.choice(["come here", "come to me", "come back to me", "come over here", "walk to me",
                       "come here please", "get over here", "return to me", "come back"]), ["come"]


def i_say(rng, objs, person):
    text = rng.choice(["hello", "hi", "meow", "hi there", "good morning", "got it", "okay", "I am a cat",
                       "nice to meet you", "bye", "I love boxes", "purr"])
    return rng.choice([f"say {text}", f'say "{text}"', f"tell me {text}"]), [f"say {text}"]


def i_describe(rng, objs, person):
    if objs:
        items = [f"a {o[0].rsplit('_', 1)[1]} {o[0].rsplit('_', 1)[0].replace('_', ' ')}" for o in objs]
        text = "I see " + (", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else items[0])
    else:
        text = "I don't see any objects"
    return rng.choice(["what do you see", "what's around you", "tell me what you see", "describe what you see",
                       "what is near you"]), [f"say {text}"]


def i_stop(rng, objs, person):
    return rng.choice(["stop", "stop moving", "halt", "freeze", "stay still", "stand still", "wait there",
                       "don't move", "hold on", "stay"]), ["stop"]


INTENTS = [(i_move, 4), (i_turn, 3), (i_go, 4), (i_push, 3), (i_face, 2), (i_come, 2), (i_say, 1),
           (i_describe, 1), (i_stop, 1)]
JOIN = [" and ", " then ", ", then ", " and then ", ". then ", ", after that "]


def sample(rng):
    objs, person = rand_scene(rng)
    k = rng.choices([1, 2, 3], weights=[6, 3, 1])[0]
    phrases, prog = [], []
    fns, w = zip(*INTENTS)
    tries = 0
    while len(phrases) < k and tries < 20:
        tries += 1
        r = rng.choices(fns, weights=w)[0](rng, objs, person)
        if r is None or (r[1] == ["stop"] and phrases):
            continue
        phrases.append(r[0])
        prog += r[1]
    cmd = phrases[0]
    for p in phrases[1:]:
        cmd += rng.choice(JOIN) + p
    if rng.random() < 0.15:
        cmd = rng.choice(["please ", "can you ", "could you ", "hey cat, ", "kitty, "]) + cmd
    if rng.random() < 0.3:
        cmd = cmd[0].upper() + cmd[1:]
    if rng.random() < 0.2:
        cmd += rng.choice([".", "!", " please", "?"])
    return {"cmd": cmd, "objects": objs, "person": person, "program": "\n".join(prog)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    held = {json.loads(l)["cmd"].lower().strip(" .!?") for l in open(HERE / "commands.jsonl") if l.strip()}
    n, dropped = 0, 0
    with open(a.out, "w") as f:
        while n < a.n:
            s = sample(rng)
            if s["cmd"].lower().strip(" .!?") in held:
                dropped += 1
                continue
            s["scene"] = scene_summary(state_of(s["objects"], s["person"]))
            ids = [o[0] for o in s["objects"]]   # programs in the word form the model writes
            s["program"] = "\n".join(str(st) for st in parse(s["program"], ids))
            f.write(json.dumps(s) + "\n")
            n += 1
    print(f"wrote {n} examples to {a.out} (dropped {dropped} that matched eval commands)")


if __name__ == "__main__":
    main()
