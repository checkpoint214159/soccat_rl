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
from skills import check_plan, is_ball, parse, scene_summary  # noqa: E402

KINDS = {"cube": ["cube", "block"], "small_cube": ["small cube", "little cube", "small block", "tiny cube"],
         "big_box": ["big box", "large box", "big cube"], "ball": ["ball", "sphere", "small ball"],
         "big_ball": ["big ball", "large ball", "beach ball"], "crate": ["crate"], "big_crate": ["big crate", "large crate"],
         # things a detector may report besides the playground's props: the planner must take any label
         "screwdriver": ["screwdriver"], "cup": ["cup", "mug"], "shoe": ["shoe"], "bottle": ["bottle"],
         "toy_car": ["toy car", "little car"], "book": ["book"], "can": ["can", "tin can"], "sock": ["sock"]}
STEPS_NEAR = {"distance_to_edge_m": 0.5, "robot_on_them": False}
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


def rand_extra(rng):
    """Steps nearby (or under the robot) and sitting, sometimes."""
    ex = {}
    if rng.random() < 0.25:
        on = rng.random() < 0.3
        r, b = rng.uniform(0.6, 2.0), math.radians(rng.uniform(-60, 60))
        ex["steps"] = {"distance_to_edge_m": 0 if on else round(r - 0.8, 2) if r > 0.9 else 0.3, "robot_on_them": on,
                       "relative_to_robot": {"forward_m": round(r * math.cos(b), 2), "left_m": round(r * math.sin(b), 2)}}
    if rng.random() < 0.1:
        ex["posture"] = "sit"
    return ex


def state_of(objs, person, extra=None):
    st = {"objects": [{"id": i, "relative_to_robot": {"forward_m": f, "left_m": l, "distance_m": math.hypot(f, l)}}
                      for i, f, l in objs]}
    if person:
        st["camera"] = {"camera_relative_to_robot": {"forward_m": person[0], "left_m": person[1],
                                                      "distance_m": math.hypot(*person)}}
    extra = extra or {}
    st["steps"] = extra.get("steps")
    st["robot"] = {"posture": extra.get("posture", "stand")}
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
    if r < 0.2:
        return rng.choice(["push {o}", "shove {o}", "give {o} a push", "push {o} along"]).format(o=ph), [f"push {o}"]
    if r < 0.3:
        return rng.choice(["keep pushing {o}", "push {o} until I say stop", "keep shoving {o}", "push {o} and don't stop",
                           "carry on pushing {o}"]).format(o=ph), [f"push {o}"]
    if r < 0.35:
        return rng.choice(["bump {o}", "tap {o}"]).format(o=ph), [f"push {o} 0.2"]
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


def name_of(oid):
    """'big_ball_red' -> 'big red ball'."""
    kind, color = oid.rsplit("_", 1)
    w = kind.split("_")
    return " ".join([*w[:-1], color, w[-1]])


def i_describe(rng, objs, person):
    if objs:
        items = [f"a {name_of(o[0])}" for o in objs]
        text = "I see " + (", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else items[0])
    else:
        text = "I don't see any objects"
    return rng.choice(["what do you see", "what's around you", "tell me what you see", "describe what you see",
                       "what is near you"]), [f"say {text}"]


def i_stop(rng, objs, person):
    return rng.choice(["stop", "stop moving", "halt", "freeze", "stay still", "stand still", "wait there",
                       "don't move", "hold on", "stay"]), ["stop"]


def _balls(objs):
    return [o for o in objs if is_ball(o[0])]


def i_kick(rng, objs, person):
    p = pick_obj(rng, objs)
    if not p:
        return None
    ph, o = p
    t = rng.choice(["kick {o}", "give {o} a kick", "boot {o}", "kick {o} away", "shoot {o}", "kick {o} hard"]).format(o=ph)
    return t, [f"kick {o}"]          # anything can be kicked


def i_chase(rng, objs, person):
    balls = _balls(objs)
    if objs and rng.random() < 0.3:    # anything can be chased when it is named
        o = rng.choice(objs)[0]
        return rng.choice(["chase {o}", "go after {o}", "keep kicking {o}", "kick {o} around"]).format(
            o=obj_phrase(rng, o, objs)), [f"chase {o}"]
    if not balls:
        return None
    o = rng.choice(balls)[0]
    ph = obj_phrase(rng, o, objs)
    if rng.random() < 0.25:            # no ball named: the nearest
        o = min(balls, key=lambda b: math.hypot(b[1], b[2]))[0]
        return rng.choice(["let's play football", "play football with me", "go play with the ball", "fetch!",
                           "play soccer", "chase a ball", "go chase the ball"]), [f"chase {o}"] if len(balls) > 0 else None
    return rng.choice(["chase {o}", "go chase {o}", "run after {o}", "play with {o}", "fetch {o}", "dribble {o}",
                       "keep kicking {o}", "go after {o}"]).format(o=ph), [f"chase {o}"]


def i_sit(rng, objs, person):
    return rng.choice(["sit", "sit down", "crouch", "crouch down", "have a seat", "take a seat", "get down low", "squat",
                       "sit please", "rest for a bit"]), ["sit"]


def i_stand(rng, objs, person):
    return rng.choice(["stand up", "get up", "stand", "rise", "up you get", "on your feet"]), ["stand"]


def i_wave(rng, objs, person):
    return rng.choice(["wave", "wave hello", "wave at me", "wave your paw", "give me a wave", "wave goodbye",
                       "say hi with your paw"]), ["wave"]


def i_steps(rng, objs, person, extra):
    st = extra.get("steps")
    if not st:
        if rng.random() < 0.5:         # "take N steps": short moves, not climbing
            n = rng.choice([1, 2, 3, 4, 5])
            w = {1: "one step", 2: "two steps", 3: "three steps", 4: "four steps", 5: "five steps"}[n]
            d = rng.choice([("forward", n * 0.1, 0), ("back", -n * 0.1, 0), ("to the left", 0, n * 0.1),
                            ("to the right", 0, -n * 0.1)])
            return f"take {w} {d[0]}", [f"move {g(round(d[1], 2))} {g(round(d[2], 2))}"]
        return None
    if st["robot_on_them"]:
        return rng.choice(["go down", "come down", "get down from there", "climb down", "go down the steps",
                           "get off the platform", "down please"]), ["climb"]
    return rng.choice(["climb the stairs", "go up the steps", "climb up", "get on the platform", "climb the steps",
                       "go up the stairs", "walk up the steps"]), ["climb"]


def i_question(rng, objs, person):
    r = rng.random()
    if r < 0.55:
        noun, big = rng.choice([("ball", False), ("cube", False), ("crate", False), ("box", False), ("ball", True),
                                ("cube", True), ("crate", True)])
        want = {"ball": ("ball", "big_ball"), "cube": ("cube", "small_cube"), "crate": ("crate", "big_crate"),
                "box": ("big_box",)}[noun]
        if big:                      # "big ball" / "small cube" / "big crate": only that kind
            want = want[1:] if len(want) > 1 else want
            noun = {"ball": "big ball", "cube": "small cube", "crate": "big crate", "box": "big box"}[noun]
        have = [name_of(o[0]) for o in objs if o[0].rsplit("_", 1)[0] in want]
        if r < 0.35:
            q = rng.choice([f"is there a {noun}?", f"do you see a {noun}?", f"can you see a {noun}?", f"any {noun}s around?"])
            a = (f"Yes, I see a {have[0]}." if len(have) == 1 else f"Yes, I see {len(have)} {noun}s.") if have else \
                f"No, I don't see a {noun}."
        else:
            q = rng.choice([f"how many {noun}s are there?", f"count the {noun}s", f"how many {noun}s do you see?"])
            a = f"I count {len(have)} {noun}{'s' if len(have) != 1 else ''}."
        return q, [f"say {a}"]
    if r < 0.7:
        return rng.choice(["where am I?", "where is the person?", "can you see me?"]), \
            [f"say {'Yes, I can see you.' if person else 'I cannot see you.'}"]
    q, a = rng.choice([("who made you?", "A team of students built me."), ("what are you?", "I am a little cat robot."),
                       ("good job", "Thank you!"), ("well done", "Thanks!"), ("how are you?", "I am fine, thank you."),
                       ("what's your name?", "I am SoCCat."), ("are you a cat?", "Yes, a robot cat. Meow!"),
                       ("tell me a joke", "Why did the cat sit on the computer? To keep an eye on the mouse!"),
                       ("thank you", "You're welcome!")])
    return q, [f"say {a}"]


def i_not(rng, objs, person):
    """'don't push it, just look at it' / 'stop chasing the ball'."""
    if rng.random() < 0.4:
        return rng.choice(["stop chasing the ball", "stop pushing", "stop pushing it", "quit chasing it", "enough playing",
                           "stop kicking the ball", "that's enough, stop", "no more pushing"]), ["stop"]
    p = pick_obj(rng, objs)
    if not p:
        return None
    ph, o = p
    dont = rng.choice(["push", "kick", "touch", "move"])
    t, prog = rng.choice([("just walk up to {o}", [f"go {o}"]), ("only look at {o}", [f"face {o}"]),
                          ("just go to {o}", [f"go {o}"]), ("just face {o}", [f"face {o}"])])
    return rng.choice(["don't {d} it, {t}", "{t}, but don't {d} it", "{t} and don't {d} it"]).format(
        d=dont, t=t.format(o=ph)), prog


def i_cant(rng, objs, person):
    thing = obj_phrase(rng, rng.choice(objs)[0], objs) if objs else "the ball"
    return rng.choice([f"pick up {thing}", f"carry {thing}", f"bring me {thing}", "jump", "jump over the box", "fly",
                       "open the door", "make me a coffee", "swim", "climb the wall", f"throw {thing}", "do a backflip",
                       "grab it", "fetch me a drink"]), [rng.choice(["say I can't do that.", "say Sorry, I can't do that.",
                                                                     "say I have no hands, so I can't do that."])]


INTENTS = [(i_move, 4), (i_turn, 3), (i_go, 4), (i_push, 3), (i_face, 2), (i_come, 2), (i_say, 1),
           (i_describe, 1), (i_stop, 1), (i_kick, 1.5), (i_chase, 1.5), (i_sit, 1.2), (i_stand, 0.8), (i_wave, 0.8),
           (i_steps, 2.0), (i_question, 1.5), (i_cant, 0.8), (i_not, 0.8)]
SOLO = {i_describe, i_question, i_cant, i_stop, i_not}       # these are whole answers, never part of a chain
JOIN = [" and ", " then ", ", then ", " and then ", ". then ", ", after that "]


def sample(rng):
    objs, person = rand_scene(rng)
    if rng.random() < 0.2 and not _balls(objs):       # more balls than the old layouts had: kick and chase need them
        oid = f"{rng.choice(['ball', 'big_ball'])}_{rng.choice(COLORS)}"
        r, b = rng.uniform(0.3, 1.5), math.radians(rng.uniform(-90, 90))
        if oid not in {o[0] for o in objs}:
            objs.append([oid, round(r * math.cos(b), 2), round(r * math.sin(b), 2)])
    extra = rand_extra(rng)
    k = rng.choices([1, 2, 3], weights=[6, 3, 1])[0]
    phrases, prog = [], []
    fns, w = zip(*INTENTS)
    tries = 0
    while len(phrases) < k and tries < 20:
        tries += 1
        fn = rng.choices(fns, weights=w)[0]
        r = fn(rng, objs, person, extra) if fn is i_steps else fn(rng, objs, person)
        if r is None or r[1] is None or ((fn in SOLO) and phrases):
            continue
        phrases.append(r[0])
        prog += r[1]
        if fn in SOLO or (fn is i_chase and len(phrases) == k):
            break
    cmd = phrases[0]
    for p in phrases[1:]:
        cmd += rng.choice(JOIN) + p
    if rng.random() < 0.15:
        cmd = rng.choice(["please ", "can you ", "could you ", "hey cat, ", "kitty, "]) + cmd
    if rng.random() < 0.3:
        cmd = cmd[0].upper() + cmd[1:]
    if rng.random() < 0.2:
        cmd += rng.choice([".", "!", " please", "?"])
    return {"cmd": cmd, "objects": objs, "person": person, "program": "\n".join(prog), **extra}


def follow_up(rng, s):
    """A second command that leans on the first ("it", "again"); the first goes in Previous, as agent.py keeps it."""
    lines = s["program"].split("\n")
    objs = [ln.split()[1] for ln in lines if ln.split()[0] in ("go", "push", "kick", "face", "chase") and len(ln.split()) > 1]
    prev = f"{s['cmd']} -> " + " | ".join(lines)
    r = rng.random()
    if r < 0.4 and len(lines) <= 2:
        cmd, prog = rng.choice(["again", "do that again", "one more time", "again please", "repeat that"]), s["program"]
    elif objs:
        o = objs[-1]
        cmd, prog = rng.choice([(f"now push it", f"push {o}"), ("push it a bit", f"push {o} 0.2"), ("look at it", f"face {o}"),
                                ("go to it", f"go {o}"), ("kick it", f"kick {o}")])
    else:
        return None
    return {**s, "cmd": cmd, "program": prog, "previous": prev}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    held = {json.loads(l)["cmd"].lower().strip(" .!?") for f in HERE.glob("commands*.jsonl") for l in open(f) if l.strip()}
    n, dropped = 0, 0
    with open(a.out, "w") as f:
        while n < a.n:
            s = sample(rng)
            if rng.random() < 0.08:
                s = follow_up(rng, s) or s
            if s["cmd"].lower().strip(" .!?") in held:
                dropped += 1
                continue
            s["scene"] = scene_summary(state_of(s["objects"], s["person"], s))
            ids = [o[0] for o in sorted(s["objects"], key=lambda o: math.hypot(o[1], o[2]))]   # word form, as the model writes
            s["program"] = "\n".join(str(st) for st in check_plan(s["cmd"], parse(s["program"], ids), ids))
            f.write(json.dumps(s) + "\n")
            n += 1
    print(f"wrote {n} examples to {a.out} (dropped {dropped} that matched eval commands)")


if __name__ == "__main__":
    main()
