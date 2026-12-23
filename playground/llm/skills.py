"""The robot's skill language for a small on-board LLM, its parser, and an executor on the playground API.

A tiny model is good at turning "push the red cube a bit to the left" into a few short lines, and bad
at closed-loop control, long JSON and arithmetic. So it emits a short program in a line-based command
language; deterministic skills (closed-loop walk_to / go_to_object / turn, already in the sim, and
the same intents a robot runtime offers) do the rest. Few output tokens matters: on a 4x Cortex-A55
every generated token costs real time.

    move DIR M   walk M metres; DIR = forward | back | left | right
    turn DIR D   turn in place D degrees; DIR = left | right
    go OBJ       walk up to an object and face it
    push OBJ     walk up to an object and keep pushing it until told to stop
    push OBJ M   walk up to an object and push it M metres forward
    kick BALL    walk up to a ball and kick it away
    chase BALL   chase a ball: kick it, find it, kick it again ... until told to stop (no BALL: the nearest)
    climb        walk up the steps onto the platform; on the platform: down the other side
    face OBJ     turn to face an object (OBJ may also be "person")
    come         walk to the person
    sit          sit down (a low crouch) and stay down
    stand        stand up again
    wave         wave hello
    say TEXT     say something short
    stop         stop and stand still
"""

from __future__ import annotations

import json
import math
import re
import urllib.request
from dataclasses import dataclass, field

VERBS = {"move": 2, "turn": 1, "go": 1, "push": 2, "kick": 1, "chase": 1, "face": 1, "come": 0, "say": -1, "stop": 0, "sit": 0, "stand": 0, "wave": 0, "climb": 0,
         "scan": 0, "home": 0}   # scan, home: only free play uses them
MAX_MOVE_M, MAX_PUSH_M, MAX_TURN_DEG = 2.0, 3.0, 720.0

# GBNF for llama.cpp (constrains the output to valid lines; object names are checked after parsing)
GRAMMAR = r'''
root   ::= line ("\n" line){0,7} "\n"?
line   ::= move | turn | go | push | kick | chase | face | come | sit | stand | wave | climb | say | stop
move   ::= "move " ("forward" | "back" | "left" | "right") " " num
turn   ::= "turn " ("left" | "right") " " num
go     ::= "go " name
push   ::= "push " name (" " num)?
kick   ::= "kick " name
chase  ::= "chase" (" " name)?
face   ::= "face " name
come   ::= "come"
sit    ::= "sit"
stand  ::= "stand"
wave   ::= "wave"
climb  ::= "climb"
say    ::= "say " [^\n]{1,80}
stop   ::= "stop"
num    ::= [0-9]{1,3} ("." [0-9]{1,2})?
name   ::= [a-z_]{2,20}
'''


@dataclass
class Step:
    verb: str
    args: list = field(default_factory=list)

    def __str__(self):
        """Word form, as the model writes it (move forward 0.3 / turn left 90)."""
        if self.verb == "move":
            f, l = self.args
            parts = []
            if f:
                parts.append(f"move {'forward' if f > 0 else 'back'} {abs(f):g}")
            if l:
                parts.append(f"move {'left' if l > 0 else 'right'} {abs(l):g}")
            return "\n".join(parts) or "move forward 0"
        if self.verb == "turn":
            return f"turn {'left' if self.args[0] >= 0 else 'right'} {abs(self.args[0]):g}"
        return " ".join([self.verb, *[f"{a:g}" if isinstance(a, float) else str(a) for a in self.args]])


class ParseError(ValueError):
    pass


COLOURS = {"red", "blue", "green", "yellow", "purple", "orange"}


def _kind(oid: str) -> str:
    """'big_ball_red' -> 'big_ball'."""
    return "_".join(p for p in oid.split("_") if p not in COLOURS)


def is_ball(oid) -> bool:
    return _kind(str(oid)) in ("ball", "big_ball")


def resolve_object(word: str, object_ids: list[str]) -> str:
    """Map what the model wrote ('cube_red', 'red_cube', 'red', 'ball') to a known id."""
    w = word.lower().strip(" .,'\"").replace(" ", "_")
    if w in ("person", "human", "me", "user"):
        return "person"
    if w in object_ids:
        return w
    parts = set(w.split("_"))
    hits = [o for o in object_ids if parts <= set(o.split("_")) or set(o.split("_")) <= parts]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1 and len({_kind(o) for o in hits}) == 1:    # "the ball" and two balls: the nearest (listed first)
        return hits[0]
    if len(hits) > 1:                                            # "ball" with ball_red and big_ball_blue: the plain one
        plain = [o for o in hits if set(_kind(o).split("_")) <= parts]
        if plain:
            return plain[0]
    hits = [o for o in object_ids if parts & set(o.split("_"))]
    if len(hits) == 1:
        return hits[0]
    raise ParseError(f"unknown or ambiguous object {word!r} (known: {', '.join(object_ids) or 'none'})")


def parse(text: str, object_ids: list[str]) -> list[Step]:
    steps = []
    for raw in text.strip().splitlines():
        line = raw.strip().strip("`").strip()
        line = re.sub(r"^(\d+[.)]|-|\*)\s*", "", line)  # tolerate list markers
        if not line:
            continue
        verb, _, rest = line.partition(" ")
        verb = verb.lower().rstrip(":")
        if verb not in VERBS:
            raise ParseError(f"unknown command {verb!r} in line {raw!r}")
        if verb == "say":
            steps.append(Step("say", [rest.strip().strip('"')]))
            continue
        toks = rest.split()
        n = VERBS[verb]
        if verb == "chase":
            obj = resolve_object("_".join(toks), object_ids) if toks else None
            if obj is not None and not is_ball(obj):
                raise ParseError(f"can only chase a ball, not {obj}")
            steps.append(Step("chase", [obj] if obj else []))
            continue
        if verb in ("go", "face", "kick"):
            if not toks:
                raise ParseError(f"{verb} needs an object: {raw!r}")
            obj = resolve_object("_".join(toks), object_ids)
            if verb == "kick" and obj == "person":
                raise ParseError("will not kick a person")
            steps.append(Step("come") if (verb == "go" and obj == "person") else Step(verb, [obj]))
            continue
        if verb == "push":
            if not toks:
                raise ParseError(f"push needs an object: {raw!r}")
            if not re.match(r"^[0-9.]", toks[-1]):           # no distance: until told to stop
                steps.append(Step("push", [resolve_object("_".join(toks), object_ids)]))
                continue
            if len(toks) < 2:
                raise ParseError(f"push needs an object: {raw!r}")
            obj = resolve_object("_".join(toks[:-1]), object_ids)
            steps.append(Step("push", [obj, _num(toks[-1], raw, 0.0, MAX_PUSH_M)]))
            continue
        dirs = {"forward": (1, 0), "ahead": (1, 0), "back": (-1, 0), "backward": (-1, 0), "left": (0, 1),
                "right": (0, -1)}
        if toks and toks[0].lower() in dirs and len(toks) == 2:      # word form: move left 0.2 / turn right 90
            d = toks[0].lower()
            v = _num(toks[1], raw, 0, MAX_MOVE_M if verb == "move" else MAX_TURN_DEG)
            if verb == "move":
                fx, ly = dirs[d]
                steps.append(Step("move", [fx * v, ly * v]))
            elif d in ("left", "right"):
                steps.append(Step("turn", [v if d == "left" else -v]))
            else:
                raise ParseError(f"turn needs left or right: {raw!r}")
            continue
        if len(toks) != n:
            raise ParseError(f"{verb} takes {n} number(s): {raw!r}")
        lim = {"move": MAX_MOVE_M, "turn": MAX_TURN_DEG}.get(verb, 0)
        steps.append(Step(verb, [_num(t, raw, -lim, lim) for t in toks]))
    if not steps:
        raise ParseError("empty program")
    return steps


PUSH_RE = re.compile(r"\b(push\w*|shov\w*|kick\w*|nudg\w*)\b", re.I)
KICK_RE = re.compile(r"\b(kick\w*|shoot|boot|punt\w*)\b", re.I)
# keep after a ball: chase it, play football / fetch with it
CHASE_RE = re.compile(r"\b(chas\w*|fetch|run after|go after|play (with|football|soccer)|dribbl\w*|follow the (big )?ball)\b", re.I)
KEEP_RE = re.compile(r"\b(keep|continue|carry on|until|don'?t stop|non-?stop|forever)\b", re.I)


# "... and don't stop": if it falls, get up and carry on with the action
DONT_STOP_RE = re.compile(r"\b((don'?t|do not|never|without) (stop|give up|quit|stopping|giving up)|non-?stop|no matter what|"
                          r"(even )?if you (fall|trip)|keep (going|trying))\b", re.I)


def check_plan(utterance: str, steps: list[Step], object_ids: list[str] = ()) -> list[Step]:
    """Repair two slips small models make with "push": only walking up to the object, and copying the previous
    distance when asked to keep pushing."""
    if DONT_STOP_RE.search(utterance) and len(steps) > 1 and steps[-1].verb == "stop":
        steps = steps[:-1]                                   # "don't stop" misread as "stop"
    kicking = KICK_RE.search(utterance) and not STOP_PUSH_RE.search(utterance)
    steps = [s for i, s in enumerate(steps) if s.verb != "climb" or [t.verb for t in steps[max(i - 2, 0):i]] != ["climb"] * 2]
    if any(s.verb == "climb" for s in steps) and PACES_RE.search(utterance) and not CLIMB_RE.search(utterance):
        steps = [s for s in steps if s.verb != "climb"] or [Step("say", ["I did not get that."])]
    if GO_CLIMB_RE.search(utterance) and not re.search(r"\b(don'?t|do not|never) (go|get|walk|climb|come)", utterance, re.I) \
            and not any(s.verb == "climb" for s in steps):   # "go down the steps" misread as a walk
        i = next((i for i, s in enumerate(steps) if s.verb in ("go", "come", "move")), None)
        if i is not None:
            steps = [*steps[:i], Step("climb"), *steps[i + 1:]]
    balls = [o for o in object_ids if is_ball(o)]           # nearest first
    out = []
    for s in steps:                                          # kicks are for balls, everything else is pushed
        ball = bool(s.args) and is_ball(s.args[0])
        if s.verb == "kick" and not (ball and kicking):
            s = Step("push", s.args[:1] + ([0.3] if kicking else []))
        elif s.verb in ("push", "go") and ball and kicking and not any(t.verb == "kick" for t in steps):
            s = Step("kick", s.args[:1])
        out.append(s)
    steps = out
    # a small model sometimes loops on one line ("go cube_red" eight times): walking up to the same thing again does nothing
    steps = [s for i, s in enumerate(steps) if not (i and s.verb in ("go", "face", "come", "sit", "stand")
                                                    and str(s) == str(steps[i - 1]))]
    chase = CHASE_RE.search(utterance) and not re.search(r"\b(don'?t|do not|stop|quit) (chas|play|fetch)", utterance, re.I)
    if chase and all(s.verb == "say" for s in steps) and balls:   # "let's play football" answered with "I can't"
        steps = [Step("chase", [balls[0]])]
    if chase and not any(s.verb == "chase" for s in steps):    # "chase the ball" read as one kick, a push or walking up to it
        i = next((i for i, s in enumerate(steps) if s.verb in ("kick", "push", "go") and s.args and is_ball(s.args[0])), None)
        if i is not None:     # more kicks of it or a stop right after are part of the chase; other steps stay
            ball = steps[i].args[:1]
            rest = [t for t in steps[i + 1:] if not (t.verb == "stop" or (t.verb in ("kick", "push", "go") and t.args[:1] == ball))]
            steps = [*steps[:i], Step("chase", ball), *rest]
    if not PUSH_RE.search(utterance) or STOP_PUSH_RE.search(utterance):
        return steps
    if not any(s.verb in ("push", "kick") for s in steps):
        go = [i for i, s in enumerate(steps) if s.verb == "go"]
        if len(go) == 1:
            steps = [Step("push", list(s.args)) if i == go[0] else s for i, s in enumerate(steps)]
    if KEEP_RE.search(utterance) and not re.search(r"\d|\b(half|quarter|a met(er|re))\b", utterance, re.I):
        steps = [Step("push", s.args[:1]) if s.verb == "push" else s for s in steps]
    return steps


CLIMB_RE = re.compile(r"\b(climb\w*|stair\w*|platform|(up|down|over|onto|off) (the|those|these|that) steps?|the steps)\b", re.I)
# "take two steps back" is no climbing
PACES_RE = re.compile(r"\b(\d+|a|an|one|two|three|four|five|six|few|couple( of)?|small|tiny|big|some) steps?\b", re.I)
GO_CLIMB_RE = re.compile(r"\b(climb|(go|get|walk|come|head|run)\b[^.,]*?\b(up|down|over|onto|on|off)\b[^.,]*?\b"
                         r"((the|those|these|that) steps?|stairs|staircase|platform))\b", re.I)
STOP_PUSH_RE = re.compile(r"\b(don'?t|do not|stop|without) (push|shov|kick|nudg)", re.I)


def _num(tok: str, raw: str, lo: float, hi: float) -> float:
    try:
        v = float(tok.rstrip("m°").replace("deg", ""))
    except ValueError:
        raise ParseError(f"not a number {tok!r} in {raw!r}") from None
    if not lo <= v <= hi:
        raise ParseError(f"{v} out of range [{lo}, {hi}] in {raw!r}")
    return v


# ----------------------------------------------------------------------------------------------
# Scene summary: what the model is told about the world (short; on a robot it would come from
# perception: the NPU detector for objects / people, ToF for distance).

def _dir_words(fwd: float, left: float) -> str:
    b = math.degrees(math.atan2(left, fwd))
    if abs(b) <= 20:
        w = "ahead"
    elif abs(b) >= 160:
        w = "behind"
    elif 20 < b < 70:
        w = "ahead-left"
    elif -70 < b < -20:
        w = "ahead-right"
    elif b > 0:
        w = "left" if b <= 110 else "behind-left"
    else:
        w = "right" if b >= -110 else "behind-right"
    return f"{w} ({b:+.0f} deg)"


def scene_summary(state: dict) -> str:
    """state: the playground's /state (or the same shape from robot perception)."""
    lines = []
    objs = sorted(state.get("objects", []), key=lambda o: o["relative_to_robot"]["distance_m"])  # nearest first
    if objs:
        items = [f"{o['id']} {o['relative_to_robot']['distance_m']:.2f} m "
                 f"{_dir_words(o['relative_to_robot']['forward_m'], o['relative_to_robot']['left_m'])}"
                 for o in objs]
        lines.append("Objects: " + "; ".join(items) + ".")
    else:
        lines.append("Objects: none.")
    cam = state.get("camera")
    if cam:
        r = cam["camera_relative_to_robot"]
        lines.append(f"Person: {r['distance_m']:.1f} m {_dir_words(r['forward_m'], r['left_m'])}.")
    st = state.get("steps")
    if st:
        r = st["relative_to_robot"]
        lines.append("You are on top of the Steps: climb brings you down." if st["robot_on_them"] else
                     f"Steps: {st['distance_to_edge_m']:.1f} m {_dir_words(r['forward_m'], r['left_m'])}.")
    if state.get("robot", {}).get("posture") == "sit":
        lines.append("You are sitting.")
    if state.get("robot", {}).get("fallen"):
        lines.append("You have fallen over.")
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------
# Executor on the playground HTTP API.

class PlaygroundExecutor:
    def __init__(self, url="http://127.0.0.1:8765"):
        self.url = url

    def _call(self, method, path, body=None, timeout=120):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            return {"error": json.loads(e.read() or b"{}").get("error", str(e))}

    def state(self) -> dict:
        return self._call("GET", "/state")

    def _ok(self, res) -> tuple[bool, str]:
        if "error" in res:
            return False, res["error"]
        b = res.get("behaviour", res)
        if isinstance(b, dict) and b.get("status") in ("failed", "cancelled"):
            return False, f"{b['kind']} {b['status']}: {b.get('message', '')}"
        return True, (b.get("message", "") if isinstance(b, dict) else "")

    def _person_xy(self):
        st = self.state()
        cam, rob = st["camera"]["position"], st["robot"]["position"]
        return cam[0], cam[1], rob[0], rob[1]

    def run(self, steps: list[Step], log=print, stops: int | None = None,
            dont_stop: bool = False) -> tuple[bool, list[str]]:
        notes, post = [], self._call

        def call(method, path, body=None, timeout=120):
            return post(method, path, {**body, "dont_stop": True} if dont_stop and body else body,
                        600 if dont_stop else timeout)

        for i, s in enumerate(steps):
            v, a = s.verb, s.args
            if stops is not None and self.state().get("stops", stops) != stops:   # told to stop since the plan was made
                notes.append(f"{s}: cancelled: stop")
                return False, notes
            if v == "move":
                res = call("POST", "/walk_to", {"x": a[0], "y": a[1], "frame": "robot", "wait": True, "timeout": 300 if dont_stop else 60})
            elif v == "turn":
                res = call("POST", "/turn", {"heading_deg": a[0], "relative": True, "wait": True, "timeout": 300 if dont_stop else 60})
            elif v == "go":
                res = call("POST", "/go_to_object", {"id": a[0], "wait": True, "timeout": 300 if dont_stop else 60})
            elif v == "push":
                # closed-loop push straight away from the robot (sim PushObject behaviour)
                # without a distance it goes on until "stop"; if more steps follow, half a metre
                if len(a) < 2 and i == len(steps) - 1:
                    res = call("POST", "/push_object", {"id": a[0], "until_stopped": True})
                else:
                    res = call("POST", "/push_object", {"id": a[0], "distance": a[1] if len(a) > 1 else 0.5,
                                                              "wait": True, "timeout": 240}, timeout=260)
            elif v == "kick":
                res = call("POST", "/kick", {"id": a[0], "wait": True, "timeout": 70})
            elif v == "chase":
                # last step: until told to stop; with more steps after it, three kicks
                last = i == len(steps) - 1
                res = call("POST", "/chase_ball", {"id": a[0] if a else None, "kicks": None if last else 3,
                                                   "wait": not last, "timeout": 300}, timeout=320)
            elif v == "face":
                st = self.state()
                if a[0] == "person":
                    rel = st["camera"]["camera_relative_to_robot"]
                else:
                    rel = next(o["relative_to_robot"] for o in st["objects"] if o["id"] == a[0])
                res = call("POST", "/turn", {"heading_deg": rel["bearing_deg"], "relative": True,
                                                   "wait": True, "timeout": 300 if dont_stop else 60})
            elif v == "come":
                px, py, rx, ry = self._person_xy()
                d = math.hypot(px - rx, py - ry)
                k = max(0.0, (d - 0.3) / d) if d > 0 else 0.0   # stop 30 cm short of the person
                res = call("POST", "/walk_to", {"x": rx + k * (px - rx), "y": ry + k * (py - ry),
                                                      "heading_deg": math.degrees(math.atan2(py - ry, px - rx)),
                                                      "wait": True, "timeout": 300 if dont_stop else 60})
            elif v in ("sit", "stand"):
                res = call("POST", "/sit" if v == "sit" else "/stand_up", {"wait": True, "timeout": 20})
            elif v == "climb":
                res = call("POST", "/climb", {"wait": True, "timeout": 130}, timeout=140)
            elif v == "wave":
                res = call("POST", "/wave", {"wait": True, "timeout": 15})
            elif v == "scan":
                res = call("POST", "/look_around", {"turns": 1.0, "wait": True, "timeout": 40})
            elif v == "home":
                x, y = self.state().get("play_home", (0.0, 0.0))
                res = call("POST", "/walk_to", {"x": x, "y": y, "wait": True, "timeout": 60})
            elif v == "say":
                res = call("POST", "/say", {"text": a[0]})
            elif v == "stop":
                res = call("POST", "/stop", {})
                stops = self.state().get("stops") if stops is not None else None   # this one was planned
            ok, msg = self._ok(res)
            log(f"  {'ok ' if ok else 'FAIL'} {s}{(' -> ' + msg) if msg else ''}")
            notes.append(f"{s}: {'ok' if ok else 'failed'} {msg}".strip())
            if not ok:
                return False, notes
        return True, notes
