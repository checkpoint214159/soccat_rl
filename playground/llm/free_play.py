"""Free play: with nobody asking for anything, the robot looks at its surroundings and picks its own next action.

Most turns it is offered what it can do with the people and toys it knows of (greet, wave, copy, push, kick), the other
turns what it can do by itself (look around, walk, sit, ...). The LLM picks one, in character, and may say something. It
can only answer with an offered action, so a small model cannot ask for anything the robot cannot do. Kept near where it
was when free play started or a human last asked for something. Any command from a human goes first (agent.py), "stop"
ends free play."""
from __future__ import annotations

import json
import math
import random
import threading
import time
import urllib.request

from skills import Step, scene_summary

HOME_M, REACH_M, BALL_M, PAUSE_S, AFTER_COMMAND_S = 2.5, 2.5, 4.0, (1.0, 3.0), 8.0
INTERACT, SEEN_S, COPY_S, PUSH_M, HELLO_AGAIN_S = 0.8, 60.0, 15.0, 0.4, 120.0     # share of turns for people and toys; ... m to push something
SYSTEM = """You are a small, curious walking cat robot, playing on your own. Nobody is giving you orders.
Look at what is around you and pick what you feel like doing next from the options. Do something different from what you
just did. If a person is looking at you, they may like a wave. Answer with one option, copied exactly, and if asked for
a remark, a second line starting with "say": a few playful words about what you are doing."""


def interactions(state: dict, home=(0.0, 0.0)) -> dict[str, list[Step]]:
    """The things to do with somebody or something, as far as it knows of them: text for the model -> steps."""
    x, y = state["robot"]["position"][:2]
    out: dict[str, list[Step]] = {}

    def play(route, **body):
        return [Step("play", [route, body])]

    looking = state.get("person_looking_s", 0) > 1
    if (state.get("person_seen_s_ago") or 1e9) < SEEN_S:
        out["say hello to the person I saw"] = play("greet_people", count=1, wait=True, timeout=120)
    if looking:
        wave = play("wave", wait=True, timeout=15)
        # a webcam says that somebody looks, not where they are
        out["wave at the person"] = wave if state.get("webcam") else [Step("face", ["person"])] + wave
        if state.get("webcam"):
            out["copy what the person does"] = play("mimic", on=True, seconds=COPY_S)
    for o in sorted(state.get("objects", []), key=lambda o: o["relative_to_robot"]["distance_m"]):
        ball, (px, py) = o["kind"] == "ball", o["position"][:2]
        off, reach = math.hypot(px - home[0], py - home[1]), BALL_M if o["kind"] == "ball" else REACH_M
        if o["relative_to_robot"]["distance_m"] > reach or off > reach or o["kind"] in ("small_cube", "big_box"):   # those slip or jam
            continue
        # near home: straight ahead; further out: back towards it, so that toys do not wander off
        way = {"direction_deg": math.degrees(math.atan2(home[1] - py, home[0] - px)), "frame": "world"} if off > 1.0 else {}
        if ball:
            out[f"kick {o['id']}"] = play("kick", id=o["id"], wait=True, timeout=70, **way)
        else:
            out[f"push {o['id']}"] = play("push_object", id=o["id"], distance=PUSH_M, wait=True, timeout=90, **way)
    return out


def pastimes(state: dict) -> dict[str, list[Step]]:
    """What it can do by itself."""
    if state["robot"].get("posture") == "sit":
        return {"stand up": [Step("stand")]}
    return {"look around": [Step("scan")], "turn left": [Step("turn", [90.0])], "turn right": [Step("turn", [-90.0])],
            "walk forward a bit": [Step("move", [0.4, 0.0])], "sit down": [Step("sit")]}


def options(state: dict, recent: list[str], home=(0.0, 0.0), rng=random) -> dict[str, list[Step]]:
    """What to let the model choose from this time. Asked to pick from everything, a small model mostly sits, stands and
    walks about; so most turns offer only the interactions, if there are any it has not just done."""
    x, y = state["robot"]["position"][:2]
    if math.hypot(x - home[0], y - home[1]) > HOME_M:
        return {"walk back home": [Step("home")]}
    todo = {t: s for t, s in interactions(state, home).items() if t not in recent[-2:]}
    if todo and rng.random() < INTERACT:
        toys = {t: s for t, s in todo.items() if t.startswith(("kick ", "push "))}
        people = {t: s for t, s in todo.items() if t not in toys}
        return rng.choice([g for g in (toys, people) if g])      # the model alone would nearly always pick the people
    out = pastimes(state)
    return {t: s for t, s in out.items() if t not in recent[-3:]} or out


class FreePlay:
    def __init__(self, server: str | None, ex, log=print, seed=None):
        self.server, self.ex, self.log = server, ex, log
        self.rng = random.Random(seed)
        self.recent: list[str] = []
        self.worker: threading.Thread | None = None
        self.next_t, self.n, self.hello_t = 0.0, 0, -1e9

    def busy(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    def human_spoke(self):
        self.next_t = time.time() + AFTER_COMMAND_S

    def choose(self, state: dict, opts: dict[str, list[Step]], remark: bool) -> tuple[str, str]:
        """-> (option, remark)"""
        names = list(opts)
        self.rng.shuffle(names)                              # small models favour the first line
        seen = scene_summary(state)
        if state.get("person_looking_s", 0) > 1:
            seen += "\nThe person is looking at you."
        user = (f"{seen}\nYou are {'sitting' if state['robot'].get('posture') == 'sit' else 'standing'}."
                f"\nYou just did: {', then '.join(self.recent[-3:]) or 'nothing yet'}.\nOptions:\n" + "\n".join(names)
                + ("\nAdd a remark." if remark else ""))
        pick = " | ".join(json.dumps(n) for n in names)
        grammar = f"root ::= act {'say' if remark else ''}\nact ::= {pick}\n" + (
            'say ::= "\\nsay " [A-Za-z ,.!?\'-]{3,60}\n' if remark else "")
        body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                "max_tokens": 48, "temperature": 0.9, "seed": self.rng.randrange(1 << 30), "grammar": grammar,
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(self.server + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            lines = json.loads(r.read())["choices"][0]["message"]["content"].strip().splitlines()
        if not lines or lines[0] not in opts:
            raise ValueError(f"not an option: {lines[:1]}")
        return lines[0], lines[1][4:].strip() if len(lines) > 1 and lines[1].startswith("say ") else ""

    def tick(self) -> str | None:
        """Call often. Starts the next action when it is time; returns it."""
        if self.busy() or time.time() < self.next_t:
            return None
        st = self.ex.state()
        if not st.get("free_play") or st["robot"]["fallen"] or st.get("copying") or (st.get("behaviour") or {}).get("status") == "running":
            self.next_t = time.time() + 0.5
            return None
        if time.time() - self.hello_t < HELLO_AGAIN_S:       # it has just said hello
            st["person_seen_s_ago"] = None
        opts = options(st, self.recent, st.get("play_home", (0.0, 0.0)), self.rng)
        self.n += 1
        try:
            if self.server is None:
                raise ValueError("no llama-server")
            text, remark = self.choose(st, opts, remark=self.n % 3 == 1)
        except (OSError, ValueError, KeyError) as e:         # a slow or missing model must not stop the game
            self.log(f"  free play: picking at random ({e})")
            text, remark = self.rng.choice(list(opts)), ""
        now = self.ex.state()                                # things may have changed while it was thinking
        if not now.get("free_play") or now.get("stops") != st.get("stops") or (now.get("behaviour") or {}).get("status") == "running":
            return None
        self.recent = (self.recent + [text])[-6:]
        if text.startswith("say hello"):
            self.hello_t = time.time()
        self.log(f"free play: {text}" + (f'  "{remark}"' if remark else ""))
        self.ex._call("POST", "/agent_note", {"text": f"free play: {text}"})
        if remark:
            self.ex._call("POST", "/say", {"text": remark})

        def work():
            for step in opts[text]:
                if step.verb == "play":
                    ok, note = self.ex._ok(self.ex._call("POST", "/" + step.args[0], step.args[1]))
                    self.log(f"  {'ok ' if ok else 'FAIL'} {step.args[0]} -> {note}")
                else:
                    ok, _ = self.ex.run([step], log=self.log, stops=st.get("stops"), dont_stop=True)
                now = self.ex.state()
                if not ok or not now.get("free_play") or now.get("stops") != st.get("stops"):
                    break
            self.next_t = max(self.next_t, time.time() + self.rng.uniform(*PAUSE_S))
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()
        return text
