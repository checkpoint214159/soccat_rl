"""Free play: with nobody asking for anything, the robot looks at its surroundings and picks its own next action.

The sim offers what is possible right now (objects in reach, sit or stand, wave at the person, ...); the LLM picks one,
in character, and may say something. It can only answer with an offered action, so a small model cannot ask for anything
the robot cannot do. Kept near where it was when free play started or a human last asked for something; the last few actions are not offered again. Any command from a human goes
first (agent.py), "stop" ends free play."""
from __future__ import annotations

import json
import math
import random
import threading
import time
import urllib.request

from skills import Step, scene_summary

HOME_M, REACH_M, PAUSE_S, AFTER_COMMAND_S = 1.5, 2.0, (2.0, 6.0), 8.0
SYSTEM = """You are a small, curious walking cat robot, playing on your own. Nobody is giving you orders.
Look at what is around you and pick what you feel like doing next from the options. Do something different from what you
just did. If a person is looking at you, they may like a wave. Answer with one option, copied exactly, and if asked for
a remark, a second line starting with "say": a few playful words about what you are doing."""


def options(state: dict, recent: list[str], home=(0.0, 0.0)) -> dict[str, Step]:
    """What the robot can do now: text for the model -> step."""
    rob = state["robot"]
    x, y = rob["position"][:2]
    if math.hypot(x - home[0], y - home[1]) > HOME_M:
        return {"walk back home": Step("home")}
    sitting = rob.get("posture") == "sit"
    out = {"stand up": Step("stand")} if sitting else {"sit down": Step("sit")}
    out["wave"] = Step("wave")
    if not sitting:
        out["look around"] = Step("scan")
        out["turn left"], out["turn right"] = Step("turn", [90.0]), Step("turn", [-90.0])
        out["walk forward a bit"] = Step("move", [0.4, 0.0])
        for o in sorted(state.get("objects", []), key=lambda o: o["relative_to_robot"]["distance_m"])[:4]:
            p = o.get("position", (x, y))
            if o["relative_to_robot"]["distance_m"] < REACH_M and math.hypot(p[0] - home[0], p[1] - home[1]) < HOME_M + 0.3:
                out[f"walk up to {o['id']}"] = Step("go", [o["id"]])
                if o["id"].startswith("ball"):
                    out[f"kick {o['id']}"] = Step("kick", [o["id"]])
                elif not o["id"].startswith("small_cube") and not o["id"].startswith("big_box"):   # those slip or jam
                    out[f"push {o['id']}"] = Step("push", [o["id"], 0.3])
        if state.get("camera"):
            out["turn to the person"] = Step("face", ["person"])
            if 0.6 < state["camera"]["camera_relative_to_robot"]["distance_m"] < REACH_M:
                out["walk to the person"] = Step("come")
    verb = {t: s.verb for t, s in out.items()}
    fresh = {t: s for t, s in out.items() if t not in recent[-4:] and (not recent or verb[t] != verb.get(recent[-1], ""))}
    return fresh or out


class FreePlay:
    def __init__(self, server: str | None, ex, log=print, seed=None):
        self.server, self.ex, self.log = server, ex, log
        self.rng = random.Random(seed)
        self.recent: list[str] = []
        self.worker: threading.Thread | None = None
        self.next_t, self.n = 0.0, 0

    def busy(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    def human_spoke(self):
        self.next_t = time.time() + AFTER_COMMAND_S

    def choose(self, state: dict, opts: dict[str, Step], remark: bool) -> tuple[str, str]:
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
        if not st.get("free_play") or st["robot"]["fallen"] or (st.get("behaviour") or {}).get("status") == "running":
            self.next_t = time.time() + 0.5
            return None
        opts = options(st, self.recent, st.get("play_home", (0.0, 0.0)))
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
        self.log(f"free play: {text}" + (f'  "{remark}"' if remark else ""))
        self.ex._call("POST", "/agent_note", {"text": f"free play: {text}"})
        if remark:
            self.ex._call("POST", "/say", {"text": remark})

        def work():
            self.ex.run([opts[text]], log=self.log, stops=st.get("stops"), dont_stop=True)
            self.next_t = max(self.next_t, time.time() + self.rng.uniform(*PAUSE_S))
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()
        return text
