"""Prompt + model backends for the on-board planner.

The system prompt is static so a llama.cpp server can keep its KV cache between requests
(cache_prompt): per command only the short scene + utterance is prefilled, which is what keeps a
4x Cortex-A55 responsive. Backends:
  - TransformersBackend: development on a laptop CPU (fp32, no quantisation; accuracy, token counts)
  - LlamaServerBackend:  any llama.cpp `llama-server` (the on-board runtime), with the skills grammar
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass

from skills import CLIMB_RE, GRAMMAR, is_ball

SYSTEM = """You control a small walking cat robot. Reply ONLY with commands, one per line:
move DIR M (walk M metres; DIR = forward, back, left or right)
turn DIR D (turn D degrees; DIR = left or right)
go OBJ     (only walk up to an object, no pushing)
push OBJ   (walk to an object and keep pushing it until told to stop)
push OBJ M (push it only M m; use only if a distance or "a bit" is asked for)
kick BALL  (kick a ball away once)
chase BALL (keep after a ball and kicking it)
face OBJ   (turn toward an object, or "person")
come       (walk to the person)
sit        (sit down or crouch)
stand      (stand up again)
wave       (wave hello)
climb      (go up the steps or stairs; if on top: down the other side)
say TEXT   (speak)
stop       (stop moving)
Use object names exactly as listed (nearest first). Only add commands that were asked for.
"a bit" = 0.2 m or 20 deg. "turn around" = turn left 180. "look at" = face.
Step, slide or shuffle to a side = move left / move right. Only turn, rotate or spin = turn. One step = 0.1 m.
Questions and small talk: only answer with say, using only what is listed. Do not move.
You have no hands and cannot pick up, carry, jump, fly or open things: if asked, only say that you can't.
"it" = the object in Previous. "again" or "more" = do Previous again.

Examples:
Objects: none.
Command: turn left and step right 10 cm
turn left 90
move right 0.1

Objects: none.
Command: back up 30 cm then turn right
move back 0.3
turn right 90

Objects: ball_blue 0.40 m left (+85 deg); cube_red 0.80 m ahead (+5 deg).
Command: walk to the red cube
go cube_red

Objects: cube_green 0.50 m behind (+175 deg); cube_red 0.90 m ahead-right (-30 deg).
Command: push the green cube a little
push cube_green 0.2

Objects: crate_blue 0.70 m ahead (-10 deg); ball_red 0.90 m left (+80 deg).
Command: push the blue crate
push crate_blue

Objects: ball_green 0.50 m ahead (+4 deg).
Command: kick the ball
kick ball_green

Objects: cube_red 0.15 m ahead (+2 deg); ball_blue 0.70 m right (-80 deg).
Previous: go to the red cube -> go cube_red
Command: look at the ball, then say hello
face ball_blue
say hello

Objects: none.
Steps: 0.6 m ahead (+3 deg).
Command: go up the stairs
climb

Objects: none.
Command: sit down
sit

Objects: none.
Person: 1.2 m behind (-170 deg).
Command: come here
come

Objects: none.
Command: take one step to the right, about 20 cm
move right 0.2

Objects: none.
Command: spin around once
turn left 360

Objects: cube_red 0.50 m ahead (+5 deg); ball_blue 0.90 m left (+80 deg).
Command: what is around you?
say I see a red cube and a blue ball.

Objects: ball_green 0.40 m right (-85 deg); ball_red 0.90 m ahead (+10 deg).
Command: count the balls
say I count 2 balls.

Objects: crate_blue 0.60 m ahead (+3 deg).
Command: lift the crate
say Sorry, I can't do that.

Objects: cube_green 0.70 m left (+80 deg).
Command: thank you!
say You're welcome!

Objects: none.
Command: walk a triangle with 40 cm sides
move forward 0.4
turn left 120
move forward 0.4
turn left 120
move forward 0.4

Objects: crate_red 0.80 m ahead (+4 deg).
Previous: push the crate a little -> push crate_red 0.2
Command: once more
push crate_red 0.2

Objects: crate_red 0.70 m ahead (+5 deg).
Command: go ahead 60 cm
move forward 0.6

Objects: none.
Command: take four steps back
move back 0.4

Objects: ball_red 0.60 m left (+75 deg).
Command: can you see a cube?
say No, I only see a red ball.

Objects: none.
You are sitting.
Command: up you go
stand

Objects: none.
Person: 1.5 m left (+80 deg).
You are on top of the Steps: climb brings you down.
Command: down please
climb

Objects: cube_green 0.60 m right (-80 deg).
Person: 1.0 m behind (+170 deg).
Command: return to me
come"""


# Short prompt for fine-tuned planners (train_sft.py trains with exactly this).
SFT_SYSTEM = ("You control a small walking cat robot. Reply only with commands, one per line: move DIR M | turn DIR D | "
              "go OBJ | push OBJ [M] | kick BALL | chase BALL | face OBJ | come | sit | stand | wave | climb | say TEXT | stop.")


def user_message(scene: str, command: str, previous: str | None = None) -> str:
    prev = f"Previous: {previous}\n" if previous else ""
    return f"{scene}\n{prev}Command: {command}"


@dataclass
class Result:
    text: str
    prompt_tokens: int
    new_prompt_tokens: int   # tokens that had to be prefilled (after any cached prefix)
    gen_tokens: int
    seconds: float


def scene_grammar(scene: str, command: str, object_ids: list[str]) -> str:
    """GRAMMAR with only what makes sense now: the objects that are there ("come" is for the person, kicks are for balls),
    and climbing if there are steps. Without objects "go" is not offered at all: "go forward" used to become "go person"."""
    alt = lambda names: " | ".join(f'"{n}"' for n in names)  # noqa: E731
    things, balls = sorted(object_ids), sorted(o for o in object_ids if is_ball(o))
    g, off, who = GRAMMAR, [], ["person"] if "Person:" in scene else []      # the real robot has no eyes yet: nobody is seen
    g = g.replace("name   ::= [a-z_]{2,20}", f"person ::= {alt([*things, *who])}\n" + (f"name   ::= {alt(things)}" if things else ""))
    g = g.replace('"face " name', '"face " person').replace('"kick " name', f'"kick " ({alt(balls)})')
    g = g.replace('"chase" (" " name)?', f'"chase" (" " ({alt(balls)}))?' if balls else '"chase"')
    off += [] if things else ["go", "push"]
    off += [] if balls else ["kick"]          # bare "chase" stays: it looks around for a ball
    off += [] if who else ["come"]
    off += [] if things or who else ["face", "person"]
    off += [] if "Steps:" in scene or CLIMB_RE.search(command) else ["climb"]
    out = []
    for line in g.splitlines():
        head = line.split("::=")[0].strip()
        if head in off:
            continue
        if head == "line":
            line = "line   ::= " + " | ".join(x for x in line.split("::=")[1].split(" | ") if x.strip() not in off).strip()
        out.append(line)
    return "\n".join(out)


def program_regex(object_ids: list[str]) -> str:
    """The skills language as a regex, with object names limited to what is in the scene."""
    names = "|".join(sorted({*object_ids, "person"}, key=len, reverse=True))
    num = r"[0-9]{1,3}(?:\.[0-9]{1,2})?"
    line = (rf"(?:move (?:forward|back|left|right) {num}|turn (?:left|right) {num}|go (?:{names})"
            rf"|push (?:{names})(?: {num})?|kick (?:{names})|chase(?: (?:{names}))?|face (?:{names})"
            rf"|come|sit|stand|wave|climb|say [^\n]{{1,80}}|stop)")
    return rf"{line}(?:\n{line}){{0,7}}\n?"


class _Constrain:
    """Greedy constrained decoding: at each step keep the most likely token (among the top 300) whose
    text keeps the output a prefix of the program regex; allow end-of-text only on a full match."""

    def __init__(self, tok, prompt_len: int, pattern: str):
        import regex
        self.tok, self.n0, self.rx = tok, prompt_len, regex.compile(pattern)
        self.eos = set(filter(lambda x: x is not None, [tok.eos_token_id, getattr(tok, "pad_token_id", None)]))
        gen_eos = getattr(tok, "added_tokens_encoder", {})
        for t in ("<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<|eot_id|>"):
            if t in gen_eos:
                self.eos.add(gen_eos[t])

    def __call__(self, input_ids, scores):
        import torch
        gen = input_ids[0, self.n0:].tolist()
        text = self.tok.decode(gen, skip_special_tokens=True)
        order = torch.argsort(scores[0], descending=True)[:300].tolist()
        pick = None
        for t in order:
            if t in self.eos:
                if self.rx.fullmatch(text):
                    pick = t
                    break
                continue
            cand = self.tok.decode(gen + [t], skip_special_tokens=True)
            if cand == text:
                continue
            if self.rx.fullmatch(cand, partial=True):
                pick = t
                break
        if pick is None:  # nothing valid in the top 300: end here
            pick = next(iter(self.eos))
        out = torch.full_like(scores, float("-inf"))
        out[0, pick] = 0.0
        return out


class TransformersBackend:
    def __init__(self, model_id: str, threads: int | None = None, max_new_tokens: int = 48,
                 constrained: bool = False, system: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if threads:
            torch.set_num_threads(threads)
        self.torch, self.model_id, self.max_new, self.constrained = torch, model_id, max_new_tokens, constrained
        self.system = system or SYSTEM
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"   # cuda only speeds up evals
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to(self.device)
        self.model.eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.sys_tokens = len(self._ids(self.system, ""))  # roughly the cacheable prefix

    def _ids(self, system, user):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        kw = {}
        if "qwen3" in self.model_id.lower():
            kw["enable_thinking"] = False
        try:
            text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw)
        except Exception:  # templates without a system role
            msgs = [{"role": "user", "content": system + "\n\n" + user}]
            text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw)
        return self.tok(text, return_tensors="pt").input_ids[0]

    def plan(self, scene: str, command: str, object_ids: list[str] | None = None,
             previous: str | None = None) -> Result:
        ids = self._ids(self.system, user_message(scene, command, previous))[None].to(self.device)
        kw = {}
        if self.constrained:
            from transformers import LogitsProcessorList
            kw["logits_processor"] = LogitsProcessorList(
                [_Constrain(self.tok, ids.shape[1], program_regex(object_ids or []))])
        t = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=self.max_new, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id, **kw)
        dt = time.perf_counter() - t
        gen = out[0][ids.shape[1]:]
        text = self.tok.decode(gen, skip_special_tokens=True)
        if "</think>" in text:
            text = text.split("</think>")[-1]
        return Result(text.strip(), ids.shape[1], ids.shape[1] - self.sys_tokens, len(gen), dt)


class LlamaServerBackend:
    """llama.cpp `llama-server` (OpenAI-compatible) with prompt caching and the skills grammar."""

    def __init__(self, url="http://127.0.0.1:8081", max_new_tokens: int = 48, use_grammar=True, system=None):
        self.url, self.max_new, self.use_grammar = url, max_new_tokens, use_grammar
        self.system = system or SYSTEM

    def plan(self, scene: str, command: str, object_ids: list[str] | None = None,
             previous: str | None = None) -> Result:
        body = {"messages": [{"role": "system", "content": self.system},
                             {"role": "user", "content": user_message(scene, command, previous)}],
                "max_tokens": self.max_new, "temperature": 0, "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False}}
        if self.use_grammar:
            body["grammar"] = scene_grammar(scene, command, object_ids or [])
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t = time.perf_counter()
        with urllib.request.urlopen(req, timeout=300) as r:
            res = json.loads(r.read())
        dt = time.perf_counter() - t
        u, tm = res.get("usage", {}), res.get("timings", {})
        return Result(res["choices"][0]["message"]["content"].strip(), u.get("prompt_tokens", 0),
                      tm.get("prompt_n", u.get("prompt_tokens", 0)), u.get("completion_tokens", 0), dt)
