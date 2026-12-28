#!/usr/bin/env python3
"""Score a planner model on commands.jsonl (offline: no simulator needed).

    uv run --with transformers --with accelerate python playground/llm/eval_planner.py Qwen/Qwen2.5-0.5B-Instruct
    ... eval_planner.py --server http://127.0.0.1:8080      # a llama.cpp llama-server

A program counts as correct when it matches one expected program step for step: same verbs and
objects; numbers within tolerance (turn +-25 deg, move +-max(8 cm, 30 %), push +-max(10 cm, 50 %));
'*' matches anything.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from planner import SFT_SYSTEM, LlamaServerBackend, TransformersBackend  # noqa: E402
from skills import ParseError, check_plan, parse, scene_summary  # noqa: E402


def synthetic_state(case: dict) -> dict:
    objs = [{"id": i, "relative_to_robot": {"forward_m": f, "left_m": l, "distance_m": math.hypot(f, l)}}
            for i, f, l in case.get("objects", [])]
    st = {"objects": objs, "steps": case.get("steps"), "robot": {"posture": case.get("posture", "stand")}}
    if "person" in case:
        f, l = case["person"]
        st["camera"] = {"camera_relative_to_robot": {"forward_m": f, "left_m": l, "distance_m": math.hypot(f, l)}}
    return st


def _num_ok(verb, i, got, exp):
    if verb == "turn":
        return abs(got - exp) <= 25
    if verb == "move":
        return abs(got - exp) <= max(0.08, 0.3 * abs(exp))
    if verb == "push":
        return abs(got - exp) <= max(0.1, 0.5 * abs(exp))
    return got == exp


def normalise(steps, st):
    """Rewrite equivalent programs to canonical form: 'go X' right before 'push X' is what push does
    anyway; 'turn D' with D the bearing of an object / the person is 'face' it."""
    out = []
    for i, s in enumerate(steps):
        if s.verb == "go" and i + 1 < len(steps) and steps[i + 1].verb == "push" and steps[i + 1].args[0] == s.args[0]:
            continue
        if s.verb == "turn" and i == 0:
            targets = [(o["id"], o["relative_to_robot"]) for o in st["objects"]]
            if "camera" in st:
                targets.append(("person", st["camera"]["camera_relative_to_robot"]))
            for name, rel in targets:
                b = math.degrees(math.atan2(rel["left_m"], rel["forward_m"]))
                if abs(s.args[0] - b) <= 10 and abs(b) > 25:
                    s = type(s)("face", [name])
                    break
        out.append(s)
    return out


def matches(steps, expected: list[str]) -> bool:
    if len(steps) != len(expected):
        return False
    for s, e in zip(steps, expected):
        ev, *ea = e.split()
        if s.verb != ev:
            return False
        if ev == "say":
            if ea and ea[0].startswith("~"):                 # say ~a|b: the answer must mention a or b
                if not re.search(" ".join(ea)[1:], s.args[0], re.I):
                    return False
                continue
            if ea != ["*"] and s.args[0] != " ".join(ea):
                return False
            continue
        if ea == ["*"]:
            continue
        if any(x != "*" for x in ea[len(s.args):]):    # a distance was asked for but not given
            return False
        for i, (g, x) in enumerate(zip(s.args, ea)):
            if x == "*":
                continue
            if isinstance(g, str):
                if g != x:
                    return False
            elif not _num_ok(ev, i, g, float(x)):
                return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help="Hugging Face model id (transformers backend)")
    ap.add_argument("--server", help="llama-server URL instead of transformers")
    ap.add_argument("--no-grammar", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--constrained", action="store_true", help="grammar-constrained decoding (transformers)")
    ap.add_argument("--sft", action="store_true", help="use the short fine-tuned-model prompt (planner.SFT_SYSTEM)")
    ap.add_argument("--cases", default=str(HERE / "commands.jsonl"))
    ap.add_argument("--no-state", action="store_true", help="do not tell the model that it is sitting")
    ap.add_argument("--system", help="file with a system prompt to try instead of planner.SYSTEM")
    ap.add_argument("--out", default=None, help="write per-case results as JSON")
    a = ap.parse_args()
    be = LlamaServerBackend(a.server, use_grammar=not a.no_grammar, system=Path(a.system).read_text() if a.system else SFT_SYSTEM if a.sft else None) if a.server else TransformersBackend(a.model, a.threads, constrained=a.constrained,
                                                                                      system=SFT_SYSTEM if a.sft else None)
    name = (a.server or a.model) + (" +constrained" if a.constrained or (a.server and not a.no_grammar) else "")
    cases = [json.loads(l) for l in open(a.cases) if l.strip()]
    rows, n_ok, n_valid = [], 0, 0
    for c in cases:
        st = synthetic_state(c)
        if a.no_state:
            st["robot"] = {}
        scene = scene_summary(st)
        ids = [o["id"] for o in sorted(st["objects"], key=lambda o: o["relative_to_robot"]["distance_m"])]
        r = be.plan(scene, c["cmd"], ids, previous=c.get("previous"))
        try:
            steps = check_plan(c["cmd"], parse(r.text, ids), ids)
            norm = normalise(steps, st)
            valid, ok, err = True, any(matches(steps, e) or matches(norm, e) for e in c["expect"]), ""
        except ParseError as e:
            valid, ok, err, steps = False, False, str(e), []
        n_ok += ok
        n_valid += valid
        rows.append({"cmd": c["cmd"], "out": r.text, "ok": ok, "valid": valid, "err": err,
                     "prompt_tokens": r.prompt_tokens, "new_prompt_tokens": r.new_prompt_tokens,
                     "gen_tokens": r.gen_tokens, "s": round(r.seconds, 3)})
        mark = "ok  " if ok else ("bad " if valid else "INV ")
        print(f"{mark} {c['cmd'][:44]:44s} -> {r.text.replace(chr(10), ' | ')[:70]}", flush=True)
    n = len(cases)
    avg = lambda k: sum(r[k] for r in rows) / n  # noqa: E731
    print(f"\n{name}: correct {n_ok}/{n} ({100 * n_ok / n:.0f}%), valid {n_valid}/{n}, "
          f"prompt {avg('prompt_tokens'):.0f} tok (new {avg('new_prompt_tokens'):.0f}), "
          f"gen {avg('gen_tokens'):.1f} tok, {avg('s'):.2f} s/cmd on this machine"
          + (f", {getattr(be, 'n_params', 0) / 1e6:.0f}M params" if hasattr(be, "n_params") else ""))
    if a.out:
        Path(a.out).write_text(json.dumps({"model": name, "correct": n_ok, "n": n, "valid": n_valid, "rows": rows},
                                          indent=1))


if __name__ == "__main__":
    main()
