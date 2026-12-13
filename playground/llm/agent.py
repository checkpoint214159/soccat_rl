#!/usr/bin/env python3
"""The on-board language agent, run against the playground (stands in for a robot-side daemon).

Loop: utterance -> scene summary from state -> small LLM plans a skills program (constrained) ->
parse -> execute step by step on the playground API -> report. Utterances come from the viewer's
"Talk to the robot" box (--listen) or from the terminal.

    uv run --no-project --python 3.12 --with torch --with transformers --with regex \
        python playground/llm/agent.py --model Qwen/Qwen3.5-0.8B --listen
    ... --server http://127.0.0.1:8081      # a llama.cpp llama-server instead of transformers
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from planner import SFT_SYSTEM, LlamaServerBackend, TransformersBackend  # noqa: E402
from skills import ParseError, PlaygroundExecutor, parse, scene_summary  # noqa: E402


MEMORY: dict = {}   # the previous command and its program, so "it" / "there" / "again" can be resolved


def handle(be, ex: PlaygroundExecutor, utterance: str, log=print) -> dict:
    st = ex.state()
    if "error" in st:
        log(f"playground not reachable: {st['error']}")
        return {"ok": False}
    if st["robot"]["fallen"]:
        ex._call("POST", "/reset", {})
        st = ex.state()
    scene = scene_summary(st)
    ids = [o["id"] for o in st["objects"]]
    r = be.plan(scene, utterance, ids, previous=MEMORY.get("last"))
    log(f'> "{utterance}"  [{r.new_prompt_tokens} new prompt tok, {r.gen_tokens} gen tok, {r.seconds:.2f} s]')
    log("  plan: " + r.text.replace("\n", " | "))
    ex._call("POST", "/agent_note", {"text": f'heard "{utterance}" -> {r.text.replace(chr(10), " | ")}'})
    try:
        steps = parse(r.text, ids)
    except ParseError as e:
        log(f"  could not parse the plan: {e}")
        ex._call("POST", "/say", {"text": "Sorry, I didn't get that."})
        return {"ok": False, "plan": r.text, "error": str(e)}
    MEMORY["last"] = f"{utterance} -> " + " | ".join(str(x).replace(chr(10), " | ") for x in steps)
    ok, notes = ex.run(steps, log=log)
    if not ok:
        ex._call("POST", "/say", {"text": "I couldn't finish that."})
    return {"ok": ok, "plan": r.text, "notes": notes, "seconds_planning": r.seconds}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B", help="HF id or local fine-tuned checkpoint")
    ap.add_argument("--sft", action="store_true", help="model is fine-tuned: use the short prompt")
    ap.add_argument("--server", help="llama-server URL (overrides --model)")
    ap.add_argument("--api", default="http://127.0.0.1:8765", help="playground API")
    ap.add_argument("--listen", action="store_true", help="take utterances from the viewer's text box")
    ap.add_argument("--say", nargs="*", help="run these utterances and exit")
    a = ap.parse_args()
    be = LlamaServerBackend(a.server) if a.server else TransformersBackend(
        a.model, constrained=True, system=SFT_SYSTEM if a.sft else None)
    ex = PlaygroundExecutor(a.api)
    print(f"agent ready ({a.server or a.model}); playground {a.api}", flush=True)
    if a.say:
        for u in a.say:
            print(json.dumps(handle(be, ex, u)), flush=True)
        return
    if a.listen:
        while True:
            msg = ex._call("POST", "/inbox", {})
            if msg.get("text"):
                handle(be, ex, msg["text"])
            else:
                time.sleep(0.2)
    while True:
        try:
            u = input("you> ").strip()
        except EOFError:
            break
        if u:
            handle(be, ex, u)


if __name__ == "__main__":
    main()
