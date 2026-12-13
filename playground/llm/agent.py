#!/usr/bin/env python3
"""The on-board language agent, run against the playground (stands in for a robot-side daemon).

Loop: utterance -> scene summary from state -> small LLM plans a skills program (constrained) ->
parse -> execute step by step on the playground API -> report. Utterances come from the viewer's
"Talk to the robot" box (--listen) or from the terminal.

Default model: Qwen3.5-2B Q4_0 on llama.cpp (the chosen on-board candidate). If no llama-server is
answering at --server, the agent starts one itself from --gguf with 4 threads (the board has 4 cores).

    python3 playground/llm/agent.py --listen
    python3 playground/llm/agent.py --model Qwen/Qwen3.5-0.8B --listen   # transformers instead (dev)
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import subprocess
import sys
import time
import urllib.request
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


LLM_DIR = Path(os.environ.get("SOCCAT_LLM_DIR", "/home/kui/Desktop/soccat/llm"))
DEFAULT_GGUF = LLM_DIR / "models" / "Qwen3.5-2B-Q4_0.gguf"
LLAMA_SERVER = LLM_DIR / "llama.cpp" / "build" / "bin" / "llama-server"


def _healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=1) as r:
            return r.status == 200
    except Exception:
        return False


def ensure_server(url: str, gguf: Path, threads: int = 4) -> None:
    """Start llama-server on url's port with gguf unless one is already answering."""
    if _healthy(url):
        return
    port = url.rstrip("/").rsplit(":", 1)[-1]
    if not LLAMA_SERVER.exists() or not gguf.exists():
        sys.exit(f"no llama-server at {url} and cannot start one ({LLAMA_SERVER}, {gguf})")
    print(f"starting llama-server with {gguf.name} on port {port} ...", flush=True)
    proc = subprocess.Popen([str(LLAMA_SERVER), "-m", str(gguf), "-t", str(threads), "-c", "2048",
                             "--port", port, "--jinja", "-np", "1"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    atexit.register(proc.terminate)
    for _ in range(120):
        if _healthy(url):
            return
        if proc.poll() is not None:
            sys.exit("llama-server exited during start-up")
        time.sleep(0.5)
    sys.exit("llama-server did not become healthy in 60 s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="use transformers with this HF id / local checkpoint instead of llama.cpp")
    ap.add_argument("--sft", action="store_true", help="model is fine-tuned: use the short prompt")
    ap.add_argument("--server", default="http://127.0.0.1:8081", help="llama-server URL")
    ap.add_argument("--gguf", type=Path, default=DEFAULT_GGUF, help="model to start llama-server with if none is running")
    ap.add_argument("--threads", type=int, default=4, help="llama-server threads when started here")
    ap.add_argument("--api", default="http://127.0.0.1:8765", help="playground API")
    ap.add_argument("--listen", action="store_true", help="take utterances from the viewer's text box")
    ap.add_argument("--say", nargs="*", help="run these utterances and exit")
    a = ap.parse_args()
    system = SFT_SYSTEM if a.sft else None
    if a.model:
        be = TransformersBackend(a.model, constrained=True, system=system)
    else:
        ensure_server(a.server, a.gguf, a.threads)
        be = LlamaServerBackend(a.server, system=system)
    ex = PlaygroundExecutor(a.api)
    print(f"agent ready ({a.model or a.server}); playground {a.api}", flush=True)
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
