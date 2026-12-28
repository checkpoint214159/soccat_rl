#!/usr/bin/env python3
"""The on-board language agent, run against the playground (stands in for a robot-side daemon).

Loop: utterance -> scene summary from state -> small LLM plans a skills program (constrained) ->
parse -> execute step by step on the playground API -> report. Utterances come from the viewer's
"Talk to the robot" box (--listen) or from the terminal.

Default model: the fine-tuned planner (planner-2b-v2-Q4_0.gguf, Qwen3.5-2B) on llama.cpp if it is in the models
folder, else the untuned Qwen3.5-2B Q4_0 (--base forces that). If no llama-server is
answering at --server, the agent starts one itself from --gguf with 4 threads (the board has 4 cores).

    python3 playground/llm/agent.py --listen
    python3 playground/llm/agent.py --voice               # + microphone (whisper.cpp), mode set in the viewer
    python3 playground/llm/agent.py --model Qwen/Qwen3.5-0.8B --listen   # transformers instead (dev)
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from free_play import FreePlay  # noqa: E402
from planner import SFT_SYSTEM, LlamaServerBackend, TransformersBackend  # noqa: E402
from skills import DONT_STOP_RE, ParseError, PlaygroundExecutor, check_plan, parse, scene_summary  # noqa: E402


MEMORY: dict = {}   # the previous command and its program, so "it" / "there" / "again" can be resolved


STOP_ONLY = re.compile(r"^\W*(?:(?:ok|okay|hey|please|now|no|robot|cat)\W+)*(?:stop|halt|freeze|whoa|enough|that'?s enough)"
                       r"(?:\W+(?:it|that|this|there|now|right|please|pushing|moving|walking|going|turning|the|robot|cat|"
                       r"crate|box|cube|ball|big|small|red|blue|green|yellow|purple|orange))*\W*$", re.I)


FREE_PLAY = re.compile(r"\b(do (your|ur) own thing|free play|do (whatever|what|anything) you (want|like|feel like)|entertain yourself|"
                       r"(go|you can) (and )?play|play (by|on) your(self| own)|have fun|go explore|explore on your own)\b", re.I)


def handle(be, ex: PlaygroundExecutor, utterance: str, log=print) -> dict:
    st = ex.state()
    if "error" in st:
        log(f"playground not reachable: {st['error']}")
        return {"ok": False}
    low = utterance.lower()
    if STOP_ONLY.match(utterance):      # the playground already stopped when it heard this; no need to plan
        ex._call("POST", "/stop", {})
        ex._call("POST", "/say", {"text": "OK, I stopped."})
        log(f'> "{utterance}"  stopped')
        return {"ok": True, "plan": "stop"}
    if FREE_PLAY.search(utterance) and not re.search(r"\b(don'?t|stop|no)\b", low):
        ex._call("POST", "/free_play", {"enabled": True})
        ex._call("POST", "/say", {"text": "Yay, play time! Say stop when I should stop."})
        log(f'> "{utterance}"  free play on')
        return {"ok": True, "plan": "free play"}
    stops = st.get("stops")
    # copying a person is a mode, not a plan: handled before the planner (playground/mimic.py does the work)
    if re.search(r"\b(stop|don'?t|quit)\b.*\b(copy|copying|mimic|mimicking|imitat\w*)\b", low):
        ex._call("POST", "/mimic", {"on": False})
        ex._call("POST", "/agent_note", {"text": "robot says: OK, I stopped copying you"})
        log("  mimic off")
        return {"ok": True}
    if re.search(r"\b(copy|mimic|imitate|mirror|do what i do)\b", low):
        ex._call("POST", "/mimic", {"on": True})
        ex._call("POST", "/agent_note", {"text": "robot says: OK, I'll copy your arms and head"})
        log("  mimic on (needs playground/mimic.py running with a camera)")
        return {"ok": True}
    if st["robot"]["fallen"]:   # let the robot get up by itself if it can, else stand it back up
        t_end = time.time() + 40.0
        while st["robot"]["fallen"] and (st["robot"].get("getting_up") or time.time() < t_end - 37.0) \
                and time.time() < t_end:
            time.sleep(0.5)
            st = ex.state()
        if st["robot"]["fallen"]:
            ex._call("POST", "/reset", {})
            st = ex.state()
    if st.get("perception") == "eye":   # it only knows what it has seen: look first if a named thing is unknown
        words = set(utterance.lower().replace(",", " ").split())
        colours = {"red", "blue", "green", "yellow", "purple", "orange"} & words
        kinds = {"cube", "ball", "box", "block", "crate"} & words
        known = " ".join(o["id"] for o in st["objects"])
        if any(c not in known for c in colours) or (kinds and not st["objects"]):
            log("  (looking around first: I have not seen that yet)")
            ex._call("POST", "/agent_note", {"text": "looking around first"})
            ex._call("POST", "/look_around", {"turns": 1.0, "wait": True, "timeout": 40}, timeout=60)
            st = ex.state()
    scene = scene_summary(st)
    ids = [o["id"] for o in sorted(st["objects"], key=lambda o: o["relative_to_robot"]["distance_m"])]   # nearest first
    r = be.plan(scene, utterance, ids, previous=MEMORY.get("last"))
    log(f'> "{utterance}"  [{r.new_prompt_tokens} new prompt tok, {r.gen_tokens} gen tok, {r.seconds:.2f} s]')
    log("  plan: " + r.text.replace("\n", " | "))
    ex._call("POST", "/agent_note", {"text": f'heard "{utterance}" -> {r.text.replace(chr(10), " | ")}'})
    try:
        steps = check_plan(utterance, parse(r.text, ids), ids)
    except ParseError as e:
        log(f"  could not parse the plan: {e}")
        ex._call("POST", "/say", {"text": "Sorry, I didn't get that."})
        return {"ok": False, "plan": r.text, "error": str(e)}
    MEMORY["last"] = f"{utterance} -> " + " | ".join(str(x).replace(chr(10), " | ") for x in steps)
    ok, notes = ex.run(steps, log=log, stops=stops, dont_stop=bool(DONT_STOP_RE.search(utterance)))
    if not ok and "cancelled: " not in notes[-1]:   # told to stop or given something else to do: not a failure
        ex._call("POST", "/say", {"text": "I couldn't finish that."})
    return {"ok": ok, "plan": r.text, "notes": notes, "seconds_planning": r.seconds}


LLM_DIR = Path(os.environ.get("SOCCAT_LLM_DIR", Path(__file__).resolve().parents[4] / "llm"))
BASE_GGUF = LLM_DIR / "models" / "Qwen3.5-2B-Q4_0.gguf"
# The fine-tuned planner (hf_sft_job.py; private repo MicroSoCCat/soccat-planner-2b-v2) is the default when it is
# there; without it, the base model with the long prompt.
TUNED_GGUF = LLM_DIR / "models" / "planner-2b-v2-Q4_0.gguf"
DEFAULT_GGUF = TUNED_GGUF if TUNED_GGUF.exists() else BASE_GGUF
LLAMA_SERVER = LLM_DIR / "llama.cpp" / "build" / "bin" / "llama-server"


def _healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=1) as r:
            return r.status == 200
    except Exception:
        return False


def gpu_server() -> Path | None:
    """The newest official Vulkan build of llama.cpp unpacked under LLM_DIR/vulkan*/ (about twice as fast on a laptop iGPU)."""
    found = sorted(LLM_DIR.glob("vulkan*/*/llama-server"), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def ensure_server(url: str, gguf: Path, threads: int = 4, cpu: bool = False) -> None:
    """Start llama-server on url's port with gguf unless one is already answering: on the GPU if a Vulkan build is there,
    else (or if that fails) on the CPU."""
    if _healthy(url):
        return
    port = url.rstrip("/").rsplit(":", 1)[-1]
    if not gguf.exists():
        sys.exit(f"no llama-server at {url} and no model to start one with ({gguf})")
    gpu = None if cpu else gpu_server()
    for exe, extra, where in ((gpu, ["-ngl", "99"], "GPU"), (LLAMA_SERVER, [], "CPU")):
        if exe is None or not exe.exists():
            continue
        print(f"starting llama-server with {gguf.name} on port {port} ({where}) ...", flush=True)
        env = {**os.environ, "LD_LIBRARY_PATH": str(exe.parent)} if exe == gpu else None
        # cwd: llama.cpp also loads backends from the working directory
        proc = subprocess.Popen([str(exe), "-m", str(gguf.resolve()), "-t", str(threads), "-c", "2048",
                                 "--port", port, "--jinja", "-np", "1", *extra], env=env, cwd=exe.parent,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        atexit.register(proc.terminate)
        for _ in range(120):
            if _healthy(url):
                return
            if proc.poll() is not None:
                break
            time.sleep(0.5)
        proc.terminate()
        proc.wait()
        print(f"  llama-server did not start on the {where}", flush=True)
    sys.exit(f"could not start llama-server ({LLAMA_SERVER})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="use transformers with this HF id / local checkpoint instead of llama.cpp")
    ap.add_argument("--sft", action="store_true", help="model is fine-tuned: use the short prompt "
                    "(automatic for a planner-*.gguf)")
    ap.add_argument("--base", action="store_true", help="use the untuned Qwen3.5-2B with the long prompt")
    ap.add_argument("--server", default="http://127.0.0.1:8081", help="llama-server URL")
    ap.add_argument("--gguf", type=Path, default=DEFAULT_GGUF, help="model to start llama-server with if none is running")
    ap.add_argument("--threads", type=int, default=4, help="llama-server threads when started here")
    ap.add_argument("--cpu", action="store_true", help="run the language model on the CPU even if a GPU build is there")
    ap.add_argument("--api", default="http://127.0.0.1:8765", help="playground API")
    ap.add_argument("--listen", action="store_true", help="take utterances from the viewer's text box")
    ap.add_argument("--say", nargs="*", help="run these utterances and exit")
    ap.add_argument("--voice", action="store_true",
                    help="microphone input (mode chosen in the viewer: off / always listening / hold to talk); "
                         "needs whisper.cpp's whisper-server")
    ap.add_argument("--whisper-model", type=Path, default=None, help="ggml whisper model (default base.en)")
    a = ap.parse_args()
    if a.base:
        a.gguf = BASE_GGUF
    a.sft = a.sft or (not a.base and a.gguf.name.startswith("planner-"))
    print(f"[agent] model {a.gguf.name}" + (" (fine-tuned, short prompt)" if a.sft else ""), flush=True)
    system = SFT_SYSTEM if a.sft else None
    if a.model:
        be = TransformersBackend(a.model, constrained=True, system=system)
    else:
        ensure_server(a.server, a.gguf, a.threads, a.cpu)
        be = LlamaServerBackend(a.server, system=system)
    ex = PlaygroundExecutor(a.api)
    if a.voice:
        a.listen = True   # transcripts arrive through the same inbox as the viewer's text box
        import voice
        try:
            voice.start(a.api, model=a.whisper_model or voice.DEFAULT_WHISPER_MODEL)
            ex._call("POST", "/mic", {"status": "voice ready; pick a mode"})
            print("voice input ready (choose the mode in the viewer's Talk to the robot panel)", flush=True)
        except RuntimeError as e:
            print(f"voice input unavailable: {e}", flush=True)
            ex._call("POST", "/mic", {"status": f"voice unavailable: {e}"})
    print(f"agent ready ({a.model or a.server}); playground {a.api}", flush=True)
    if a.say:
        for u in a.say:
            print(json.dumps(handle(be, ex, u)), flush=True)
        return
    if a.listen:
        play = FreePlay(None if a.model else a.server, ex)
        while True:
            msg = ex._call("POST", "/inbox", {})
            if msg.get("text"):
                handle(be, ex, msg["text"])
                if ex.state().get("free_play"):          # go on playing where that took it, not back where it began
                    ex._call("POST", "/free_play", {"enabled": True})
                play.human_spoke()
            elif play.tick() is None:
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
