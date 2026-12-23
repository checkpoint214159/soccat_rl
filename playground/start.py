"""Start the whole playground with one command: the simulation and viewer, and if asked the language model and the
camera. Ctrl+C stops everything it started.

    python playground/start.py                          # no options: asks what to start
    python playground/start.py --listen                 # + the language model (type to it in the viewer)
    python playground/start.py --listen --voice         # + the microphone (Off / Always listening / Hold to talk)
    python playground/start.py --camera 0               # + the laptop camera (copy a person, see people)
    python playground/start.py --listen --camera 0 --copy --free-play
    python playground/start.py --listen --servo hd1910-feetech --seed 42   # anything else goes to run.py

Same names as before: --listen and --voice are agent.py's, --camera is mimic.py's. The camera program needs its own
Python with MediaPipe (README: "Copying a person"); found at $SOCCAT_LLM_DIR/mimic-venv, or give --mimic-python.
Logs: one file per program in --logs (default: a new folder in the system's temp directory), printed at the start.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
LLM_DIR = Path(os.environ.get("SOCCAT_LLM_DIR", HERE.parents[2] / "llm"))


@dataclass
class Plan:
    listen: bool = False
    voice: bool = False
    camera: int | None = None
    copy: bool = False
    free_play: bool = False
    run_args: list[str] = field(default_factory=list)
    mimic_python: Path | None = None
    planner: Path | None = None
    api_port: int = 8765
    port: int = 8080


def parse(argv: list[str]) -> Plan:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="Other options are passed to run.py "
                                 "(see python playground/run.py --help).")
    ap.add_argument("--listen", action="store_true", help="start the language model; type to it in the viewer")
    ap.add_argument("--voice", action="store_true", help="also the microphone (implies --listen)")
    ap.add_argument("--camera", type=int, nargs="?", const=0, default=None, metavar="N",
                    help="start the camera program on camera N (default 0)")
    ap.add_argument("--copy", action="store_true", help="start in copy mode (needs --camera): it copies the person")
    ap.add_argument("--free-play", action="store_true", help="start in free play (needs --listen)")
    ap.add_argument("--mimic-python", type=Path, default=None, help="Python with MediaPipe for the camera program")
    ap.add_argument("--planner", type=Path, default=None, metavar="GGUF",
                    help="another language model file (default: the fine-tuned planner v2 if present); implies --listen")
    a, rest = ap.parse_known_args(argv)
    if a.copy and a.camera is None:
        ap.error("--copy needs --camera")
    if a.copy and a.free_play:
        ap.error("--copy and --free-play cannot be on together")
    p = Plan(listen=a.listen or a.voice or a.free_play or a.planner is not None, voice=a.voice, planner=a.planner, camera=a.camera, copy=a.copy,
             free_play=a.free_play, run_args=rest, mimic_python=a.mimic_python)
    p.port, p.api_port = _port(rest, "--port", 8080), _port(rest, "--api-port", 8765)
    return p


def _port(args: list[str], flag: str, default: int) -> int:
    for i, x in enumerate(args):
        if x == flag and i + 1 < len(args):
            return int(args[i + 1])
        if x.startswith(flag + "="):
            return int(x.split("=", 1)[1])
    return default


def ask(inp=input, out=print) -> Plan:
    """No options given: ask. Enter takes the default (capital letter)."""
    def yes(q, default=False):
        while True:
            r = inp(f"{q} [{'Y/n' if default else 'y/N'}] ").strip().lower()
            if not r:
                return default
            if r in ("y", "yes", "n", "no"):
                return r.startswith("y")
            out("  please answer y or n")
    out("SoCCat playground. Press Enter for the default.")
    p = Plan()
    p.listen = yes("Start the language model (type commands to the robot)?", True)
    p.voice = p.listen and yes("  Use the microphone too?")
    if yes("Use the camera (the robot copies a person and sees people)?"):
        r = inp("  Which camera number? [0] ").strip()
        p.camera = int(r) if r.isdigit() else 0
        p.copy = yes("  Start copying the person right away?")
    p.free_play = p.listen and not p.copy and yes("Start in free play (it plays by itself)?")
    return p


def commands(p: Plan, py: str = sys.executable) -> list[tuple[str, list[str]]]:
    api = f"http://127.0.0.1:{p.api_port}"
    cmds = [("playground", [py, str(HERE / "run.py"), *p.run_args])]
    if p.listen:
        cmds.append(("language model", [py, str(HERE / "llm" / "agent.py"), "--listen", "--api", api,
                                         *(["--voice"] if p.voice else []),
                                         *(["--gguf", str(p.planner), "--sft"] if p.planner else [])]))
    if p.camera is not None:
        cmds.append(("camera", [str(mimic_python(p)), "-I", str(HERE / "mimic.py"), "--camera", str(p.camera),
                                "--api", api]))
    return cmds


def mimic_python(p: Plan) -> Path:
    exe = p.mimic_python or LLM_DIR / "mimic-venv" / "bin" / "python"
    if not Path(exe).exists():
        sys.exit(f"no Python for the camera at {exe}: set it up as in playground/README.md (\"Copying a person\"), "
                 "or give --mimic-python")
    return Path(exe)


def _get(url, timeout=1.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def _post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read() or b"{}")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    p = ask() if not argv and sys.stdin.isatty() else parse(argv)
    api = f"http://127.0.0.1:{p.api_port}"
    try:
        _get(api + "/state")
        sys.exit(f"a playground is already running on {api}: stop it first (or give --api-port and --port)")
    except OSError:
        pass
    plan = commands(p)                                   # fails early if the camera's Python is missing
    logs = Path(tempfile.mkdtemp(prefix="soccat-playground-"))
    print(f"logs: {logs}")
    procs: list[tuple[str, subprocess.Popen]] = []

    def start(name, cmd):
        f = open(logs / f"{name.replace(' ', '-')}.log", "w")
        # its own process group, so stopping it also stops what it started (the agent's llama-server)
        procs.append((name, subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE.parent,
                                             env={**os.environ, "PYTHONUNBUFFERED": "1"}, start_new_session=True)))
        print(f"started {name}", flush=True)

    def stop_all():
        for name, pr in reversed(procs):
            if pr.poll() is None:
                os.killpg(pr.pid, signal.SIGTERM)
        deadline = time.time() + 10
        for name, pr in reversed(procs):
            try:
                pr.wait(max(0.1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                os.killpg(pr.pid, signal.SIGKILL)
        print("stopped everything", flush=True)

    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    try:
        start(*plan[0])
        t0 = time.time()
        while True:
            if procs[0][1].poll() is not None:
                print(f"the playground stopped while starting; see {logs / 'playground.log'}")
                return 1
            try:
                _get(api + "/state"); break
            except OSError:
                if time.time() - t0 > 180:
                    print("the playground did not answer within 3 minutes"); return 1
                time.sleep(0.5)
        print(f"viewer: http://127.0.0.1:{p.port}   API: {api}", flush=True)
        for name, cmd in plan[1:]:
            start(name, cmd)
        if p.copy:
            _post(api + "/mimic", {"on": True}); print("copy mode on")
        if p.free_play:
            _post(api + "/free_play", {"enabled": True}); print("free play on")
        print("Ctrl+C stops everything.", flush=True)
        while True:
            for name, pr in procs:
                if pr.poll() is not None:
                    log = logs / f"{name.replace(' ', '-')}.log"
                    tail = log.read_text().strip().splitlines()[-3:]
                    print(f"{name} stopped (exit {pr.returncode}); last lines of {log}:", *tail, sep="\n  ")
                    if name == "playground":
                        return 1
                    procs.remove((name, pr)); break
            time.sleep(1)
    except KeyboardInterrupt:
        return 0
    finally:
        stop_all()


if __name__ == "__main__":
    sys.exit(main())
