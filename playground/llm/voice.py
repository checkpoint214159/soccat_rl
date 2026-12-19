"""Voice input for the on-board agent (PROTOTYPE): microphone -> whisper.cpp -> the agent's inbox.

The microphone is read where the agent runs (on the robot it would be the board's own mic), with
PipeWire's pw-record or ALSA's arecord: 16 kHz mono 16-bit. Speech-to-text is whisper.cpp's
whisper-server (same family as llama.cpp, CPU-only, so the same path works on the RK3566), started here
if none is answering.

Modes, chosen in the viewer's "Voice" dropdown (the playground holds them; GET /mic):
  off      - the mic is closed.
  listen   - always listening: an energy voice-activity detector cuts each utterance (it starts when the
             level rises well above the background noise and ends after 0.8 s of quiet, max 10 s).
  hold     - push to talk: records only while the viewer's "Hold to talk" button is held down.
Every transcript goes to the playground as an utterance (the same inbox the text box feeds).
"""

from __future__ import annotations

import atexit
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
import wave
from pathlib import Path

import numpy as np

RATE, FRAME = 16000, 480            # 30 ms frames
LLM_DIR = Path(os.environ.get("SOCCAT_LLM_DIR", Path(__file__).resolve().parents[4] / "llm"))
WHISPER_DIR = LLM_DIR / "whisper.cpp"
WHISPER_SERVER = WHISPER_DIR / "build" / "bin" / "whisper-server"
DEFAULT_WHISPER_MODEL = WHISPER_DIR / "models" / "ggml-base.en.bin"
# whisper's usual inventions on silence / noise
JUNK = re.compile(r"^\W*(\[.*?\]|\(.*?\)|thank you\.?|thanks for watching\.?|you|bye\.?)?\W*$", re.I)


# ---------------------------------------------------------------------------------------------------
# Speech to text

def _post_json(url: str, body: dict, timeout=5) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


class WhisperServer:
    """Client for whisper.cpp's whisper-server (/inference, multipart WAV upload)."""

    def __init__(self, url="http://127.0.0.1:8082", model: Path = DEFAULT_WHISPER_MODEL, threads=4):
        self.url, self.model, self.threads = url.rstrip("/"), Path(model), threads

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/", timeout=1) as r:
                return r.status == 200
        except Exception:
            return False

    def ensure(self) -> None:
        if self.healthy():
            return
        if not WHISPER_SERVER.exists():
            raise RuntimeError(f"{WHISPER_SERVER} not built: cmake -B build && cmake --build build -j 4 "
                               f"--target whisper-server (in {WHISPER_DIR})")
        if not self.model.exists():
            raise RuntimeError(f"{self.model} missing: {WHISPER_DIR}/models/download-ggml-model.sh base.en")
        port = self.url.rsplit(":", 1)[-1]
        print(f"starting whisper-server with {self.model.name} on port {port} ...", flush=True)
        proc = subprocess.Popen([str(WHISPER_SERVER), "-m", str(self.model), "-t", str(self.threads),
                                 "--port", port, "-l", "en", "-nt"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        atexit.register(proc.terminate)
        for _ in range(120):
            if self.healthy():
                return
            if proc.poll() is not None:
                raise RuntimeError("whisper-server exited during start-up")
            time.sleep(0.5)
        raise RuntimeError("whisper-server did not answer in 60 s")

    def transcribe(self, pcm: np.ndarray) -> str:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(pcm.astype(np.int16).tobytes())
        boundary = uuid.uuid4().hex
        parts = []
        for k, v in (("temperature", "0.0"), ("response_format", "json")):
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="u.wav"\r\n'
                     f"Content-Type: audio/wav\r\n\r\n".encode() + buf.getvalue() + b"\r\n")
        parts.append(f"--{boundary}--\r\n".encode())
        req = urllib.request.Request(self.url + "/inference", data=b"".join(parts), method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            text = json.loads(r.read()).get("text", "")
        text = " ".join(text.split())
        return "" if JUNK.match(text) else text


# ---------------------------------------------------------------------------------------------------
# Microphone

class Mic:
    """Raw 16 kHz mono int16 frames from pw-record (PipeWire) or arecord (ALSA)."""

    def __init__(self):
        if shutil.which("pw-record"):
            cmd = ["pw-record", "--rate", str(RATE), "--channels", "1", "--format", "s16", "-"]
            # without --raw, newer versions wrap stdout in an .au container (other sample format): just noise to whisper
            if "--raw" in subprocess.run(["pw-record", "--help"], capture_output=True, text=True).stdout:
                cmd.insert(1, "--raw")
        elif shutil.which("arecord"):
            cmd = ["arecord", "-q", "-f", "S16_LE", "-r", str(RATE), "-c", "1", "-t", "raw"]
        else:
            raise RuntimeError("no pw-record or arecord to read the microphone")
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        atexit.register(self.close)

    def read(self) -> np.ndarray:
        b = self.proc.stdout.read(FRAME * 2)
        if not b:
            raise RuntimeError("microphone stream ended")
        return np.frombuffer(b, dtype=np.int16)

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()


class Segmenter:
    """Energy voice-activity detection with an adaptive noise floor."""

    def __init__(self, start_ratio=3.0, min_level=250.0, end_quiet_s=0.8, max_s=10.0, min_s=0.4, preroll_s=0.3):
        self.noise, self.start_ratio, self.min_level = 100.0, start_ratio, min_level
        self.end_quiet, self.max_frames = int(end_quiet_s * RATE / FRAME), int(max_s * RATE / FRAME)
        self.min_frames, self.pre = int(min_s * RATE / FRAME), int(preroll_s * RATE / FRAME)
        self.reset()

    def reset(self):
        self.buf, self.ring, self.loud, self.quiet, self.active = [], [], 0, 0, False

    def push(self, frame: np.ndarray):
        """Feed one frame; returns a finished utterance (int16 array) or None."""
        level = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
        speech = level > max(self.noise * self.start_ratio, self.min_level)
        if not self.active:
            self.noise = 0.95 * self.noise + 0.05 * level if not speech else self.noise
            self.ring = (self.ring + [frame])[-self.pre:]
            self.loud = self.loud + 1 if speech else 0
            if self.loud >= 3:
                self.active, self.buf, self.quiet = True, list(self.ring), 0
            return None
        self.buf.append(frame)
        self.quiet = 0 if speech else self.quiet + 1
        if self.quiet >= self.end_quiet or len(self.buf) >= self.max_frames:
            out = np.concatenate(self.buf) if len(self.buf) - self.quiet >= self.min_frames else None
            self.reset()
            return out
        return None


# ---------------------------------------------------------------------------------------------------

class VoiceInput(threading.Thread):
    """Follows the playground's voice mode and turns speech into utterances."""

    def __init__(self, api: str, stt: WhisperServer):
        super().__init__(daemon=True)
        self.api, self.stt = api.rstrip("/"), stt
        self.mic: Mic | None = None
        self.seg = Segmenter()

    def _mic_state(self) -> dict:
        try:
            with urllib.request.urlopen(self.api + "/mic", timeout=2) as r:
                return json.loads(r.read())
        except Exception:
            return {"mode": "off", "holding": False}

    def _status(self, text: str):
        try:
            _post_json(self.api + "/mic", {"status": text})
        except Exception:
            pass

    def _emit(self, pcm: np.ndarray):
        self._status("transcribing ...")
        t0 = time.time()
        try:
            text = self.stt.transcribe(pcm)
        except Exception as e:  # noqa: BLE001
            self._status(f"speech-to-text failed: {e}")
            return
        dt = time.time() - t0
        if not text:
            self._status(f"(heard nothing clear, {len(pcm) / RATE:.1f} s)")
            return
        self._status(f'heard "{text}" ({len(pcm) / RATE:.1f} s audio, {dt:.1f} s to transcribe)')
        _post_json(self.api + "/utter", {"text": text, "source": "voice"})

    def run(self):
        mode, rec, last_poll, st = "off", [], 0.0, {"mode": "off", "holding": False}
        while True:
            now = time.time()
            if now - last_poll > 0.1:
                st, last_poll = self._mic_state(), now
            if st.get("mode", "off") != mode:
                mode = st.get("mode", "off")
                self.seg.reset()
                rec = []
                if mode == "off" and self.mic:
                    self.mic.close()
                    self.mic = None
                self._status({"off": "voice off", "listen": "listening ...",
                              "hold": "hold the button and speak"}.get(mode, mode))
            if mode == "off":
                time.sleep(0.1)
                continue
            if self.mic is None:
                try:
                    self.mic = Mic()
                except RuntimeError as e:
                    self._status(str(e))
                    time.sleep(2.0)
                    continue
            frame = self.mic.read()
            if mode == "listen":
                utt = self.seg.push(frame)
                if utt is not None:
                    self._emit(utt)
                    self._status("listening ...")
            elif mode == "hold":
                if st.get("holding"):
                    if not rec:
                        self._status("recording ...")
                    rec.append(frame)
                elif rec:
                    pcm = np.concatenate(rec)
                    rec = []
                    if len(pcm) > 0.3 * RATE:
                        self._emit(pcm)
                    else:
                        self._status("too short; hold the button while you speak")


def start(api: str, url: str = "http://127.0.0.1:8082", model: Path = DEFAULT_WHISPER_MODEL, threads=4) -> VoiceInput:
    stt = WhisperServer(url, model, threads)
    stt.ensure()
    v = VoiceInput(api, stt)
    v.start()
    return v


if __name__ == "__main__":   # transcribe a WAV file: python3 voice.py file.wav
    stt = WhisperServer()
    stt.ensure()
    with wave.open(sys.argv[1]) as w:
        print(stt.transcribe(np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)))
