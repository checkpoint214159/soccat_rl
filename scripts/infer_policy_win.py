"""Windows launcher for scripts/infer_policy.py (same flags, same behaviour).

infer_policy.py reads keys from the terminal with termios/tty, which exist
only on Linux and macOS, so on Windows it dies at import. This launcher
leaves the upstream file untouched (no merge conflicts): it loads it with
placeholder termios/tty modules, swaps its TerminalInput for an msvcrt-based
reader, and calls its main().

    uv run scripts/infer_policy_win.py --walking policies/velstand.onnx --new-cmd-obs

Type the keys in the terminal, not the viewer window. On Linux/macOS it just
runs infer_policy.py as is.
"""

import _thread
import importlib.util
import queue
import sys
import threading
import types
from pathlib import Path

INFER_POLICY = Path(__file__).resolve().parent / "infer_policy.py"


class WinTerminalInput:
    """msvcrt twin of infer_policy.TerminalInput: same get_keys() contract.

    Arrow keys arrive as a prefix ('\\x00' or '\\xe0') then H/P/K/M; they are
    translated to "up"/"down"/"left"/"right", letters are lowercased. Ctrl+C is
    read as '\\x03' by getwch, so it is forwarded to the main thread.
    """

    _ARROWS = {"H": "up", "P": "down", "K": "left", "M": "right"}

    def __init__(self):
        self._queue = queue.Queue()
        self.enabled = sys.stdin.isatty()
        self._stop = threading.Event()

    def __enter__(self):
        if not self.enabled:
            print("WARNING: stdin is not a TTY, keyboard control disabled")
            return self
        threading.Thread(target=self._reader, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._stop.set()

    def _reader(self):
        import msvcrt

        while not self._stop.is_set():
            if not msvcrt.kbhit():
                self._stop.wait(0.02)
                continue
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                name = self._ARROWS.get(msvcrt.getwch())
                if name:
                    self._queue.put(name)
                continue
            if ch == "\x03":
                _thread.interrupt_main()
                return
            self._queue.put(ch.lower() if ch.isalpha() else ch)

    def get_keys(self):
        keys = []
        while True:
            try:
                keys.append(self._queue.get_nowait())
            except queue.Empty:
                return keys


def install_posix_tty_stubs():
    """Placeholder termios/tty so infer_policy.py imports on Windows. Only
    TerminalInput uses them, and the launcher replaces that class."""
    for name in ("termios", "tty"):
        sys.modules.setdefault(name, types.ModuleType(name))


def load_infer_policy():
    if sys.platform == "win32":
        install_posix_tty_stubs()
    spec = importlib.util.spec_from_file_location("infer_policy", INFER_POLICY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if sys.platform == "win32":
        mod.TerminalInput = WinTerminalInput
    return mod


if __name__ == "__main__":
    sys.exit(load_infer_policy().main())
