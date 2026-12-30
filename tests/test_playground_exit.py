"""The playground's render and perception threads stop cleanly: no crash in GL or torch when the interpreter exits."""
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "playground"))
pytest.importorskip("mujoco")

from policies import PolicyRegistry  # noqa: E402

POLICIES = ROOT / "playground" / "policies_v15.json"
if not PolicyRegistry(POLICIES).specs:
    pytest.skip("the trained models are not here", allow_module_level=True)

# exits while another thread keeps the render thread busy: without SimCore.close() at exit about 4 in 5 runs segfault
SCRIPT = f"""
import sys, threading
from pathlib import Path
sys.path.insert(0, {str(ROOT / "playground")!r})
from policies import PolicyRegistry
from sim import SimCore
sim = SimCore(PolicyRegistry(Path({str(POLICIES)!r})), seed=0, firm_floor=True)
sim.perception_mode = "eye"
sim.eye_rgbd()
def look():
    try:
        while True:
            sim.eye_rgbd()
    except RuntimeError:   # closed
        pass
threading.Thread(target=look, daemon=True).start()
threading.Event().wait(0.5)
print("rendered", flush=True)
"""


def test_exit_while_rendering_does_not_crash():
    procs = [subprocess.Popen([sys.executable, "-c", SCRIPT], cwd=ROOT, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(2)]
    try:
        for p in procs:
            out, err = p.communicate(timeout=60)
            assert "rendered" in out, err[-2000:]
            assert p.returncode == 0, (p.returncode, err[-2000:])
    finally:
        for p in procs:
            p.kill()


def test_close_stops_the_workers_and_can_be_repeated():
    from sim import SimCore

    before = set(threading.enumerate())
    sim = SimCore(PolicyRegistry(POLICIES), seed=0, firm_floor=True)
    sim.eye_rgbd(64, 48)
    assert len(set(threading.enumerate()) - before) == 2
    sim.close()
    sim.close()
    assert not sim._render_thread.is_alive() and not sim._perception_thread.is_alive()
    with pytest.raises(RuntimeError, match="closed"):
        sim.eye_rgbd(64, 48)
