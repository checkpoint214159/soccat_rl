#!/usr/bin/env python3
"""SoCCat interactive playground.

    uv run playground/run.py                       # browser viewer on http://127.0.0.1:8080, API on :8765
    uv run playground/run.py --viewer native       # MuJoCo's own window (arrow keys drive; keys are shown in it)
    uv run playground/run.py --viewer none         # headless: API only

Then let an LLM drive it through the MCP server (see playground/README.md).
"""

import argparse
import os
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--viewer", choices=["viser", "native", "none"], default="viser")
    ap.add_argument("--policy", default=None, help="policy name (default: policies.json 'default')")
    ap.add_argument("--robot", default="soccat@v1.5", help="robot model: soccat@v1.5 (default) or soccat@v1.4")
    ap.add_argument("--policies", default=None,
                    help="policy list (default: policies_v15.json for v1.5, policies.json for v1.4)")
    ap.add_argument("--policy-dir", action="append", default=[], help="also offer every *.onnx in this dir")
    ap.add_argument("--plastic-gears", action="store_true", help="all-plastic XL330 servos")
    ap.add_argument("--servo", default="xl330", choices=["xl330", "hd1910-feetech", "hd1910-luwu"],
                    help="motor model: XL330 (trained on) or one of two public fits of the Feetech HD-1910")
    ap.add_argument("--servo-kp", type=float, default=None,
                    help="HD-1910 firmware P (default: as stiff as the XL330 at its trained gain)")
    ap.add_argument("--mass-kg", type=float, default=None, help="scale the robot to this weight (e.g. 1.15 = hat)")
    ap.add_argument("--soft-floor", action="store_true",
                    help="MuJoCo's default foam-like contacts instead of the firm ones (half the physics cost)")
    ap.add_argument("--vin", type=float, default=7.4)
    ap.add_argument("--port", type=int, default=8080, help="viewer port")
    ap.add_argument("--api-port", type=int, default=8765)
    ap.add_argument("--detector", choices=["color", "yolo-world"], default="color",
                    help="eye detector: colour blobs (default) or optional YOLO-World")
    ap.add_argument("--yolo-queries", default=None,
                    help="comma-separated YOLO-World text queries, e.g. 'red cube,blue ball'")
    ap.add_argument("--yolo-conf", type=float, default=0.10)
    ap.add_argument("--yolo-imgsz", type=int, default=1280)
    args = ap.parse_args()

    if args.viewer != "native":
        os.environ.setdefault("MUJOCO_GL", "egl")   # offscreen images for the LLM

    from api import serve
    from policies import PolicyRegistry
    from sim import SimCore

    if args.policies is None:
        args.policies = str(HERE / ("policies.json" if args.robot.endswith("v1.4") else "policies_v15.json"))
    reg = PolicyRegistry(Path(args.policies), [Path(p) for p in args.policy_dir])
    if not reg.names():
        sys.exit("no policies found (check playground/policies.json paths or pass --policy-dir)")
    queries = [q.strip() for q in args.yolo_queries.split(",")] if args.yolo_queries else None
    sim = SimCore(reg, args.policy, plastic_gears=args.plastic_gears, vin=args.vin, mass_kg=args.mass_kg,
                  robot=args.robot, firm_floor=not args.soft_floor, servo=args.servo, servo_kp=args.servo_kp,
                  detector=args.detector, yolo_queries=queries, yolo_conf=args.yolo_conf,
                  yolo_imgsz=args.yolo_imgsz)
    stop = threading.Event()
    threading.Thread(target=sim.run, args=(stop,), daemon=True).start()
    serve(sim, port=args.api_port)
    print(f"API: http://127.0.0.1:{args.api_port}  (GET /describe, /state, /image; POST /walk_to, ...)")
    print(f"policies: {', '.join(reg.names())}; running {sim.policy.name}")

    try:
        if args.viewer == "viser":
            from ui_viser import ViserUI
            ui = ViserUI(sim, port=args.port)
            print(f"viewer: http://127.0.0.1:{args.port}")
            ui.run(stop)
        elif args.viewer == "native":
            from ui_native import run_native
            run_native(sim, stop)
        else:
            stop.wait()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()


if __name__ == "__main__":
    main()
