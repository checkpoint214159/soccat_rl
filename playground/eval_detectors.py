#!/usr/bin/env python3
"""Compare the colour-blob detector and optional YOLO-World on varied playground viewpoints.

A detection is correct only when it is within 15 cm of a ground-truth object and its label
matches that object. Reports detection rate, label accuracy, false positives, position error
and latency.

    MUJOCO_GL=egl PYTHONPATH=src:playground python playground/eval_detectors.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from policies import PolicyRegistry  # noqa: E402
from sim import SimCore  # noqa: E402

# Each entry is one viewpoint / layout. Objects are (kind, colour, x, y) in the world.
# Robot yaw is degrees CCW from +x. One look per viewpoint, not repeated frames of one pose.
VIEWPOINTS = [
    {"name": "front_cluster", "yaw_deg": 0.0,
     "objects": [("cube", "red", 0.45, 0.05), ("ball", "blue", 0.50, -0.12), ("crate", "green", 0.70, 0.15)]},
    {"name": "shifted_left", "yaw_deg": 0.0,
     "objects": [("cube", "blue", 0.48, 0.16), ("ball", "red", 0.55, 0.02), ("crate", "yellow", 0.72, -0.10)]},
    {"name": "farther_row", "yaw_deg": 0.0,
     "objects": [("cube", "green", 0.62, -0.08), ("ball", "yellow", 0.68, 0.10), ("big_box", "red", 0.80, 0.00)]},
    {"name": "yaw_left", "yaw_deg": 28.0,
     "objects": [("cube", "red", 0.40, 0.28), ("ball", "blue", 0.52, 0.22), ("crate", "green", 0.62, 0.38)]},
    {"name": "yaw_right", "yaw_deg": -24.0,
     "objects": [("small_cube", "yellow", 0.42, -0.22), ("ball", "orange", 0.54, -0.18), ("big_ball", "red", 0.66, -0.30)]},
    {"name": "mixed_sizes", "yaw_deg": 12.0,
     "objects": [("small_cube", "purple", 0.44, 0.02), ("big_ball", "blue", 0.58, 0.16), ("screwdriver", "green", 0.50, -0.10)]},
]
YOLO_QUERIES = [
    "red cube", "blue cube", "green cube", "blue ball", "red ball", "yellow ball", "orange ball",
    "green crate", "yellow crate", "red box", "yellow cube", "purple cube", "blue ball",
    "green screwdriver", "cube", "ball", "crate", "box", "screwdriver",
]
MATCH_M = 0.15


def _truth(sim):
    out = {}
    for oid, slot in sim.active.items():
        out[oid] = {"xy": sim.data.xpos[slot["body"]][:2].copy(), "kind": slot["kind"], "color": slot["color"]}
    return out


def _label_ok(det, oid, gt) -> bool:
    if det.get("id") == oid:
        return True
    return det.get("kind") == gt["kind"] and det.get("color") == gt["color"]


def score_frame(dets, truth) -> dict:
    """Match by position, then require the label. Unmatched or wrong-label detections are false positives."""
    used_gt, used_det = set(), set()
    pairs = []
    candidates = []
    for di, d in enumerate(dets):
        p = np.array(d["position"][:2])
        for oid, gt in truth.items():
            dist = float(np.linalg.norm(p - gt["xy"]))
            if dist <= MATCH_M:
                candidates.append((dist, di, oid))
    candidates.sort()
    for dist, di, oid in candidates:
        if di in used_det or oid in used_gt:
            continue
        used_det.add(di)
        used_gt.add(oid)
        pairs.append((di, oid, dist))
    correct, wrong_label, errs = 0, 0, []
    for di, oid, dist in pairs:
        if _label_ok(dets[di], oid, truth[oid]):
            correct += 1
            errs.append(dist)
        else:
            wrong_label += 1
    unmatched = len(dets) - len(pairs)
    position_matches = len(pairs)
    return {
        "gt": len(truth),
        "detections": len(dets),
        "correct": correct,
        "position_matches": position_matches,
        "wrong_label": wrong_label,
        "false_positives": unmatched + wrong_label,
        "misses": len(truth) - correct,
        "errors_m": errs,
        "ids": [d.get("id") for d in dets],
    }


def run(detector):
    reg = PolicyRegistry(HERE / "policies_v15.json")
    kw = dict(seed=0, firm_floor=True, detector=detector)
    if detector == "yolo-world":
        kw["yolo_queries"] = YOLO_QUERIES
    sim = SimCore(reg, **kw)
    sim.perception_mode = "eye"
    rows = []
    totals = {"gt": 0, "correct": 0, "position_matches": 0, "false_positives": 0,
              "detections": 0, "errors_m": [], "latency_s": []}
    for view in VIEWPOINTS:
        sim.reset_robot(0.0, 0.0, view["yaw_deg"])
        sim.clear_objects()
        sim.memory.clear()
        for kind, color, x, y in view["objects"]:
            sim.spawn(kind, x, y, color=color)
        time.sleep(0.2)
        sim.perceive()   # warmup, not scored
        t0 = time.perf_counter()
        dets = sim.perceive()
        latency = time.perf_counter() - t0
        scored = score_frame(dets, _truth(sim))
        row = {
            "viewpoint": view["name"],
            "yaw_deg": view["yaw_deg"],
            "detector": detector,
            "detection_rate": scored["correct"] / scored["gt"] if scored["gt"] else 0.0,
            "label_accuracy": (scored["correct"] / scored["position_matches"]
                               if scored["position_matches"] else None),
            "false_positives": scored["false_positives"],
            "mean_xy_error_m": None if not scored["errors_m"] else float(np.mean(scored["errors_m"])),
            "perceive_latency_s": latency,
            "ids": scored["ids"],
            "correct": scored["correct"],
            "gt": scored["gt"],
        }
        rows.append(row)
        totals["gt"] += scored["gt"]
        totals["correct"] += scored["correct"]
        totals["position_matches"] += scored["position_matches"]
        totals["false_positives"] += scored["false_positives"]
        totals["detections"] += scored["detections"]
        totals["errors_m"].extend(scored["errors_m"])
        totals["latency_s"].append(latency)
    summary = {
        "detector": detector,
        "viewpoints": len(VIEWPOINTS),
        "detection_rate": totals["correct"] / totals["gt"] if totals["gt"] else 0.0,
        "label_accuracy": (totals["correct"] / totals["position_matches"]
                           if totals["position_matches"] else None),
        "false_positives": totals["false_positives"],
        "mean_xy_error_m": None if not totals["errors_m"] else float(np.mean(totals["errors_m"])),
        "mean_perceive_latency_s": float(np.mean(totals["latency_s"])),
        "correct": totals["correct"],
        "gt": totals["gt"],
    }
    return {"summary": summary, "viewpoints": rows}


def main():
    report = {"color": run("color")}
    try:
        report["yolo-world"] = run("yolo-world")
    except ImportError as e:
        report["yolo-world"] = {"error": str(e)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
