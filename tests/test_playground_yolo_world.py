"""YOLO-World playground detector: default colour path stays the same; optional detector plugs in."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "playground"))

from perception import ObjectMemory, detect  # noqa: E402
from yolo_world import color_from_crop, label_detection, parse_query, unproject_box  # noqa: E402


def test_parse_query_reads_colour_and_kind():
    q = parse_query("blue ball")
    assert q["color"] == "blue" and q["kind"] == "ball" and q["open_vocab"] is False
    q = parse_query("a red cube")
    assert q["color"] == "red" and q["kind"] == "cube"
    q = parse_query("screwdriver")
    assert q["kind"] == "screwdriver" and q["color"] is None


def test_open_vocab_queries_keep_their_own_name():
    geom = {"color": "blue", "half_m": 0.04, "top_m": 0.12, "width_m": 0.05, "deep_m": 0.05}
    for name in ("bottle", "cup", "person"):
        q = parse_query(name)
        assert q["open_vocab"] is True and q["kind"] == name
        kind, color, oid, _ = label_detection(q, geom)
        assert kind == name and oid == name
    q = parse_query("blue ball")
    kind, color, oid, _ = label_detection(q, {**geom, "top_m": 0.06})
    assert kind == "ball" and oid == "ball_blue"


def test_object_memory_keeps_open_vocab_ids_apart_from_props():
    mem = ObjectMemory()
    mem.update([
        {"id": "cube_red", "kind": "cube", "color": "red", "position": [0.4, 0.0, 0.025],
         "half_m": 0.025, "height_m": 0.05},
        {"id": "bottle", "kind": "bottle", "color": "red", "position": [0.42, 0.02, 0.06],
         "half_m": 0.03, "height_m": 0.12},
    ], 0.0)
    assert "cube_red" in mem.objects
    assert "bottle" in mem.objects
    assert mem.objects["bottle"]["kind"] == "bottle"


def test_color_blobs_2d_finds_a_saturated_square():
    from eval_real_photos import color_blobs_2d, iou

    rgb = np.full((40, 40, 3), 30, np.uint8)
    rgb[10:25, 12:28] = (230, 50, 50)
    blobs = color_blobs_2d(rgb)
    assert blobs and blobs[0]["label"] == "red"
    assert iou(blobs[0]["bbox"], [12, 10, 28, 25]) > 0.8


def test_color_from_crop_matches_playground_red():
    crop = np.zeros((12, 12, 3), np.uint8)
    crop[:] = (230, 50, 50)
    assert color_from_crop(crop) == "red"


def test_unproject_box_places_a_raised_patch_and_drops_the_floor():
    H, W = 40, 40
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[10:20, 10:20] = (50, 100, 240)
    depth = np.full((H, W), 1.0, np.float32)
    cam_pos = np.array([0.0, 0.0, 0.2])
    # camera looking along world +x: MuJoCo cam looks down -z, x right, y up
    cam_mat = np.array([[0.0, 0.0, -1.0],
                        [-1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0]])
    # floor at z=0: a pixel looking slightly down
    floor = unproject_box(rgb, depth, cam_pos, cam_mat, 70.0, [0, 30, 8, 38])
    assert floor is None
    # a nearer patch is not enough by itself; give the object a smaller depth so it sits above z=0
    depth[10:20, 10:20] = 0.35
    hit = unproject_box(rgb, depth, cam_pos, cam_mat, 70.0, [10, 10, 19, 19])
    assert hit is not None
    assert hit["color"] == "blue"
    assert hit["top_m"] > 0.012
    assert len(hit["position"]) == 3


def test_color_detector_still_labels_a_red_blob():
    H, W = 80, 80
    rgb = np.full((H, W, 3), 40, np.uint8)
    rgb[30:50, 30:50] = (230, 50, 50)
    depth = np.full((H, W), 0.6, np.float32)
    cam_pos = np.array([0.0, 0.0, 0.25])
    cam_mat = np.array([[0.0, 0.0, -1.0],
                        [-1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0]])
    dets = detect(rgb, depth, cam_pos, cam_mat, 70.0)
    assert any(d["color"] == "red" for d in dets)
    mem = ObjectMemory()
    mem.update(dets, 0.0)
    assert mem.objects


def test_default_sim_detector_is_color():
    pytest.importorskip("mujoco")
    from policies import PolicyRegistry
    from sim import SimCore

    policies = PolicyRegistry(ROOT / "playground" / "policies_v15.json")
    if not policies.specs:
        pytest.skip("the trained models are not here")
    sim = SimCore(policies, seed=0, firm_floor=True)
    try:
        assert sim.detector_name == "color"
        assert sim.yolo is None
        sim.clear_objects()
        sim.spawn("cube", 0.45, 0.0, color="red")
        sim.perception_mode = "eye"
        dets = sim.perceive()
        assert any(d["id"] == "cube_red" for d in dets)
        assert sim.detector_name == "color"
    finally:
        pass


def test_yolo_world_finds_a_named_ball_when_installed():
    ultralytics = pytest.importorskip("ultralytics")
    assert ultralytics is not None
    from policies import PolicyRegistry
    from sim import SimCore

    policies = PolicyRegistry(ROOT / "playground" / "policies_v15.json")
    if not policies.specs:
        pytest.skip("the trained models are not here")
    sim = SimCore(policies, seed=1, firm_floor=True, detector="yolo-world",
                  yolo_queries=["blue ball", "red cube"])
    sim.clear_objects()
    sim.spawn("ball", 0.50, -0.08, color="blue")
    sim.spawn("cube", 0.45, 0.10, color="red")
    found = sim.find_object("blue ball", look=False)
    assert found["detector"] == "yolo-world"
    assert found["found"], found
    oid = found["found"][0]
    assert "ball" in oid
    # go_to_object must accept the remembered id
    sim.object_xy(oid)


def test_open_vocab_label_works_with_memory_find_and_go_to_object():
    from policies import PolicyRegistry
    from sim import SimCore

    policies = PolicyRegistry(ROOT / "playground" / "policies_v15.json")
    if not policies.specs:
        pytest.skip("the trained models are not here")
    sim = SimCore(policies, seed=0, firm_floor=True)
    sim.perception_mode = "eye"
    sim.memory.update([{
        "id": "bottle", "kind": "bottle", "color": "unknown",
        "position": [0.50, 0.0, 0.06], "half_m": 0.03, "height_m": 0.12,
        "query": "bottle", "label": "bottle",
    }], 0.0)
    assert "bottle" in sim.memory.objects
    sim.object_xy("bottle")
    assert sim.object_half("bottle") > 0
    info = sim.go_to_object("bottle")
    assert info["kind"] == "go_to_object" and info["params"]["object"] == "bottle"
    words = ["bottle"]
    hits = [oid for oid, o in sim.memory.objects.items()
            if all(w in f"{oid} {o['kind']} {o.get('query', '')}" for w in words)]
    assert hits == ["bottle"]
    sim.stop()
