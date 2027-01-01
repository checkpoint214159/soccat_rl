"""YOLO-World playground detector: default colour path stays the same; optional detector plugs in."""
import errno
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "playground"))

import yolo_world  # noqa: E402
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


def test_coco_downloads_are_https_and_opt_in(monkeypatch, tmp_path, capsys):
    import json
    import zipfile

    import eval_real_photos as ev

    cache, out, urls = tmp_path / "coco", tmp_path / "out", []
    name = "000000000001.jpg"
    instances = {"categories": [{"id": 1, "name": "cup"}], "images": [{"id": 1, "file_name": name}],
                 "annotations": [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 20]}]}

    def fake_urlretrieve(url, dest):
        urls.append(url)
        if url == ev.ANNOT_URL:
            with zipfile.ZipFile(dest, "w") as zf:
                zf.writestr("annotations/instances_val2017.json", json.dumps(instances))
        else:
            Path(dest).write_bytes(b"jpg")

    def no_detector(*_, **__):
        raise AssertionError("the detector must not load before the images are there")

    monkeypatch.setattr(ev, "CACHE", cache)
    monkeypatch.setattr(ev, "urlretrieve", fake_urlretrieve)
    monkeypatch.setattr(yolo_world, "YoloWorldDetector", no_detector)

    with pytest.raises(SystemExit) as e:
        ev.main(["--help"])
    assert e.value.code == 0 and "--download-coco" in capsys.readouterr().out
    # nothing cached: the command and the helpers all refuse, and leave no files behind
    with pytest.raises(SystemExit, match="--download-coco.*240 MB"):
        ev.main([str(out)])
    for helper in (ev.ensure_annotations, ev.load_subset, lambda: ev.ensure_image(name)):
        with pytest.raises(ev.CocoNotCached, match="--download-coco"):
            helper()
    assert urls == [] and not cache.exists() and not out.exists()

    ev.ensure_annotations(download=True)
    assert urls == [ev.ANNOT_URL]
    # annotations cached, image missing
    with pytest.raises(SystemExit, match=f"{name}.*--download-coco"):
        ev.main([str(out)])
    assert urls == [ev.ANNOT_URL] and not out.exists()

    ev.ensure_image(name, download=True)
    assert len(urls) == 2 and all(u.startswith("https://") for u in urls)
    # everything cached: no opt-in needed
    assert [r["file_name"] for r in ev.load_subset()] == [name]
    assert ev.ensure_image(name).read_bytes() == b"jpg"
    # the command gets as far as the detector, with and without the flag, and makes the output directory
    for flags in ([], ["--download-coco"]):
        with pytest.raises(AssertionError, match="detector"):
            ev.main([str(out), *flags])
    assert len(urls) == 2 and out.is_dir()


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


# camera at 0.2 m looking along world +x: MuJoCo cam looks down -z, x right, y up
CAM_POS = np.array([0.0, 0.0, 0.2])
CAM_MAT = np.array([[0.0, 0.0, -1.0],
                    [-1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0]])


def test_unproject_box_ignores_the_background_behind_the_object():
    rgb = np.zeros((80, 80, 3), np.uint8)
    rgb[30:50, 30:50] = (50, 100, 240)
    alone = np.full((80, 80), 5.0, np.float32)    # beyond the camera's range: nothing there
    alone[30:50, 30:50] = 0.40
    behind = alone.copy()
    behind[behind == 5.0] = 1.5                   # a wall, in more than half of the box
    want = unproject_box(rgb, alone, CAM_POS, CAM_MAT, 70.0, [24, 24, 55, 55])
    got = unproject_box(rgb, behind, CAM_POS, CAM_MAT, 70.0, [24, 24, 55, 55])
    assert want["pixels"] == 400
    assert got == want


def test_unproject_box_keeps_the_whole_of_a_deep_object():
    """No fixed depth band: a surface that recedes smoothly is one object, however deep."""
    rgb = np.zeros((80, 80, 3), np.uint8)
    depth = np.full((80, 80), 1.5, np.float32)
    depth[30:50, 30:50] = np.linspace(0.40, 0.65, 20)
    hit = unproject_box(rgb, depth, CAM_POS, CAM_MAT, 70.0, [30, 30, 49, 49])
    assert hit["pixels"] == 400 and hit["deep_m"] > 0.2


class _Model:
    """Stands in for ultralytics' model: always returns `boxes` = [(class index, xyxy)]."""

    def __init__(self, boxes):
        self.boxes = [SimpleNamespace(cls=c, conf=0.9, xyxy=np.array([b], float)) for c, b in boxes]

    def set_classes(self, names):
        self.names = names

    def predict(self, *_, **__):
        return [SimpleNamespace(boxes=self.boxes)]


def _yolo(monkeypatch, tmp_path, model, queries):
    weights = tmp_path / "w.pt"
    weights.touch()
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLOWorld=lambda _: model))
    monkeypatch.setattr(yolo_world, "_configure_ultralytics", lambda: None)
    return yolo_world.YoloWorldDetector(queries, weights=weights)


def test_cut_off_box_gets_its_real_position_or_is_left_out(monkeypatch, tmp_path):
    rgb = np.zeros((80, 80, 3), np.uint8)
    rgb[:, :10] = (230, 50, 50)
    depth = np.full((80, 80), 5.0, np.float32)
    depth[40:43, 0:2] = 0.30                      # a sliver at the left edge: too little to measure a size
    box = [0.0, 40.0, 1.0, 42.0]
    for query in ("red crate", "crate"):          # the colour comes from the query, else from the pixels
        yolo = _yolo(monkeypatch, tmp_path, _Model([(0, box)]), [query])
        cut = []
        assert yolo.detect(rgb, depth, CAM_POS, CAM_MAT, 70.0, cut) == []
        assert len(cut) == 1 and set(cut[0]) == {"color", "pixels", "position", "range_m"}
        assert cut[0]["color"] == "red" and cut[0]["pixels"] == 6
        x, y = cut[0]["position"]
        assert x == pytest.approx(0.30, abs=1e-3)
        assert y == pytest.approx(0.30 * 39 / 40 * np.tan(np.radians(35)), abs=1e-3)   # to its left
        assert cut[0]["range_m"] == pytest.approx(np.hypot(x, y), abs=1e-3)
    cut = []
    yolo.detect(rgb, np.full((80, 80), 5.0, np.float32), CAM_POS, CAM_MAT, 70.0, cut)
    assert cut == []                              # no usable depth: no made-up position


def test_downloaded_weights_move_across_filesystems(monkeypatch, tmp_path):
    def exdev(*_, **__):
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    def download(path):
        if path == yolo_world.WEIGHTS_NAME:
            Path(path).write_bytes(b"weights")
        return _Model([])

    work, cache = tmp_path / "work", tmp_path / "cache"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLOWorld=download))
    monkeypatch.setattr(yolo_world, "_configure_ultralytics", lambda: None)
    monkeypatch.setattr(os, "rename", exdev)
    monkeypatch.setattr(os, "replace", exdev)
    yolo_world.YoloWorldDetector(["cube"], weights=cache / "w.pt")
    assert (cache / "w.pt").read_bytes() == b"weights" and not list(work.iterdir())


def test_find_keeps_the_memory_and_the_configured_queries(monkeypatch, tmp_path):
    pytest.importorskip("mujoco")
    from policies import PolicyRegistry
    from sim import SimCore

    policies = PolicyRegistry(ROOT / "playground" / "policies_v15.json")
    if not policies.specs:
        pytest.skip("the trained models are not here")
    sim = SimCore(policies, seed=0, firm_floor=True)
    asked = []

    class Fake:
        queries = ["red cube"]

        def set_queries(self, names):
            self.queries = list(names)

        def detect(self, *_):
            asked.append(list(self.queries))
            return [{"id": q, "kind": q, "color": "unknown", "query": q, "position": [0.5, 0.0, 0.05],
                     "half_m": 0.03, "height_m": 0.1} for q in self.queries if q == "bottle"]

    try:
        sim.yolo, sim.yolo_queries, sim.detector_name = Fake(), ["red cube"], "yolo-world"
        sim.memory.update([{"id": "ball_blue", "kind": "ball", "color": "blue", "position": [-1.0, 0.0, 0.03],
                            "half_m": 0.03, "height_m": 0.06}], 0.0)
        assert sim.find_object("bottle", look=False)["found"] == ["bottle"]
        assert ["bottle", "red cube"] in asked
        assert sim.yolo.queries == sim.yolo_queries == ["red cube"]
        assert "ball_blue" in sim.memory.objects
        for _ in range(4):                        # looks that no longer ask for it do not make it "gone"
            sim.perceive()
        assert "bottle" in sim.memory.objects

        def fail(*_):
            raise RuntimeError("no image")
        monkeypatch.setattr(sim, "perceive", fail)
        with pytest.raises(RuntimeError):
            sim.find_object("cup", look=False)
        assert sim.yolo.queries == ["red cube"]
    finally:
        sim.close()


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
    # another name works for one call, and the detector still finds its own classes afterwards
    sim.find_object("green crate", look=False)
    assert sim.yolo.queries == sim.yolo_queries == ["blue ball", "red cube"]
    assert oid in [d["id"] for d in sim.perceive()]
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
