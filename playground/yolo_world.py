"""Optional YOLO-World detector for the playground eye camera.

Ultralytics and the yolov8s-worldv2 weights are not part of the default playground install.
Import this module only when the YOLO-World detector is selected. Depth from the same eye
frame turns each box into a world position in the same dict format as perception.detect.
"""

from __future__ import annotations

import math
import os
import shutil
import threading
from pathlib import Path

import numpy as np

from perception import COLOR_RGB, FLOOR_EPS, MAX_RANGE, SIZE_CLASSES, _hue, REF_HUE

WEIGHTS_NAME = "yolov8s-worldv2.pt"
DEFAULT_CONF = 0.10
DEFAULT_IMGSZ = 1280
# Compact playground vocabulary. Colour is read from the crop so ObjectMemory still keys on colour.
DEFAULT_QUERIES = ("cube", "ball", "crate", "box", "screwdriver")
KIND_WORDS = {
    "cube": "cube", "block": "cube", "box": "big_box", "crate": "crate",
    "ball": "ball", "sphere": "ball", "screwdriver": "screwdriver",
    "small_cube": "small_cube", "big_ball": "big_ball", "big_box": "big_box", "big_crate": "big_crate",
}
COLOR_WORDS = tuple(COLOR_RGB)
# a depth jump (m, or this share of the depth: far pixels are further apart) separates object and background;
# the object covers at least this share of its box's usable pixels
DEPTH_JUMP, DEPTH_JUMP_REL, FOREGROUND_SHARE = 0.04, 0.05, 0.2


def cache_dir() -> Path:
    cache = Path.home() / ".cache" / "soccat-yolo"
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def weights_path() -> Path:
    env = os.environ.get("SOCCAT_YOLO_WEIGHTS")
    if env:
        return Path(env)
    return cache_dir() / WEIGHTS_NAME


def _configure_ultralytics():
    """Keep downloaded YOLO / CLIP weights out of the git checkout."""
    cache = cache_dir()
    try:
        from ultralytics.utils import SETTINGS
        SETTINGS.update({"weights_dir": str(cache), "runs_dir": str(cache / "runs"), "sync": False})
    except Exception:
        pass


def parse_query(text: str) -> dict:
    """Split a text query into colour / kind hints. Unknown names stay open-vocabulary."""
    words = [w for w in text.lower().replace("_", " ").replace("-", " ").split() if w and w not in ("a", "the")]
    color = next((w for w in words if w in COLOR_WORDS), None)
    kind = next((KIND_WORDS[w] for w in words if w in KIND_WORDS), None)
    label = "_".join(words) if words else "object"
    open_vocab = kind is None
    if open_vocab:
        name = [w for w in words if w not in COLOR_WORDS]
        kind = "_".join(name) if name else label
    return {"text": text.strip(), "color": color, "kind": kind, "label": label, "open_vocab": open_vocab}


def label_detection(query: dict, geom: dict) -> tuple[str, str, str, float]:
    """Kind, colour, id and half-size for one YOLO box.

    Known playground prop queries keep ids such as ball_blue. Any other query keeps its own
    name as kind and id, and is not remapped onto a playground shape by height.
    """
    color = query["color"] or geom["color"]
    if query.get("open_vocab"):
        kind = query["kind"]
        oid = kind if not query["color"] else f"{kind}_{query['color']}"
        return kind, color, oid, geom["half_m"]
    kind, half = kind_from_height(geom["top_m"], query["kind"])
    if max(geom["width_m"], geom["deep_m"]) > 3 * geom["top_m"] and geom["top_m"] < 0.04:
        kind = "screwdriver"
    return kind, color, f"{kind}_{color}", half


def color_from_crop(rgb: np.ndarray) -> str:
    """Nearest playground colour among saturated pixels; 'unknown' if the crop is dull."""
    if rgb.size == 0:
        return "unknown"
    x = rgb.astype(np.float32) / 255.0
    mx, mn = x.max(-1), x.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    keep = (sat > 0.35) & (mx > 0.20)
    if int(keep.sum()) < 4:
        return "unknown"
    hue = _hue(x)[keep]
    names = list(REF_HUE)
    dh = np.stack([np.abs((hue - REF_HUE[c] + 180) % 360 - 180) for c in names], -1)
    best = dh.argmin(-1)
    counts = np.bincount(best, minlength=len(names))
    return names[int(counts.argmax())]


def kind_from_height(top: float, hint: str | None) -> tuple[str, float]:
    if hint == "screwdriver":
        return "screwdriver", 0.012
    kind, _, half = min(SIZE_CLASSES, key=lambda s: abs(s[1] - top))
    if kind in ("cube", "ball"):
        kind, half = ("ball", 0.03) if top > 0.054 else ("cube", 0.025)
    if hint == "ball" and kind not in ("ball", "big_ball"):
        kind, half = "ball", 0.03
    if hint in ("cube", "small_cube") and kind in ("ball", "big_ball"):
        kind, half = ("small_cube", 0.015) if top < 0.04 else ("cube", 0.025)
    if hint == "crate" and kind in ("cube", "big_box"):
        kind, half = "crate", 0.08
    return kind, half


def foreground(d: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """`valid` without the background seen around / behind the box's object.

    Sorted depths split into clusters wherever they jump by more than a few cm; the nearest cluster holding a fair
    share of the pixels is the object. Splitting at jumps, rather than a fixed band, keeps deep objects whole.
    """
    z = np.sort(d[valid])
    if z.size == 0:
        return valid
    cuts = np.flatnonzero(np.diff(z) > np.maximum(DEPTH_JUMP, DEPTH_JUMP_REL * z[:-1])) + 1
    clusters = np.split(z, cuts)
    main = next((c for c in clusters if c.size >= FOREGROUND_SHARE * z.size), None)
    if main is None:
        main = max(clusters, key=len)
    return valid & (d >= main[0]) & (d <= main[-1])


def box_points(depth, cam_pos, cam_mat, fovy_deg, xyxy):
    """The part of a pixel box inside the image: (its slice, a world point per pixel, mask of the object's pixels
    above the floor)."""
    H, W = depth.shape
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = max(x1 - 1, min(W - 1, x2)), max(y1 - 1, min(H - 1, y2))
    f = (H / 2) / math.tan(math.radians(fovy_deg) / 2)
    sl = np.s_[y1:y2 + 1, x1:x2 + 1]
    d = depth[sl]
    v, u = np.mgrid[y1:y2 + 1, x1:x2 + 1]
    pc = np.stack([(u - W / 2 + 0.5) / f * d, -(v - H / 2 + 0.5) / f * d, -d], -1)
    pw = pc @ cam_mat.T + cam_pos
    valid = (d > 0.02) & (d < MAX_RANGE) & (pw[..., 2] > FLOOR_EPS)
    return sl, pw, foreground(d, valid)


def cut_off_box(rgb, depth, cam_pos, cam_mat, fovy_deg, xyxy, color: str | None = None) -> dict | None:
    """Where the visible part of a box cut off by the image edge is, as in perception.detect's `cut` entries.
    None without usable depth."""
    sl, pw, valid = box_points(depth, cam_pos, cam_mat, fovy_deg, xyxy)
    if not valid.any():
        return None
    c = pw[valid][:, :2].mean(0)
    return {"color": color or color_from_crop(rgb[sl][valid]), "pixels": int(valid.sum()),
            "position": [float(c[0]), float(c[1])], "range_m": round(float(np.linalg.norm(c - cam_pos[:2])), 3)}


def unproject_box(rgb, depth, cam_pos, cam_mat, fovy_deg, xyxy) -> dict | None:
    """3D centre of the object inside a pixel box, or None if the box is floor / reflection / empty."""
    sl, pw, valid = box_points(depth, cam_pos, cam_mat, fovy_deg, xyxy)
    if min(valid.shape) < 3 or int(valid.sum()) < 8:
        return None
    pts = pw[valid]
    top = float(np.percentile(pts[:, 2], 95))
    if top < 0.012:          # reflection or floor patch: nothing stands above the floor
        return None
    crop = rgb[sl]
    color = color_from_crop(crop[valid])
    surf = pts[:, :2].mean(0)
    view = surf - cam_pos[:2]
    view /= max(np.linalg.norm(view), 1e-6)
    across = np.array([-view[1], view[0]])
    w = np.percentile(pts[:, :2] @ across, [3, 97])
    dpth = np.percentile(pts[:, :2] @ view, [3, 97])
    width, deep = float(w[1] - w[0]), float(dpth[1] - dpth[0])
    centre = surf + view * (top / 2) * 0.8
    return {
        "color": color, "pixels": int(valid.sum()), "top_m": round(top, 3),
        "half_m": round(max(width, deep, top) / 2, 3), "height_m": round(top, 3),
        "position": [float(centre[0]), float(centre[1]), float(top / 2)],
        "range_m": round(float(np.linalg.norm(centre - cam_pos[:2])), 3),
        "width_m": width, "deep_m": deep,
    }


def nms_world(dets: list[dict], dist_m: float = 0.08) -> list[dict]:
    """Keep the higher-confidence detection when two boxes land on the same object (or its reflection)."""
    kept: list[dict] = []
    for d in sorted(dets, key=lambda x: -x.get("conf", 0.0)):
        if any(math.dist(d["position"][:2], k["position"][:2]) < dist_m for k in kept):
            continue
        kept.append(d)
    return kept


class YoloWorldDetector:
    """Lazy Ultralytics YOLO-World wrapper. set_queries() rebuilds the open vocabulary."""

    def __init__(self, queries: list[str] | None = None, conf: float = DEFAULT_CONF,
                 imgsz: int = DEFAULT_IMGSZ, weights: str | Path | None = None):
        try:
            from ultralytics import YOLOWorld
        except ImportError as e:
            raise ImportError(
                "YOLO-World needs the optional packages: pip install ultralytics torch "
                "(and the CLIP package Ultralytics pulls in on first run). "
                "The default colour detector does not need them."
            ) from e
        _configure_ultralytics()
        path = Path(weights) if weights else weights_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            self.model = YOLOWorld(str(path))
        else:
            # Ultralytics downloads a bare filename into the process cwd; keep that out of the repo.
            self.model = YOLOWorld(WEIGHTS_NAME)
            downloaded = Path(WEIGHTS_NAME)
            if downloaded.exists() and downloaded.resolve() != path.resolve():
                shutil.move(downloaded, path)   # not Path.replace: the cache may be on another filesystem
                self.model = YOLOWorld(str(path))
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.queries: list[str] = []
        self._lock = threading.Lock()   # classes must not change during a look (find runs on another thread)
        self.set_queries(queries or list(DEFAULT_QUERIES))

    def set_queries(self, queries: list[str]):
        cleaned = [q.strip() for q in queries if q and q.strip()]
        if not cleaned:
            cleaned = list(DEFAULT_QUERIES)
        with self._lock:
            self.model.set_classes(cleaned)
            self.queries = cleaned
            self.parsed = [parse_query(q) for q in cleaned]

    def detect(self, rgb: np.ndarray, depth: np.ndarray, cam_pos: np.ndarray, cam_mat: np.ndarray,
               fovy_deg: float, cut: list | None = None) -> list[dict]:
        # Ultralytics treats numpy frames as BGR (OpenCV); MuJoCo renders RGB.
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        with self._lock:
            parsed = self.parsed
            results = self.model.predict(bgr, conf=self.conf, imgsz=self.imgsz, verbose=False, device="cpu")
        r = results[0]
        out = []
        if r.boxes is None:
            return out
        H, W = depth.shape
        for b in r.boxes:
            cls_i = int(b.cls)
            query = parsed[cls_i] if cls_i < len(parsed) else parse_query(str(cls_i))
            xyxy = [float(v) for v in b.xyxy[0].tolist()]
            geom = unproject_box(rgb, depth, cam_pos, cam_mat, fovy_deg, xyxy)
            if geom is None:
                if cut is not None:
                    x1, y1, x2, y2 = xyxy
                    if x1 <= 1 or y1 <= 1 or x2 >= W - 2 or y2 >= H - 2:
                        part = cut_off_box(rgb, depth, cam_pos, cam_mat, fovy_deg, xyxy, query["color"])
                        if part is not None:
                            cut.append(part)
                continue
            kind, color, oid, half = label_detection(query, geom)
            out.append({
                "id": oid, "kind": kind, "color": color, "query": query["text"],
                "label": query["label"], "open_vocab": bool(query.get("open_vocab")),
                "conf": round(float(b.conf), 3),
                "bbox": [round(v, 1) for v in xyxy],
                "position": geom["position"], "pixels": geom["pixels"],
                "top_m": geom["top_m"], "half_m": round(max(geom["half_m"], half), 3),
                "height_m": geom["height_m"], "range_m": geom["range_m"],
            })
        return nms_world(out)
