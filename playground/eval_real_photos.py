#!/usr/bin/env python3
"""2D comparison on a small COCO val2017 subset: YOLO-World vs colour blobs.

Photos have no depth, so this scores boxes only. COCO annotations and a modest image subset
are read from ~/.cache/soccat-coco/; nothing from COCO is committed. If they are not cached the
script stops with an error, unless --download-coco allows fetching them over HTTPS (the
annotation zip is ~240 MB).

    PYTHONPATH=src:playground python playground/eval_real_photos.py [OUT_DIR] [--download-coco]
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from perception import COLOR_RGB, MIN_PIXELS, REF_HUE, _hue  # noqa: E402

CACHE = Path.home() / ".cache" / "soccat-coco"
# images.cocodataset.org has no matching certificate; its S3 bucket serves the same files over HTTPS
COCO_URL = "https://s3.amazonaws.com/images.cocodataset.org"
ANNOT_URL = f"{COCO_URL}/annotations/annotations_trainval2017.zip"
IMAGE_URL = COCO_URL + "/val2017/{name}"
CLASSES = ("bottle", "cup", "laptop", "person", "chair")
N_IMAGES = 24
IOU_THR = 0.50
YOLO_CONF = 0.10
YOLO_IMGSZ = 640


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-9)


def color_blobs_2d(rgb: np.ndarray) -> list[dict]:
    """Colour-segmentation stage of the playground detector, without depth."""
    x = rgb.astype(np.float32) / 255.0
    mx, mn = x.max(-1), x.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    colored = (sat > 0.45) & (mx > 0.25)
    hue = _hue(x)
    names = list(REF_HUE)
    dh = np.stack([np.abs((hue - REF_HUE[c] + 180) % 360 - 180) for c in names], -1)
    best = dh.argmin(-1)
    out = []
    for ci, cname in enumerate(names):
        mask = colored & (best == ci) & (dh[..., ci] < 22)
        if int(mask.sum()) < MIN_PIXELS:
            continue
        lab, n = ndimage.label(mask)
        for k in range(1, n + 1):
            m = lab == k
            npx = int(m.sum())
            if npx < MIN_PIXELS:
                continue
            ys, xs = np.nonzero(m)
            out.append({
                "label": cname, "color": cname, "pixels": npx,
                "bbox": [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
            })
    return out


class CocoNotCached(FileNotFoundError):
    """A COCO file is not in the cache and downloading was not allowed."""


def ensure_annotations(download: bool = False) -> Path:
    inst = CACHE / "instances_val2017.json"
    if inst.exists():
        return inst
    zpath = CACHE / "annotations_trainval2017.zip"
    if not zpath.exists():
        if not download:
            raise CocoNotCached(f"COCO annotations are not cached in {CACHE}; "
                                "pass --download-coco to download them (~240 MB)")
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"downloading {ANNOT_URL}", flush=True)
        urlretrieve(ANNOT_URL, zpath)
    with zipfile.ZipFile(zpath) as zf:
        inst.write_bytes(zf.read("annotations/instances_val2017.json"))
    return inst


def ensure_image(file_name: str, download: bool = False) -> Path:
    dest = CACHE / "val2017" / file_name
    if not dest.exists():
        if not download:
            raise CocoNotCached(f"COCO image {file_name} is not cached in {dest.parent}; "
                                "pass --download-coco to download the missing images")
        dest.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(IMAGE_URL.format(name=file_name), dest)
    return dest


def load_subset(n: int = N_IMAGES, download: bool = False) -> list[dict]:
    data = json.loads(ensure_annotations(download).read_text())
    id2name = {c["id"]: c["name"] for c in data["categories"]}
    images = {im["id"]: im for im in data["images"]}
    by_image: dict[int, list] = defaultdict(list)
    for ann in data["annotations"]:
        name = id2name.get(ann["category_id"])
        if name not in CLASSES or ann.get("iscrowd"):
            continue
        x, y, w, h = ann["bbox"]
        if w < 8 or h < 8:
            continue
        by_image[ann["image_id"]].append({
            "class": name, "bbox": [float(x), float(y), float(x + w), float(y + h)],
        })
    candidates = []
    for iid, anns in by_image.items():
        classes = sorted({a["class"] for a in anns})
        candidates.append((iid, classes, anns, images[iid]["file_name"]))
    candidates.sort(key=lambda t: t[0])
    picked, used = [], set()
    # round-robin the five classes so the subset is not almost only people
    quota = max(1, n // len(CLASSES))
    for cls in CLASSES:
        taken = 0
        for iid, classes, anns, fname in candidates:
            if iid in used or cls not in classes:
                continue
            picked.append({"image_id": iid, "file_name": fname, "classes": classes, "gt": anns})
            used.add(iid)
            taken += 1
            if taken >= quota:
                break
    for iid, classes, anns, fname in candidates:
        if len(picked) >= n:
            break
        if iid in used:
            continue
        picked.append({"image_id": iid, "file_name": fname, "classes": classes, "gt": anns})
        used.add(iid)
    picked.sort(key=lambda r: r["image_id"])
    return picked[:n]


def yolo_boxes(model, rgb: np.ndarray) -> list[dict]:
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    r = model.predict(bgr, conf=YOLO_CONF, imgsz=YOLO_IMGSZ, verbose=False, device="cpu")[0]
    out = []
    if r.boxes is None:
        return out
    for b in r.boxes:
        cls = CLASSES[int(b.cls)]
        out.append({
            "label": cls, "conf": round(float(b.conf), 3),
            "bbox": [float(v) for v in b.xyxy[0].tolist()],
        })
    return out


def score_image(gt: list[dict], dets: list[dict], class_aware: bool) -> dict:
    used_gt, used_det = set(), set()
    pairs = []
    cands = []
    for di, d in enumerate(dets):
        for gi, g in enumerate(gt):
            if class_aware and d.get("label") != g["class"]:
                continue
            v = iou(d["bbox"], g["bbox"])
            if v >= IOU_THR:
                cands.append((v, di, gi))
    cands.sort(reverse=True)
    for v, di, gi in cands:
        if di in used_det or gi in used_gt:
            continue
        used_det.add(di)
        used_gt.add(gi)
        pairs.append((di, gi, v))
    present = sorted({g["class"] for g in gt})
    class_found = {}
    for cls in present:
        gt_idx = [i for i, g in enumerate(gt) if g["class"] == cls]
        if class_aware:
            class_found[cls] = any(gi in used_gt and gt[gi]["class"] == cls for _, gi, _ in pairs)
        else:
            # colour blobs have no class names: a class counts as found only if a blob
            # overlaps one of its boxes. That is a region hit, not a named detection.
            class_found[cls] = any(
                iou(d["bbox"], gt[gi]["bbox"]) >= IOU_THR for d in dets for gi in gt_idx
            )
    return {
        "instances": len(gt),
        "matched_instances": len(pairs),
        "false_positives": len(dets) - len(used_det),
        "classes_present": present,
        "class_found": class_found,
        "detections": len(dets),
    }


def draw_boxes(rgb: np.ndarray, boxes: list[dict], title: str) -> Image.Image:
    im = Image.fromarray(rgb).convert("RGB")
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    draw.rectangle([0, 0, im.width, 22], fill=(0, 0, 0))
    draw.text((6, 4), title, fill=(255, 255, 255), font=font)
    palette = {
        "person": (80, 180, 255), "bottle": (80, 220, 120), "cup": (240, 200, 60),
        "laptop": (220, 120, 255), "chair": (255, 140, 80),
        "red": (230, 60, 60), "blue": (70, 110, 240), "green": (60, 190, 90),
        "yellow": (230, 210, 50), "purple": (170, 90, 220), "orange": (240, 140, 40),
    }
    for b in boxes:
        col = palette.get(b.get("label"), (255, 255, 255))
        x1, y1, x2, y2 = b["bbox"]
        draw.rectangle([x1, y1, x2, y2], outline=col, width=2)
        draw.text((x1, max(24, y1 - 14)), str(b.get("label")), fill=col, font=font)
    return im


def side_by_side(rgb, color_dets, yolo_dets, path: Path, caption: str):
    left = draw_boxes(rgb, color_dets, "colour blobs")
    right = draw_boxes(rgb, yolo_dets, "YOLO-World")
    h = max(left.height, right.height)
    canvas = Image.new("RGB", (left.width + right.width + 8, h + 24), (20, 20, 20))
    canvas.paste(left, (0, 24))
    canvas.paste(right, (left.width + 8, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 4), caption, fill=(255, 255, 255))
    canvas.save(path)


def summarize(rows: list[dict], key: str) -> dict:
    class_total = class_found = 0
    inst = matched = fp = 0
    per_class = {c: {"present": 0, "found": 0} for c in CLASSES}
    for row in rows:
        s = row[key]
        inst += s["instances"]
        matched += s["matched_instances"]
        fp += s["false_positives"]
        for cls, found in s["class_found"].items():
            class_total += 1
            class_found += int(found)
            per_class[cls]["present"] += 1
            per_class[cls]["found"] += int(found)
    return {
        "images": len(rows),
        "class_presence_recall": class_found / class_total if class_total else 0.0,
        "class_present": class_total,
        "class_found": class_found,
        "instance_recall": matched / inst if inst else 0.0,
        "matched_instances": matched,
        "instances": inst,
        "false_positives": fp,
        "per_class": per_class,
    }


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Compare YOLO-World and colour blobs on a COCO val2017 subset.")
    parser.add_argument("out_dir", nargs="?", type=Path, default=CACHE / "eval_out",
                        help="where the report and example images go (default: %(default)s)")
    parser.add_argument("--download-coco", action="store_true",
                        help="download missing COCO files over HTTPS (annotations are ~240 MB)")
    args = parser.parse_args(argv)
    try:
        subset = load_subset(N_IMAGES, download=args.download_coco)
        # all images before the detector, which may fetch its own weights
        paths = [ensure_image(item["file_name"], download=args.download_coco) for item in subset]
    except CocoNotCached as e:
        sys.exit(f"error: {e}")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    from yolo_world import YoloWorldDetector
    yolo = YoloWorldDetector(list(CLASSES), conf=YOLO_CONF, imgsz=YOLO_IMGSZ)
    rows = []
    examples = []
    for item, path in zip(subset, paths):
        rgb = np.array(Image.open(path).convert("RGB"))
        color_dets = color_blobs_2d(rgb)
        yolo_dets = yolo_boxes(yolo.model, rgb)
        row = {
            "image_id": item["image_id"],
            "file_name": item["file_name"],
            "classes": item["classes"],
            "gt": item["gt"],
            "color": score_image(item["gt"], color_dets, class_aware=False),
            "yolo": score_image(item["gt"], yolo_dets, class_aware=True),
            "color_dets": color_dets,
            "yolo_dets": yolo_dets,
        }
        rows.append(row)
        examples.append((item, rgb, color_dets, yolo_dets))
        print(f"{item['file_name']} classes={item['classes']} "
              f"yolo_found={row['yolo']['class_found']} color_found={row['color']['class_found']}",
              flush=True)

    # two side-by-side examples: prefer scenes with different named classes
    chosen, seen_cls = [], set()
    for item, rgb, color_dets, yolo_dets in examples:
        labels = {d["label"] for d in yolo_dets}
        if labels & set(CLASSES) and not (set(item["classes"]) <= seen_cls):
            chosen.append((item, rgb, color_dets, yolo_dets))
            seen_cls.update(item["classes"])
        if len(chosen) == 2:
            break
    if len(chosen) < 2:
        chosen = examples[:2]
    example_paths = []
    for i, (item, rgb, color_dets, yolo_dets) in enumerate(chosen, 1):
        p = out_dir / f"real_photo_example_{i}.png"
        side_by_side(rgb, color_dets, yolo_dets, p,
                     f"COCO val2017 {item['file_name']}  classes={','.join(item['classes'])}")
        example_paths.append(str(p))

    report = {
        "dataset": "COCO val2017 subset",
        "classes": list(CLASSES),
        "n_images": len(rows),
        "iou_threshold": IOU_THR,
        "note": ("YOLO-World is scored class-aware. Colour blobs have no object-class names, "
                 "so their class_found is a region overlap with the labeled box, not a named detection."),
        "color": summarize(rows, "color"),
        "yolo-world": summarize(rows, "yolo"),
        "images": [{k: row[k] for k in ("image_id", "file_name", "classes", "color", "yolo")}
                   for row in rows],
        "examples": example_paths,
    }
    (out_dir / "eval_real_photos.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("n_images", "color", "yolo-world", "examples")}, indent=2))


if __name__ == "__main__":
    main()
