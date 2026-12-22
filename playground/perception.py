"""What the robot sees through its own head camera (PROTOTYPE): colour + depth -> objects with positions.

Stands in for the on-board perception (camera + ToF depth, a detector on the NPU), working only from the
rendered eye image and its depth map, never from the simulator's object list:
  1. depth -> a 3D point per pixel (pinhole model of the eye camera) -> drop the floor (points within
     6 mm of z = 0), the sky and anything beyond 2.5 m;
  2. colour: keep strongly coloured pixels and give each the nearest prop colour (the robot itself is
     unsaturated cream);
  3. connected blobs per colour -> size class from the blob's height above the floor (3 cm small cube,
     5 cm cube, 6 cm ball, 10 cm box) and the centre from its visible surface pushed back by half the size.
A memory keeps every object seen, in world coordinates, with when it was last seen; objects out of view
keep their last estimate. Labels are "<kind>_<colour>", the same names the simulator uses.
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy import ndimage

COLOR_RGB = {"red": (0.9, 0.2, 0.2), "blue": (0.2, 0.4, 0.95), "green": (0.2, 0.8, 0.3),
             "yellow": (0.95, 0.85, 0.2), "purple": (0.6, 0.3, 0.85), "orange": (1.0, 0.55, 0.1)}
# (kind, top height above the floor in m, half size used to recentre)
SIZE_CLASSES = (("small_cube", 0.030, 0.015), ("cube", 0.050, 0.025), ("ball", 0.060, 0.03), ("big_box", 0.100, 0.05),
                ("big_ball", 0.135, 0.07), ("crate", 0.160, 0.08), ("big_crate", 0.200, 0.10))
MAX_RANGE, FLOOR_EPS, MIN_PIXELS = 2.5, 0.006, 12


def _hue(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    d = np.maximum(mx - mn, 1e-6)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4))
    return h * 60.0


REF_HUE = {c: float(_hue(np.array(v, np.float32))) for c, v in COLOR_RGB.items()}


def detect(rgb: np.ndarray, depth: np.ndarray, cam_pos: np.ndarray, cam_mat: np.ndarray, fovy_deg: float,
           cut: list | None = None) -> list[dict]:
    """rgb (H, W, 3) uint8, depth (H, W) metres along the view axis, camera pose in the world (MuJoCo
    convention: looks along -z, x right, y up). Returns detections with world positions."""
    H, W = depth.shape
    f = (H / 2) / math.tan(math.radians(fovy_deg) / 2)
    v, u = np.mgrid[0:H, 0:W]
    pc = np.stack([(u - W / 2 + 0.5) / f * depth, -(v - H / 2 + 0.5) / f * depth, -depth], -1)
    pw = pc @ cam_mat.T + cam_pos
    valid = (depth > 0.02) & (depth < MAX_RANGE) & (pw[..., 2] > FLOOR_EPS)
    x = rgb.astype(np.float32) / 255.0
    mx, mn = x.max(-1), x.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    colored = valid & (sat > 0.45) & (mx > 0.25)
    hue = _hue(x)
    names = list(REF_HUE)
    dh = np.stack([np.abs((hue - REF_HUE[c] + 180) % 360 - 180) for c in names], -1)
    best = dh.argmin(-1)
    out = []
    for ci, cname in enumerate(names):
        mask = colored & (best == ci) & (dh[..., ci] < 22)
        if mask.sum() < MIN_PIXELS:
            continue
        lab, n = ndimage.label(mask)
        for k in range(1, n + 1):
            m = lab == k
            npx = int(m.sum())
            if npx < MIN_PIXELS:
                continue
            ys, xs = np.nonzero(m)
            if ys.min() <= 1 or xs.min() <= 1 or ys.max() >= H - 2 or xs.max() >= W - 2:
                if cut is not None:   # cut off by the image edge: its size and shape would be wrong
                    c = pw[m][:, :2].mean(0)
                    cut.append({"color": cname, "pixels": npx, "position": [float(c[0]), float(c[1])],
                                "range_m": round(float(np.linalg.norm(c - cam_pos[:2])), 3)})
                continue
            pts = pw[m]
            top = float(np.percentile(pts[:, 2], 95))
            # size class from the measured top (cube 0.050, ball 0.057-0.058 in tests; the outline is no help:
            # a cube seen corner-on looks as round as a ball)
            kind, _, half = min(SIZE_CLASSES, key=lambda s: abs(s[1] - top))
            if kind in ("cube", "ball"):
                kind, half = ("ball", 0.03) if top > 0.054 else ("cube", 0.025)
            surf = pts[:, :2].mean(0)
            view = surf - cam_pos[:2]
            view /= max(np.linalg.norm(view), 1e-6)
            centre = surf + view * half * 0.8      # the visible face is the near side: push back
            out.append({"id": f"{kind}_{cname}", "kind": kind, "color": cname, "position": [float(centre[0]),
                        float(centre[1]), float(half)], "pixels": npx, "top_m": round(top, 3),
                        "range_m": round(float(np.linalg.norm(centre - cam_pos[:2])), 3)})
    # a highlight or shadow on one object can read as another colour: drop a blob sitting on a much bigger one
    out = [d for d in out if not any(o is not d and o["pixels"] > 3 * d["pixels"] and
                                     math.dist(o["position"][:2], d["position"][:2]) < 0.05 for o in out)]
    # one detection per label: keep the biggest blob (a split blob or a second object of the same kind/colour
    # cannot be told apart here)
    best_by_id: dict[str, dict] = {}
    for d in out:
        if d["id"] not in best_by_id or d["pixels"] > best_by_id[d["id"]]["pixels"]:
            best_by_id[d["id"]] = d
    return list(best_by_id.values())


def detect_by_floor(rgb: np.ndarray, cam_pos: np.ndarray, cam_mat: np.ndarray, fovy_deg: float) -> list[dict]:
    """The same from the colour picture alone, as one camera on a known height can do it: a thing stands on the floor, so the
    lowest line of sight that still meets it says how far away it is, and the highest one how tall it is. The error grows with
    the square of the distance (1 deg of camera tilt is 7 cm at 1 m, 30 cm at 2 m); `sigma` carries that to the memory.
    cam_pos: height above the floor. A thing with something in front of its foot reads too far away."""
    H, W = rgb.shape[:2]
    f = (H / 2) / math.tan(math.radians(fovy_deg) / 2)
    x = rgb.astype(np.float32) / 255.0
    mx, mn = x.max(-1), x.min(-1)
    colored = ((mx - mn) / np.maximum(mx, 1e-6) > 0.45) & (mx > 0.25)
    names = list(REF_HUE)
    hue = _hue(x)
    dh = np.stack([np.abs((hue - REF_HUE[c] + 180) % 360 - 180) for c in names], -1)
    best, h, out = dh.argmin(-1), float(cam_pos[2]), []

    def slope(v, u):
        """(tangent of the elevation, direction on the floor) of a pixel's line of sight"""
        d = cam_mat @ np.array([(u - W / 2) / f, -(v - H / 2) / f, -1.0])
        n = math.hypot(d[0], d[1])
        return d[2] / n, d[:2] / n
    for ci, cname in enumerate(names):
        lab, n = ndimage.label(colored & (best == ci) & (dh[..., ci] < 22))
        for k, box in enumerate(ndimage.find_objects(lab), 1):
            m = lab[box] == k
            top, left, bottom, right = box[0].start, box[1].start, box[0].stop, box[1].stop
            if m.sum() < MIN_PIXELS or top <= 1 or left <= 1 or bottom >= H - 1 or right >= W - 1:
                continue
            u = 0.5 * (left + right)
            low, way = slope(bottom, u)
            high, _ = slope(top, u)
            if low > -0.05:                                  # its foot is at the horizon: too far to say, or not on the floor
                continue
            wide = (right - left) / f
            fits = []
            for kind, _, half in SIZE_CLASSES:
                if "ball" in kind:                           # the line of sight touches it below its middle
                    c = h / -low
                    for _ in range(5):
                        r = math.hypot(c, h - half)
                        c = (h - half) / math.tan(max(math.atan(-low) - math.asin(min(half / r, 0.99)), 0.03))
                    r = math.hypot(c, h - half)
                    up, w = math.tan(math.asin(min(half / r, 0.99)) - math.atan((h - half) / c)), 2 * half / r
                else:                                        # near foot, far upper edge
                    near = h / -low
                    c = near + half * 1.1
                    up, w = (2 * half - h) / (c + (half if h > 2 * half else -half)), 2 * half * 1.2 / math.hypot(near + half, h - half)
                if c > 0:
                    fits.append(((up - high) ** 2 + 0.1 * (w - wide) ** 2, kind, half, c))
            _, kind, half, c = min(fits)
            if c > MAX_RANGE:
                continue
            p = cam_pos[:2] + way * c
            out.append({"id": f"{kind}_{cname}", "kind": kind, "color": cname, "position": [float(p[0]), float(p[1]), float(half)],
                        "pixels": int(m.sum()), "top_m": round(2 * half, 3), "range_m": round(c, 3), "sigma": 0.02 + 0.08 * c * c})
    out = [d for d in out if not any(o is not d and o["pixels"] > 3 * d["pixels"] and
                                     math.dist(o["position"][:2], d["position"][:2]) < 0.05 for o in out)]
    by_id: dict[str, dict] = {}
    for d in sorted(out, key=lambda d: d["pixels"]):
        by_id[d["id"]] = d
    return list(by_id.values())


class ObjectMemory:
    """Objects the robot has seen, in world coordinates, with the time they were last seen."""

    def __init__(self):
        self.objects: dict[str, dict] = {}

    def update(self, detections: list[dict], t: float, fov_check=None):
        """Associate each detection with a remembered object of the same colour within 10 cm (whatever kind it
        was labelled), so one odd view cannot create a phantom; the kind is a running vote over views."""
        seen = set()
        for d in detections:
            p = np.array(d["position"])
            near = [k for k, o in self.objects.items() if o["color"] == d["color"] and k not in seen
                    and np.linalg.norm(np.array(o["position"][:2]) - p[:2]) < max(0.10, 3 * math.hypot(d.get("sigma", 0), o.get("sigma", 0)))]
            key = min(near, key=lambda k: np.linalg.norm(np.array(self.objects[k]["position"][:2]) - p[:2])) \
                if near else None
            if key is None:
                votes = {d["kind"]: 1}
            else:
                o = self.objects.pop(key)
                votes = dict(o["votes"])
                votes[d["kind"]] = votes.get(d["kind"], 0) + 1
                if "sigma" in d and "sigma" in o:                   # the better look counts for more; old looks fade
                    old = math.hypot(o["sigma"], 0.02)
                    a = old ** 2 / (old ** 2 + d["sigma"] ** 2)
                    p = a * p + (1 - a) * np.array(o["position"])
                    d = {**d, "sigma": math.sqrt(1 - a) * old}
                elif t - o["last_seen_s"] < 1.0:
                    p = 0.5 * p + 0.5 * np.array(o["position"])    # light smoothing of a tracked object
            kind = max(votes, key=votes.get)
            oid = f"{kind}_{d['color']}"
            self.objects[oid] = {**d, "id": oid, "kind": kind, "votes": votes,
                                 "position": [float(v) for v in p], "last_seen_s": t}
            seen.add(oid)
        if fov_check is not None:   # an object that should be in view but was not seen is gone (moved / removed)
            for oid in [k for k, o in self.objects.items() if k not in seen and fov_check(o["position"])]:
                self.objects[oid]["missing"] = self.objects[oid].get("missing", 0) + 1
                if self.objects[oid]["missing"] >= 3:
                    del self.objects[oid]
        for oid in seen:
            self.objects[oid]["missing"] = 0

    def clear(self):
        self.objects.clear()
