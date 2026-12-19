"""Copy a person's arms and head onto the robot (PROTOTYPE): camera -> MediaPipe pose -> /upper_pose.

The walking policy keeps the legs (and balance); this streams absolute shoulder pitch/roll and neck
yaw / head pitch targets, which the playground slews at 4 rad/s and releases 1 s after the last update.
It only sends while "Copy the person" is on in the viewer (or POST /mimic {"on": true}).

    # separate venv (MediaPipe wants its own numpy/opencv): see the README
    ../../llm/mimic-venv/bin/python -I playground/mimic.py --camera 0
    ../../llm/mimic-venv/bin/python -I playground/mimic.py --video clip.mp4     # a recording instead
    ../../llm/mimic-venv/bin/python -I playground/mimic.py --image photo.jpg    # print the angles once

Default is mirror mode (facing the robot, raise your right arm and it raises its left, like a mirror);
--no-mirror copies side for side.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE.parent.parent.parent / "llm" / "models" / "mimic" / "pose_landmarker_lite.task"
# MediaPipe pose landmark ids
NOSE, L_EAR, R_EAR, L_SH, R_SH, L_EL, R_EL, L_HIP, R_HIP = 0, 7, 8, 11, 12, 13, 14, 23, 24


def body_frame(w: np.ndarray) -> np.ndarray:
    """Rows: forward, left, up of the person's torso, from world landmarks w (33, 3) in any right-handed frame."""
    left = w[L_SH] - w[R_SH]
    up = (w[L_SH] + w[R_SH]) / 2 - (w[L_HIP] + w[R_HIP]) / 2
    left /= np.linalg.norm(left)
    up -= left * (up @ left)
    up /= np.linalg.norm(up)
    fwd = np.cross(left, up)
    return np.stack([fwd, left, up])


def arm_angles(w: np.ndarray, side: str, B: np.ndarray) -> tuple[float, float, float]:
    """(shoulder_pitch, shoulder_roll, confidence) for one arm, in the robot's convention (pitch + = arm
    forward, roll + = arm out; pitch is applied first, the roll servo sits in the arm top)."""
    sh, el = (w[L_SH], w[L_EL]) if side == "left" else (w[R_SH], w[R_EL])
    d = B @ (el - sh)
    d /= np.linalg.norm(d) + 1e-9
    f, l, u = d
    out = l if side == "left" else -l
    roll = math.asin(float(np.clip(out, -1, 1)))
    pitch = math.atan2(f, -u)
    return pitch, roll, math.cos(roll)   # pitch is ill-defined with the arm straight out sideways


def head_angles(w: np.ndarray, B: np.ndarray) -> tuple[float, float]:
    """(neck_yaw + = look left, head_pitch + = nod down) from nose vs the mid-ear point."""
    v = B @ (w[NOSE] - (w[L_EAR] + w[R_EAR]) / 2)
    yaw = math.atan2(v[1], max(v[0], 1e-3))
    pitch = math.atan2(-v[2], max(v[0], 1e-3))   # raw: the nose sits below the ear line even when level
    return yaw, pitch


def facing_camera(w: np.ndarray, vis: np.ndarray, max_deg: float = 22.0) -> bool:
    """Is the face turned to the camera? Nose against the mid-ear point, in the camera's frame (x right, y down, z away).
    Head direction, not the eyes: good enough for "someone is looking at me"."""
    if min(vis[i] for i in (NOSE, L_EAR, R_EAR)) < 0.5:
        return False
    v = w[NOSE] - (w[L_EAR] + w[R_EAR]) / 2
    return bool(-v[2] > 0 and abs(math.degrees(math.atan2(v[0], -v[2]))) < max_deg)


def pose_from_landmarks(w: np.ndarray, vis: np.ndarray, mirror: bool = True, prev: dict | None = None,
                        head_zero: float = 0.35) -> dict:
    """Robot joint targets from 33 world landmarks (+ visibility). Arms the camera does not see well keep
    their previous value (or are left out)."""
    B = body_frame(w)
    out = {}
    for side in ("left", "right"):
        ids = (L_SH, L_EL) if side == "left" else (R_SH, R_EL)
        if min(vis[i] for i in ids) < 0.5:
            continue
        pitch, roll, conf = arm_angles(w, side, B)
        robot_side = ({"left": "right", "right": "left"}[side]) if mirror else side
        out[f"{robot_side}_shoulder_roll"] = roll
        if conf > 0.3:
            out[f"{robot_side}_shoulder_pitch"] = pitch
        elif prev and f"{robot_side}_shoulder_pitch" in prev:
            out[f"{robot_side}_shoulder_pitch"] = prev[f"{robot_side}_shoulder_pitch"]
    if min(vis[i] for i in (NOSE, L_EAR, R_EAR)) > 0.5:
        yaw, pitch = head_angles(w, B)
        out["neck_yaw"] = -yaw if mirror else yaw
        out["head_pitch"] = pitch - head_zero   # head_zero: the person's level-head raw pitch (calibrated)
    return out


class Detector:
    def __init__(self, model: Path, video: bool):
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        if not model.is_file():
            raise SystemExit(f"pose model not found: {model} (see the README: pose_landmarker_lite.task)")
        opts = vision.PoseLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE, num_poses=1)
        self.lm = vision.PoseLandmarker.create_from_options(opts)
        self.video = video

    def __call__(self, rgb: np.ndarray, t_ms: int = 0):
        import mediapipe as mp
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        r = self.lm.detect_for_video(img, t_ms) if self.video else self.lm.detect(img)
        if not r.pose_world_landmarks:
            return None, None
        w = np.array([[p.x, p.y, p.z] for p in r.pose_world_landmarks[0]], float)
        vis = np.array([p.visibility if p.visibility is not None else 1.0 for p in r.pose_landmarks[0]])
        return w, vis


def _post(api: str, path: str, body: dict | None = None, method: str = "POST"):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(api + path, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=2) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=0)
    src.add_argument("--video", type=Path)
    src.add_argument("--image", type=Path)
    ap.add_argument("--api", default="http://127.0.0.1:8765")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--hz", type=float, default=15.0)
    ap.add_argument("--no-watch", action="store_true", help="do not report whether someone is looking at the camera")
    ap.add_argument("--always", action="store_true", help="send even when 'Copy the person' is off")
    a = ap.parse_args()
    import cv2

    if a.image:
        bgr = cv2.imread(str(a.image))
        if bgr is None:
            raise SystemExit(f"cannot read {a.image}")
        w, vis = Detector(a.model, video=False)(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        print("no person found" if w is None else f"facing the camera: {facing_camera(w, vis)}")
        print("" if w is None else
              json.dumps({k: round(v, 2) for k, v in pose_from_landmarks(w, vis, not a.no_mirror).items()}))
        return

    cap = cv2.VideoCapture(str(a.video) if a.video else a.camera)
    if not cap.isOpened():
        raise SystemExit("cannot open the camera / video")
    det, prev, smooth = Detector(a.model, video=True), None, {}
    calib: list[float] = []    # the first 15 frames with a face: the person's level head = head pitch 0
    t0, n, last_check, last_look, enabled = time.time(), 0, 0.0, 0.0, a.always
    print(f"mimic: streaming to {a.api} (enable 'Copy the person' in the viewer); ctrl-c to stop", flush=True)
    try:
        while True:
            tick = time.time()
            ok, bgr = cap.read()
            if not ok:
                break
            if not a.always and tick - last_check > 0.5:
                try:
                    enabled = bool(_post(a.api, "/mimic", None, "GET").get("on"))
                except OSError:
                    enabled = False
                last_check = tick
            if not enabled and not a.no_watch and tick - last_look > 0.25:   # is somebody looking? (the robot waves)
                last_look = tick
                w, vis = det(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), int((tick - t0) * 1000))
                try:
                    _post(a.api, "/person", {"looking": w is not None and facing_camera(w, vis)})
                except OSError:
                    pass
            if enabled:
                w, vis = det(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), int((tick - t0) * 1000))
                if w is not None and len(calib) < 15:
                    if min(vis[i] for i in (NOSE, L_EAR, R_EAR)) > 0.5:
                        calib.append(head_angles(w, body_frame(w))[1])
                        if len(calib) == 15:
                            print("head calibrated (look straight at the camera for the first second)", flush=True)
                    continue
                if w is not None:
                    pose = pose_from_landmarks(w, vis, not a.no_mirror, prev, float(np.median(calib)))
                    smooth = {k: (0.5 * v + 0.5 * smooth[k]) if k in smooth else v for k, v in pose.items()}
                    prev = smooth
                    if smooth:
                        try:
                            _post(a.api, "/upper_pose", {"pose": smooth})
                        except OSError as e:
                            print(f"playground not reachable: {e}", flush=True)
                n += 1
                if n % 60 == 0:
                    print(f"{n / (time.time() - t0):.1f} fps; " +
                          ", ".join(f"{k} {v:+.2f}" for k, v in smooth.items()), flush=True)
            time.sleep(max(0.0, 1.0 / a.hz - (time.time() - tick)))
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()


if __name__ == "__main__":
    main()
