"""MuJoCo's native viewer as the playground front-end (alternative to the browser viewer).

Interaction is MuJoCo's own: double-click a body to select it, Ctrl + right-drag to push it,
Ctrl + left-drag to twist it. Objects, policy and driving are controlled through the API / LLM.
"""

from __future__ import annotations

import math
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np

from sim import SimCore


def run_native(sim: SimCore, stop: threading.Event):
    with sim.lock:
        viewer = mujoco.viewer.launch_passive(sim.model, sim.data, show_left_ui=False)
        viewer.cam.lookat[:] = [0, 0, 0.1]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.0, 135, -20

    def set_camera(position=None, look_at=None):
        with sim.lock:
            look = np.array(look_at if look_at is not None else viewer.cam.lookat, float)
            pos = np.array(position, float) if position is not None else None
            if pos is None:
                return
            dv = look - pos
            dist = float(np.linalg.norm(dv))
            viewer.cam.lookat[:] = look
            viewer.cam.distance = dist
            viewer.cam.azimuth = math.degrees(math.atan2(dv[1], dv[0]))
            viewer.cam.elevation = math.degrees(math.asin(np.clip(dv[2] / dist, -1, 1)))

    sim.camera_setter = set_camera
    while viewer.is_running() and not stop.is_set():
        with sim.lock:
            viewer.sync()
            c = viewer.cam
            az, el = math.radians(c.azimuth), math.radians(c.elevation)
            fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            pos = np.array(c.lookat) - c.distance * fwd
            sim.camera = {"position": pos.tolist(), "look_at": list(map(float, c.lookat)), "up": [0, 0, 1],
                          "fov_deg": float(sim.model.vis.global_.fovy), "aspect": 16 / 9,
                          "source": "native viewer"}
        time.sleep(1 / 60)
