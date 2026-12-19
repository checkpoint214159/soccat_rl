"""MuJoCo's native viewer as the playground front-end (alternative to the browser viewer).

Hold the arrow keys to drive (see KEYS; also shown in the window). The mouse is MuJoCo's own: double-click a body to
select it, then Ctrl + right-drag to push it, Ctrl + left-drag to twist it. Objects and the policy: API / LLM.
MuJoCo uses nearly every letter as a display toggle, so the keys here are the ones it leaves alone.
"""

from __future__ import annotations

import math
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np

from sim import SimCore

KEYS = [("Up / Down (hold)", "walk forward / back"), ("Left / Right (hold)", "turn"),
        ("Shift + Left / Right", "side-step"), ("Enter", "sit / stand up"), ("Home", "shove it over"),
        ("End", "lay it on its back"), ("Delete", "reset"), ("Double-click, then", "select a part,"),
        ("Ctrl + right-drag", "lift it / pull it around")]
SPEED, SIDE, TURN = 0.2, 0.1, 0.8      # commands well inside what the walkers track (below ~0.1 m/s they stand still)


PULL = 600.0    # mouse spring, N/m per kg pulled (MuJoCo's 100 is very weak for this robot); ~25 rad/s, stable at 60 updates/s


def carry(sim: SimCore, pert):
    """Mouse dragging, every frame (lock held): grab the robot as a whole; it keeps trying to get up meanwhile."""
    m, d = sim.model, sim.data
    b = pert.select
    if b > 0 and b != sim.trunk and not pert.active and m.body_rootid[b] == m.body_rootid[sim.trunk]:
        # an arm or a foot is too light to pull the rest up by: hold the trunk at the point that was clicked
        point = d.xpos[b] + d.xmat[b].reshape(3, 3) @ pert.localpos
        pert.select = sim.trunk
        pert.localpos[:] = d.xmat[sim.trunk].reshape(3, 3).T @ (point - d.xpos[sim.trunk])
    if pert.active and pert.select == sim.trunk and sim.fallen:
        sim._getup_attempt, sim._getup_gave_up = 0, False      # tries in the air do not count: it never gives up there


class Keys:
    """Arrow keys drive while held; the other keys act once per press."""

    def __init__(self, sim: SimCore):
        import glfw
        self.glfw, self.sim, self.window, self.driving = glfw, sim, None, False
        self.shoves = 0
        self.once = {glfw.KEY_ENTER: self.sit_or_stand, glfw.KEY_KP_ENTER: self.sit_or_stand, glfw.KEY_HOME: self.shove,
                     glfw.KEY_END: lambda: sim.lay_down("face_up"), glfw.KEY_DELETE: sim.reset_robot}

    def pressed(self, key: int):
        """MuJoCo's key callback: presses only, on its window thread."""
        self.window = self.window or self.glfw.get_current_context()     # needed to see when a key is let go
        if key in self.once:
            threading.Thread(target=self._do, args=(self.once[key],), daemon=True).start()   # never block the window

    def _do(self, action):
        try:
            action()
        except Exception as e:  # noqa: BLE001 - e.g. it has fallen: say so, keep the window alive
            self.sim.log(f"keyboard: {e}")

    def sit_or_stand(self):
        self.sim.stand_up() if self.sim.posture == "sit" else self.sim.sit()

    def shove(self):
        self.shoves += 1
        self.sim.push(0, 12 if self.shoves % 2 else -12, duration=0.12, frame="robot")

    def poll(self):
        """Called every frame: turn held arrow keys into a velocity command, and their release into a stop."""
        if self.window is None:
            return
        g = self.glfw
        down = lambda *ks: any(g.get_key(self.window, k) == g.PRESS for k in ks)  # noqa: E731
        fwd = down(g.KEY_UP) - down(g.KEY_DOWN)
        left = down(g.KEY_LEFT) - down(g.KEY_RIGHT)
        shift = down(g.KEY_LEFT_SHIFT, g.KEY_RIGHT_SHIFT)
        focused = g.get_window_attrib(self.window, g.FOCUSED)
        if (fwd or left) and focused:
            self.driving = True
            self.sim.set_command(SPEED * fwd, SIDE * left * shift, TURN * left * (not shift), source="gui")
        elif self.driving:
            self.driving = False
            self.sim.set_command(0, 0, 0, source="gui")


def run_native(sim: SimCore, stop: threading.Event):
    keys = Keys(sim)
    with sim.lock:
        viewer = mujoco.viewer.launch_passive(sim.model, sim.data, show_left_ui=False, show_right_ui=False,
                                              key_callback=keys.pressed)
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
    viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                      "\n".join(k for k, _ in KEYS), "\n".join(v for _, v in KEYS)))
    print("native viewer keys: " + "; ".join(f"{k}: {v}" for k, v in KEYS))
    sim.model.vis.map.stiffness = PULL
    weight, lift, carried = float(sim.model.body_subtreemass[sim.trunk]) * 9.81, 0.0, False
    last = sim.data.xpos[sim.trunk][:2].copy()
    while viewer.is_running() and not stop.is_set():
        keys.poll()
        with sim.lock:
            carry(sim, viewer.perturb)
            if not viewer.perturb.active:           # the view follows the robot, but not while the mouse carries it
                move = 0.15 * (sim.data.xpos[sim.trunk][:2] - last)
                viewer.cam.lookat[:2] += move
                last += move
            viewer.sync()                           # writes the mouse force
            held = viewer.perturb.active and viewer.perturb.select == sim.trunk
            lift = min(lift + 1 / 15, 1.0) if held else 0.0
            if held:                                # carry its weight too, or the mouse spring hardly lifts it
                sim.data.xfrc_applied[sim.trunk, 2] += lift * weight
                carried = True
            elif carried:                           # let go
                sim.data.xfrc_applied[sim.trunk] = 0
                carried = False
            c = viewer.cam
            az, el = math.radians(c.azimuth), math.radians(c.elevation)
            fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            pos = np.array(c.lookat) - c.distance * fwd
            sim.camera = {"position": pos.tolist(), "look_at": list(map(float, c.lookat)), "up": [0, 0, 1],
                          "fov_deg": float(sim.model.vis.global_.fovy), "aspect": 16 / 9,
                          "source": "native viewer"}
        time.sleep(1 / 60)
