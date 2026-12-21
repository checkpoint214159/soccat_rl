"""Browser viewer + controls for the playground, on viser / mjviser (the viewer mjlab uses).

- Drag the orange gizmo to move the pusher sphere into the robot (or into objects).
- Click on the floor: place the pusher / walk the robot there / spawn an object (see "Click does").
- Sidebar: policy switch, manual drive sliders, spawn / clear objects, reset, pushes, follow camera.
The user's camera pose is published to the SimCore so the LLM knows what the human is looking at.
"""

from __future__ import annotations

import math
import threading
import time

import mujoco
import numpy as np
import viser
from mjviser import ViserMujocoScene

from greeter import PEOPLE
from sim import OBJECT_KINDS, PUSHER_PARK, PUSHER_RADIUS, SimCore

CLICK_ACTIONS = ["place pusher", "walk robot here", "spawn object here", "nothing"]


class ViserUI:
    def __init__(self, sim: SimCore, host="127.0.0.1", port=8080):
        self.sim = sim
        self.server = viser.ViserServer(host=host, port=port, label="SoCCat playground")
        self.server.scene.set_up_direction("+z")
        self.scene = ViserMujocoScene(self.server, sim.model, num_envs=1)
        self.scene.camera_tracking_enabled = False      # keep viewer coordinates == world coordinates
        self.rdata = mujoco.MjData(sim.model)
        self.api_log: list[str] = []
        self.last_robot_xy = None
        sim.camera_setter = self.set_camera
        sim.on_api_action = self.note_api
        self._build_gui()
        self._build_interaction()

        @self.server.on_client_connect
        def _(client: viser.ClientHandle):
            x, y, _ = sim.robot_xy_yaw()
            client.camera.position = (x + 0.8, y - 0.8, 0.5)
            client.camera.look_at = (x, y, 0.1)
            client.camera.up_direction = (0.0, 0.0, 1.0)

            @client.camera.on_update
            def _(cam: viser.CameraHandle):
                sim.camera = {"position": list(map(float, cam.position)), "look_at": list(map(float, cam.look_at)),
                              "up": list(map(float, cam.up_direction)), "fov_deg": math.degrees(cam.fov),
                              "aspect": float(cam.aspect), "source": f"viewer client {client.client_id}"}

    # -- GUI -----------------------------------------------------------------------------------
    def _build_gui(self):
        g, sim = self.server.gui, self.sim
        self.status = g.add_markdown("starting...")

        with g.add_folder("Talk to the robot"):
            self.talk = g.add_text("Say", initial_value="")
            send = g.add_button("Send")
            self.play_cb = g.add_checkbox("Free play: do your own thing", initial_value=False,
                                          hint="the language model picks what to do next (needs agent.py); Stop ends it")
            # (not when it only caught up with the sim)
            self.play_cb.on_update(lambda _: self.play_cb.value != sim.free_play and sim.set_free_play(self.play_cb.value))
            self.robot_says = g.add_markdown("_(start playground/llm/agent.py --voice)_")
            self.voice_dd = g.add_dropdown("Voice", ("Off", "Always listening", "Hold to talk"), initial_value="Off",
                                           hint="microphone input (agent.py --voice transcribes it with whisper.cpp)")
            self.hold_btn = g.add_button("Hold to talk", icon=None, visible=False)
            self.voice_md = g.add_markdown("")

            @self.voice_dd.on_update
            def _(_):
                mode = {"Off": "off", "Always listening": "listen", "Hold to talk": "hold"}[self.voice_dd.value]
                sim.mic["mode"] = mode
                self.hold_btn.visible = mode == "hold"

            @self.hold_btn.on_hold(callback_hz=10.0)
            def _(_):
                sim.mic["hold_until"] = time.time() + 0.35   # released = no callback for 0.35 s

            @send.on_click
            def _(_):
                if self.talk.value.strip():
                    sim.hear(self.talk.value)
                    self.talk.value = ""

        with g.add_folder("Robot's view"):
            self.percept_dd = g.add_dropdown("Objects known from", ("Simulator (exact)", "Its own eyes"),
                                             initial_value="Simulator (exact)",
                                             hint="own eyes: the LLM and behaviours only know objects the head "
                                                  "camera has seen (colour + depth), where it last saw them")
            look = g.add_button("Look around")
            self.percept_md = g.add_markdown("")

            @self.percept_dd.on_update
            def _(_):
                sim.perception_mode = "eye" if self.percept_dd.value == "Its own eyes" else "truth"
                if sim.perception_mode == "truth":
                    self.percept_md.content = ""

            look.on_click(lambda _: self._try(lambda: sim.look_around(1.0)))

            mimic = self.mimic_cb = g.add_checkbox("Copy the person (arms + head; stands still)", initial_value=False,
                                   hint="needs playground/mimic.py running with a camera (see README)")

            @mimic.on_update
            def _(_):
                if mimic.value != sim.mimic_on:      # else it only caught up with the API
                    sim.set_mimic(mimic.value)

        with g.add_folder("Policy"):
            self.policy_dd = g.add_dropdown("Policy", tuple(sim.registry.names()), initial_value=sim.policy.name)
            self.policy_desc = g.add_markdown(self._policy_md())

            @self.policy_dd.on_update
            def _(_):
                name = self.policy_dd.value
                if name != sim.policy.name:
                    threading.Thread(target=self._switch_policy, args=(name,), daemon=True).start()

        with g.add_folder("Drive (manual)"):
            lim = sim.policy_limits()
            self.sl = {k: g.add_slider(lbl, min=lim[k][0], max=lim[k][1], step=0.01, initial_value=0.0)
                       for k, lbl in (("vx", "forward m/s"), ("vy", "left m/s"), ("wz", "turn rad/s"))}
            for s in self.sl.values():
                s.on_update(lambda _: sim.set_command(self.sl["vx"].value, self.sl["vy"].value,
                                                     self.sl["wz"].value, source="gui"))
            bs, bu = g.add_button("Sit (crouch)"), g.add_button("Stand up")
            bs.on_click(lambda _: self._try(sim.sit))
            bu.on_click(lambda _: self._try(sim.stand_up))
            b = g.add_button("Stop")

            @b.on_click
            def _(_):
                sim.stop()
                for s in self.sl.values():
                    s.value = 0.0

        with g.add_folder("Click on the floor does"):
            self.click_dd = g.add_dropdown("Action", tuple(CLICK_ACTIONS), initial_value=CLICK_ACTIONS[0])
            self.kind_dd = g.add_dropdown("Object", tuple(OBJECT_KINDS), initial_value="big_crate")

        with g.add_folder("Objects"):
            b1, b2 = g.add_button("Spawn in front of robot"), g.add_button("Clear all objects")
            b1.on_click(lambda _: self._try(lambda: sim.spawn(self.kind_dd.value)))
            b2.on_click(lambda _: sim.clear_objects())
            b3, b4 = g.add_button("Keep pushing the nearest"), g.add_button("Stop")
            b3.on_click(lambda _: self._try(self._push_nearest))
            b4.on_click(lambda _: sim.stop())

        with g.add_folder("Steps"):
            b1, b2 = g.add_button("Put steps in front of the robot"), g.add_button("Remove the steps")
            b1.on_click(lambda _: self._try(lambda: sim.place_steps()))
            b2.on_click(lambda _: self._try(lambda: sim.place_steps(remove=True)))
            who = g.add_dropdown("Person", list(PEOPLE), hint="stand-ins; the stranger is not enrolled")
            p1, p2 = g.add_button("Put the person 2 m ahead"), g.add_button("Remove the person")
            p1.on_click(lambda _: self._try(lambda: sim.place_person(who.value)))
            p2.on_click(lambda _: self._try(lambda: sim.place_person(who.value, remove=True)))
            t1, t2 = g.add_button("Put the robot on a table"), g.add_button("Remove the table")
            t1.on_click(lambda _: self._try(lambda: sim.place_table()))
            t2.on_click(lambda _: self._try(lambda: sim.place_table(remove=True)))
            guard = g.add_checkbox("Keep off edges", sim.ledge_guard, hint="stop before walking off an edge; small steps stay allowed")
            guard.on_update(lambda _: self._try(lambda: sim.set_ledge_guard(guard.value)))
            hold = g.add_checkbox("Walk straight (hold heading)", sim.heading_hold,
                                  hint="told to walk without turning, steer back when it drifts; off shows the bare model")
            hold.on_update(lambda _: setattr(sim, "heading_hold", hold.value))
            g.add_button("Climb (again: down the other side)").on_click(lambda _: self._try(sim.climb))
            self.stairs_cb = g.add_checkbox("Stairs walking", initial_value=False,
                                            hint="drive with the stairs walker all the time, e.g. to steer over the steps by hand")
            self.stairs_cb.on_update(lambda _: self._try(lambda: sim.set_stairs_mode(self.stairs_cb.value)))

        with g.add_folder("Pusher sphere"):
            self.pusher_cb = g.add_checkbox("Enabled", initial_value=False)
            self.pusher_h = g.add_slider("Height (m)", min=PUSHER_RADIUS, max=0.3, step=0.005, initial_value=0.08)

            @self.pusher_cb.on_update
            def _(_):
                if self.pusher_cb.value:
                    x, y, yaw = sim.robot_xy_yaw()
                    p = (x - 0.25 * math.cos(yaw), y - 0.25 * math.sin(yaw), self.pusher_h.value)
                    sim.set_pusher(p)
                    self.gizmo.position = p
                else:
                    sim.set_pusher(enabled=False)
                self.gizmo.visible = self.pusher_cb.value

            @self.pusher_h.on_update
            def _(_):
                if sim.pusher_enabled:
                    p = np.array(self.gizmo.position, float)
                    p[2] = self.pusher_h.value
                    sim.set_pusher(p)
                    self.gizmo.position = tuple(p)

        with g.add_folder("Robot"):
            b1, b2 = g.add_button("Stand up here"), g.add_button("Reset to origin")
            b1.on_click(lambda _: sim.reset_robot())
            b2.on_click(lambda _: sim.reset_robot(0.0, 0.0, 0.0))
            self.getup_cb = g.add_checkbox("Try to get up after a fall", initial_value=sim.auto_getup,
                                           disabled=not (sim.getup_policy or sim.getup_routines.knots),
                                           hint="trained get-up policy; up to 5 tries")
            self.getup_cb.on_update(lambda _: setattr(sim, "auto_getup", self.getup_cb.value))
            g.add_button("Kick the nearest ball").on_click(lambda _: self._try(lambda: sim.kick()))
            g.add_button("Greet people").on_click(lambda _: self._try(lambda: sim.greet_people()))
            g.add_button("Chase the ball").on_click(lambda _: self._try(lambda: sim.chase_ball()))
            g.add_button("Wave").on_click(lambda _: self._try(lambda: sim.wave()))
            g.add_button("Raise a hand").on_click(lambda _: self._try(lambda: sim.raise_hand()))
            self.greet_cb = g.add_checkbox("Wave when someone looks at it", initial_value=sim.greet,
                                           hint="look at its face from the front, within 2 m, for a few seconds")
            self.greet_cb.on_update(lambda _: setattr(sim, "greet", self.greet_cb.value))
            self.dont_cb = g.add_checkbox("Don't stop: carry on after a fall", initial_value=sim.dont_stop,
                                          hint="finish any action after getting up; gives up after 5 falls in a minute")
            self.dont_cb.on_update(lambda _: setattr(sim, "dont_stop", self.dont_cb.value))
            self.lay_dd = g.add_dropdown("Lay it down", ("face_down", "face_up", "left_side", "right_side", "rump_sit"))
            g.add_button("Lay it down and let it get up").on_click(
                lambda _: self._try(lambda: sim.lay_down(self.lay_dd.value)))
            self.auto_cb = g.add_checkbox("Reset if it stays down", initial_value=sim.auto_reset)
            self.auto_cb.on_update(lambda _: setattr(sim, "auto_reset", self.auto_cb.value))
            self.push_n = g.add_slider("Push force (N)", min=1.0, max=20.0, step=0.5, initial_value=6.0)
            for lbl, fx, fy in (("Push from behind", 1, 0), ("Push from front", -1, 0),
                                ("Push from left", 0, -1), ("Push from right", 0, 1)):
                b = g.add_button(lbl)
                b.on_click(lambda _, fx=fx, fy=fy: sim.push(fx * self.push_n.value, fy * self.push_n.value,
                                                             duration=0.15, frame="robot"))

        with g.add_folder("View"):
            self.follow_cb = g.add_checkbox("Camera follows robot", initial_value=True)
            self.pause_cb = g.add_checkbox("Pause", initial_value=False)
            self.pause_cb.on_update(lambda _: setattr(sim, "paused", self.pause_cb.value))
            self.speed_dd = g.add_dropdown("Sim speed", ("0.25", "0.5", "1.0", "2.0"), initial_value="1.0")
            self.speed_dd.on_update(lambda _: setattr(sim, "speed", float(self.speed_dd.value)))

        with g.add_folder("LLM / API activity"):
            self.activity = g.add_markdown("_none yet_")

    def _policy_md(self) -> str:
        info = self.sim.policy_info()
        return f"<small>{info.get('description', '')}</small>"

    def _switch_policy(self, name):
        self._try(lambda: self.sim.set_policy(name))
        self.policy_desc.content = self._policy_md()

    def _try(self, fn):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - surfaced in the sidebar
            self.sim.log(f"error: {e}")

    # -- pusher gizmo + floor clicks -----------------------------------------------------------
    def _build_interaction(self):
        sim = self.sim
        self.gizmo = self.server.scene.add_transform_controls(
            "/pusher_gizmo", scale=0.12, disable_rotations=True, position=tuple(PUSHER_PARK), visible=False)

        @self.gizmo.on_update
        def _(_):
            if self.pusher_cb.value:
                sim.set_pusher(self.gizmo.position)

        self.click_marker = self.server.scene.add_icosphere("/click_marker", radius=0.008, color=(255, 255, 0),
                                                            position=(0, 0, -1.0))

        @self.server.scene.on_pointer_event(event_type="click")
        def _(ev: viser.ScenePointerEvent):
            if ev.ray_origin is None or ev.ray_direction is None:
                return
            o, d = np.array(ev.ray_origin, float), np.array(ev.ray_direction, float)
            if d[2] >= -1e-6:
                return  # clicked the sky
            p = o + d * (-o[2] / d[2])
            self.click_marker.position = (p[0], p[1], 0.002)
            act = self.click_dd.value
            if act == "place pusher":
                q = (p[0], p[1], self.pusher_h.value)
                self.pusher_cb.value = True   # fires the checkbox handler only on change
                sim.set_pusher(q)
                self.gizmo.position, self.gizmo.visible = q, True
            elif act == "walk robot here":
                self._try(lambda: sim.walk_to(p[0], p[1]))
            elif act == "spawn object here":
                self._try(lambda: sim.spawn(self.kind_dd.value, p[0], p[1]))

    # -- hooks used by the API -----------------------------------------------------------------
    def set_camera(self, position=None, look_at=None):
        clients = list(self.server.get_clients().values())
        if not clients:
            if position is not None:
                self.sim.camera["position"] = list(position)
            if look_at is not None:
                self.sim.camera["look_at"] = list(look_at)
            self.sim.camera["source"] = "api (no viewer connected)"
            return
        for c in clients:
            with c.atomic():
                if position is not None:
                    c.camera.position = tuple(position)
                if look_at is not None:
                    c.camera.look_at = tuple(look_at)
        self.follow_cb.value = False   # an explicit camera move by the LLM shouldn't be dragged away

    def _push_nearest(self):
        objs = self.sim.state()["objects"]
        if not objs:
            raise RuntimeError("no object to push: spawn one first (or look around)")
        near = min(objs, key=lambda o: o["relative_to_robot"]["distance_m"])
        return self.sim.push_object(near["id"], distance=None)

    def note_api(self, route, body):
        t = time.strftime("%H:%M:%S")
        self.api_log = (self.api_log + [f"`{t}` **{route}** {body if body else ''}"])[-8:]

    # -- render loop ---------------------------------------------------------------------------
    def run(self, stop: threading.Event, fps=30.0):
        sim, k = self.sim, 0
        while not stop.is_set():
            t0 = time.perf_counter()
            with sim.lock:
                mujoco.mj_copyData(self.rdata, sim.model, sim.data)
                x, y, _ = sim.robot_xy_yaw()
                pusher = sim.data.mocap_pos[sim.pusher_mocap].copy()
            self.scene.update_from_mjdata(self.rdata)
            if self.follow_cb.value and self.last_robot_xy is not None:
                dx, dy = x - self.last_robot_xy[0], y - self.last_robot_xy[1]
                if abs(dx) + abs(dy) > 1e-4:
                    for c in self.server.get_clients().values():
                        with c.atomic():
                            c.camera.position = tuple(np.array(c.camera.position) + [dx, dy, 0])
                            c.camera.look_at = tuple(np.array(c.camera.look_at) + [dx, dy, 0])
            self.last_robot_xy = (x, y)
            if sim.pusher_enabled and np.linalg.norm(np.array(self.gizmo.position) - pusher) > 1e-3 \
                    and k % 5 == 0:
                self.gizmo.position = tuple(pusher)     # moved by the API
                self.gizmo.visible = True
            if k % 8 == 0:
                self._update_status()
            k += 1
            time.sleep(max(0.0, 1.0 / fps - (time.perf_counter() - t0)))

    def _update_status(self):
        st = self.sim.state()
        r, c, b = st["robot"], st["command"], st["behaviour"]
        lines = [f"**t = {st['time_s']:.1f} s** · policy **{st['policy']['name']}**",
                 f"robot ({r['position'][0]:+.2f}, {r['position'][1]:+.2f}) m, yaw {r['yaw_deg']:+.0f}°"
                 + (" · **FALLEN**" if r["fallen"] else "")
                 + (f" · getting up ({r['getting_up']['pose'].replace('_', ' ')}, try {r['getting_up']['attempt']})"
                    if r.get("getting_up") else ""),
                 f"speed fwd {r['velocity']['forward_mps']:+.2f} left {r['velocity']['left_mps']:+.2f} m/s, "
                 f"turn {r['velocity']['yaw_rate_radps']:+.2f} rad/s",
                 f"command ({c['vx']:+.2f}, {c['vy']:+.2f}, {c['wz']:+.2f}) from {c['source']}"]
        if b:
            lines.append(f"behaviour #{b['id']} {b['kind']}: {b['status']} {b['message']}")
            if b["kind"] == "greeter":
                lines.append(f"greeter: **{b['params']['state']}** {b['params']['person'] or ''}, greeted {b['params']['greeted']}")
        self.status.content = "  \n".join(lines)
        if self.sim.perception_mode == "eye":
            objs = st["objects"]
            self.percept_md.content = ("Seen: " + ", ".join(f"{o['id']} ({o['relative_to_robot']['distance_m']:.2f} m, "
                                                         f"{o['seen_s_ago']:.0f} s ago)" for o in objs)) if objs \
                else "_nothing seen yet: look around_"
        m = self.sim.mic
        self.voice_md.content = "" if m["mode"] == "off" else f"Voice: _{m['status']}_"
        said = [e for e in st["recent_events"] if "robot says" in e or "agent:" in e]
        if said:
            self.robot_says.content = "  \n".join(said[-3:])
        ev = "  \n".join(st["recent_events"][-5:])
        if self.play_cb.value != self.sim.free_play:          # switched by voice, the API or Stop
            self.play_cb.value = self.sim.free_play
        if self.mimic_cb.value != self.sim.mimic_on:
            self.mimic_cb.value = self.sim.mimic_on
        self.activity.content = ("  \n".join(self.api_log) or "_no API calls yet_") + "\n\n---\n" + ev
