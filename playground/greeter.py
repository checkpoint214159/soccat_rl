"""Greet people (MicroSocCat#27): notice a face, look at it, turn, walk up to about 0.5 m, wave and say the name, back off.

PROTOTYPE with stand-in people. see_people() takes the place of the robot's detectors (MicroSocCat#24, #25): it only reports
what the head camera would have in view and unhidden, with noise and missed names. The distance to stop at comes from the
simulated 8x8 sensor. All its error rates are assumptions, not measurements."""

from __future__ import annotations

import math

import mujoco
import numpy as np

PEOPLE = ("Ada", "Ben", "stranger")          # stand-ins; the last one is not enrolled
ENROLLED = ("Ada", "Ben")
SKIN, RADIUS, HEAD_R = [0.80, 0.66, 0.56, 1.0], 0.12, 0.10
CAM_RANGE, HALF_V, HALF_H = 4.0, math.radians(35), math.radians(43)     # the playground's eye camera
FACE_ANGLE = math.radians(60)                # a face turned further away is not found
BEARING_NOISE, RANGE_NOISE, MISSED = math.radians(2), 0.10, 0.10
NAME_NEAR, NAME_FAR = 0.90, 0.60             # chance per frame to put the right name to an enrolled face: within 2 m, beyond
STOP_AT, TOO_CLOSE = 0.50, 0.35              # m, robot's centre to whatever stands ahead


def add_people(wb):
    """Parked stand-ins: a column, a head and a nose that shows where they look. Heights are set when they are placed."""
    for i, n in enumerate(PEOPLE):
        b = wb.add_body(name=f"person_{n}", mocap=True, pos=[-40.0, 10.0 + i, 0.0])
        kw = dict(contype=15, conaffinity=15, condim=3)
        b.add_geom(name=f"person_{n}_body", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[RADIUS, 0.5, 0], pos=[0, 0, 0.5],
                   rgba=[0.45 + 0.1 * i, 0.47 + 0.1 * i, 0.50 + 0.1 * i, 1.0], **kw)
        b.add_geom(name=f"person_{n}_head", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[HEAD_R, 0, 0], pos=[0, 0, 1.1], rgba=SKIN, **kw)
        b.add_geom(name=f"person_{n}_nose", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.02, 0, 0], pos=[HEAD_R, 0, 1.1],
                   rgba=[0.55, 0.40, 0.33, 1.0], contype=0, conaffinity=0)


def set_person(sim, name, x, y, yaw, height):
    m, body = sim.model, sim.model.body(f"person_{name}")
    neck = height - 2 * HEAD_R
    m.geom(f"person_{name}_body").size[1], m.geom(f"person_{name}_body").pos[2] = neck / 2, neck / 2
    m.geom(f"person_{name}_body").rbound[0] = math.hypot(RADIUS, neck / 2)
    for part in ("head", "nose"):
        m.geom(f"person_{name}_{part}").pos[2] = height - HEAD_R
    i = m.body_mocapid[body.id]
    sim.data.mocap_pos[i] = [x, y, 0.0]
    sim.data.mocap_quat[i] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]


def see_people(sim, rng) -> list[dict]:
    """One camera frame -> [{bearing (from the robot's front), elevation, range_m, face, name or None}]."""
    m, d = sim.model, sim.data
    cid = m.camera("eye").id
    pos, R = d.cam_xpos[cid].copy(), d.cam_xmat[cid].reshape(3, 3)
    x0, y0, yaw = sim.robot_xy_yaw()
    geom, out = np.zeros(1, np.int32), []
    for name, (px, py, pyaw, height) in sim.people.items():
        bid = m.body(f"person_{name}").id

        def visible(p):
            c = R.T @ (p - pos)
            dist = float(np.linalg.norm(p - pos))
            if c[2] > -0.05 or dist > CAM_RANGE or abs(math.atan2(c[0], -c[2])) > HALF_H or abs(math.atan2(c[1], -c[2])) > HALF_V:
                return False
            r = mujoco.mj_ray(m, d, pos, (p - pos) / dist, None, 1, m.body("head_pitch").id, geom)
            return r < 0 or m.geom_bodyid[geom[0]] == bid
        towards = math.atan2(y0 - py, x0 - px)
        head = np.array([px, py, height - HEAD_R])
        face = abs(_wrap(pyaw - towards)) < FACE_ANGLE and visible(head) and rng.random() > MISSED
        if not face and not any(visible(np.array([px, py, z])) for z in np.arange(0.1, height - 0.2, 0.15)):
            continue
        dist = math.hypot(px - x0, py - y0)
        sure = rng.random() < (NAME_NEAR if dist < 2.0 else NAME_FAR)
        out.append({"bearing": _wrap(math.atan2(py - y0, px - x0) - yaw) + BEARING_NOISE * rng.standard_normal(),
                    "elevation": math.atan2(head[2] - pos[2], dist) + BEARING_NOISE * rng.standard_normal(),
                    "range_m": dist * (1 + RANGE_NOISE * rng.standard_normal()), "face": bool(face),
                    "name": name if face and name in ENROLLED and sure else None})
    return out


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Person:
    """Whom the robot is dealing with: where it last saw them (world), and the names its frames suggested."""

    def __init__(self, sim, s):
        self.votes, self.frames, self.name = {}, 0, None
        self.xy, self.seen, self.elevation = None, 0.0, 0.0
        self.update(sim, s)

    @staticmethod
    def place(sim, s):
        x, y, yaw = sim.robot_xy_yaw()
        return np.array([x + s["range_m"] * math.cos(yaw + s["bearing"]), y + s["range_m"] * math.sin(yaw + s["bearing"])])

    def update(self, sim, s):
        p = self.place(sim, s)
        self.xy = p if self.xy is None else 0.7 * self.xy + 0.3 * p
        self.seen = float(sim.data.time)
        if s["face"]:
            self.elevation, self.frames = s["elevation"], self.frames + 1
            if s["name"]:
                self.votes[s["name"]] = self.votes.get(s["name"], 0) + 1

    def bearing(self, sim):
        x, y, yaw = sim.robot_xy_yaw()
        return _wrap(math.atan2(self.xy[1] - y, self.xy[0] - x) - yaw)


class GreeterMixin:
    """States: scan -> recognise -> turn -> (enrolled only) approach -> greet -> back off -> scan."""

    SCAN = (0.0, 0.9, 0.0, -0.9)                         # head yaw (rad), HEAD_S each; then the body turns on
    HEAD_S, TURN_ON = 1.2, math.radians(100)
    LIMIT = {"recognise": 4.0, "turn": 10.0, "approach": 45.0, "greet": 4.6, "back off": 3.0}
    LOST_S, AGAIN_S = 4.0, 60.0
    UP, DOWN = -0.26, 0.17                               # head pitch range (- = up)

    LOOK_FOR_S = 45.0                                    # with a `limit`: give up when nobody new turns up for this long

    def start(self, seed=0, limit=None):
        self.limit, self.t_last = limit, None            # how many to greet, None = until stopped
        self.rng = np.random.default_rng(seed)
        self.state, self.t_state, self.who, self.look = "scan", None, None, (0.0, self.UP)
        self.greeted: list[tuple] = []                   # (name or None, place, when)
        self.count, self.t_see, self.body_to, self.step_i, self.ahead = 0, -1.0, None, 0, math.inf

    def to(self, state, now):
        self.state, self.t_state = state, now
        self.params["state"], self.params["person"] = state, (self.who.name or "unknown") if self.who else None

    def interrupted(self):
        self.who, self.body_to = None, None
        self.to("scan", None)

    def _known_already(self, p, now):
        for name, place, when in self.greeted:
            if now - when < self.AGAIN_S and ((p.name and p.name == name) or np.hypot(*(p.xy - place)) < 0.8):
                return True
        return False

    def _see(self, sim, now):
        self.t_see = now
        seen = see_people(sim, self.rng)
        if self.who is not None:
            b = self.who.bearing(sim)
            mine = min(seen, key=lambda s: abs(_wrap(s["bearing"] - b)), default=None)
            if mine is not None and abs(_wrap(mine["bearing"] - b)) < math.radians(25):
                self.who.update(sim, mine)
            return
        for s in sorted((s for s in seen if s["face"]), key=lambda s: s["range_m"]):
            p = Person(sim, s)
            if not self._known_already(p, now):
                self.who = p
                self.to("recognise", now)
                sim.log("greeter: I see a face")
                return

    def _done_with(self, now, why, sim):
        if self.who is not None:
            self.greeted = [g for g in self.greeted if now - g[2] < self.AGAIN_S] + [(self.who.name, self.who.xy.copy(), now)]
        sim.log(f"greeter: {why}")
        self.who, self.body_to = None, None
        self.to("scan", now)

    def command(self, sim):
        now, still = float(sim.data.time), np.zeros(3, np.float32)
        if self.t_state is None:
            self.t_state = now
        if now - self.t_see >= 0.2:
            self._see(sim, now)
            self.ahead = sim.distance_ahead()
        if self.limit is not None and self.who is None:
            self.t_last = now if self.t_last is None else self.t_last
            if self.count >= self.limit:
                self.finish("done", f"greeted {self.count}")
                return still
            if now - self.t_last > self.LOOK_FOR_S:
                self.finish("done" if self.count else "failed", f"greeted {self.count}; nobody new to greet")
                return still
        t, p = now - self.t_state, self.who
        if self.state == "scan":
            if self.body_to is not None:
                e = _wrap(self.body_to - sim.robot_xy_yaw()[2])
                self.look = (0.0, self.UP)
                if abs(e) > 0.1 and t < 8.0:
                    return np.array([0, 0, np.clip(2.0 * e, -0.6, 0.6)], np.float32)
                self.body_to, self.t_state, t = None, now, 0.0
            i = int(t / self.HEAD_S)
            if i >= len(self.SCAN):
                self.body_to, self.t_state = _wrap(sim.robot_xy_yaw()[2] + self.TURN_ON), now
                return still
            self.look = (self.SCAN[i], self.UP)
            return still
        b = p.bearing(sim)
        self.look = (float(np.clip(b, -1.2, 1.2)), float(np.clip(-p.elevation, self.UP, self.DOWN)))
        if now - p.seen > self.LOST_S and self.state != "back off":
            self._done_with(now, "they have gone", sim)
            return still
        turn = float(np.clip(2.0 * b, -0.7, 0.7)) if abs(b) > 0.12 else 0.0
        late = t > self.LIMIT[self.state]
        if self.state == "recognise":
            name, n = max(p.votes.items(), key=lambda kv: kv[1], default=(None, 0))
            if n >= 3 or late:
                p.name = name if n >= 3 else None
                if self._known_already(p, now):
                    self._done_with(now, f"I have greeted {p.name or 'them'} already", sim)
                else:
                    self.to("turn", now)
            return still
        if self.state == "turn":
            if turn == 0.0 or late:
                self.to("approach" if p.name else "greet", now)
                return still
            return np.array([0, 0, turn], np.float32)
        if self.state == "approach":
            if self.ahead < STOP_AT + 0.04 or late or (sim._blocked is not None and now - sim._blocked > 0.5):
                self.to("greet", now)
                return still
            if abs(b) > 0.6:
                return np.array([0, 0, turn], np.float32)
            return np.array([0.18, 0, float(np.clip(1.5 * b, -0.5, 0.5))], np.float32)
        if self.state == "greet":
            if t < 0.03:
                sim.log(f'robot says: "Hello{" " + p.name if p.name else ""}!"')
            if late:
                self.count += 1
                self.params["greeted"] = self.count
                if p.name:
                    self.to("back off", now)
                else:
                    self._done_with(now, "waved at someone I do not know", sim)
            return still
        if late:                                         # backed off
            self._done_with(now, f"greeted {p.name}", sim)
            return still
        return np.array([-0.12, 0, 0], np.float32)

    def pose(self, now):
        want = {"neck_yaw": self.look[0], "head_pitch": self.look[1]}
        if self.state == "greet" and self.t_state is not None:
            t = now - self.t_state
            up = min(max(min(t, 4.4 - t) / 1.2, 0.0), 1.0)
            up = up * up * (3 - 2 * up)
            swing = 0.35 * math.sin(2 * math.pi * 1.3 * (t - 1.2)) if 1.2 < t < 3.2 else 0.0
            want.update(right_shoulder_pitch=2.3 * up, right_shoulder_roll=0.45 * up + swing)
        return want
