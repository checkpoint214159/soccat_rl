"""Real-time interactive SoCCat simulation core.

Physics is the deployment-rehearsal setup (plain CPU MuJoCo, BAM XL330 actuators with the training
command delay, 50 Hz policy), plus props: a mocap "pusher" sphere and a pool of cubes / balls that can
be spawned anywhere. One SimCore is shared by the viewer front-end, the HTTP API and the LLM (MCP).

Frames: world x/y on the floor, z up, metres; yaw is counter-clockwise from +x. "Robot frame" means
forward = the robot's heading, left = 90 deg counter-clockwise from it.
"""

from __future__ import annotations

import collections
import itertools
import math
import queue
import re
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np

from greeter import PEOPLE, GreeterMixin, add_people, see_people, set_person
from ledge import FOV, LOOK_DOWN, NOISE, RANGE, SENSOR, ZONES, LedgeGuard
from makers_lab import lab as makers_lab
from localize import Localizer
from navigate import CELL, KEEP_OFF, Field, ObstacleMap, SeenFloor
from steer import Steerer, filled, gain_at
from perception import ObjectMemory, detect, detect_by_floor
from policies import PolicyRegistry, Signals, mirror_tables

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import servos  # noqa: E402
import infer_policy as ip  # noqa: E402  (BAM actuator + command delay, as in training)
from mjlab_microduck.robot.specs import get_spec  # noqa: E402

DEFAULT_ROBOT = "soccat@v1.5"   # --robot soccat@v1.4 for the older model and its policies
PHYS_DT, DECIMATION = 0.005, 4
CONTROL_DT = PHYS_DT * DECIMATION
VIN_SAG = 0.1   # V per Nm of summed joint torque: mid-range of the training battery sag (0-0.2)
VIN_FLOOR = 1.0   # V below the supply that the sag may take it, where the training's 6 V floor would lie above that
PUSHER_RADIUS = 0.03
PUSHER_PARK = np.array([0.0, 0.0, -1.0])  # below the floor = disabled
UPPER_JOINTS = ("neck_yaw", "head_pitch", "left_shoulder_pitch", "left_shoulder_roll",
                "right_shoulder_pitch", "right_shoulder_roll")
# Arms held out in front while pushing something at least 10 cm tall: with the arms down the robot pushes a crate with
# its belly and feet, at ~1/4 of the speed (big_crate 1 m in 40 s; arms out 4.7 m in 30 s).
PUSH_ARMS = {"left_shoulder_pitch": 0.8, "right_shoulder_pitch": 0.8, "left_shoulder_roll": 0.0, "right_shoulder_roll": 0.0}
GETUP_DIR = Path(__file__).resolve().parent / "getup"   # best-<start>.npz from scripts/soccat_getup_search.py
GETUP_KNOT_S, GETUP_SETTLE_S, GETUP_RAMP_S, GETUP_HOLD_S = 0.4, 0.5, 0.5, 1.5   # the search's timing
GETUP_ATTEMPTS = 3
GETUP_POLICY, GETUP_POLICY_S, GETUP_POLICY_ATTEMPTS = "v15-getup", 6.0, 5   # trained get-up policy, seconds per try
KICK_POLICY = "v15-kick"
STAIRS_POLICY = "v15-stairs"
# copying a person: the robot stands still, and this model (trained with wild arm swings; 0 falls where the main model
# fell 28 times in 2 min of standing) drives while it does. Walking is refused until copying is turned off.
COPY_POLICY = "v15-copy"
STILL_KINDS = ("wave", "raise_hand", "sit", "stand_up")   # behaviours that keep its feet where they are
# the steps to climb: up, a platform, down the other side (m); the stairs walker manages 8 mm, sometimes 10, not 12
STEP_N, STEP_H, STEP_RUN, STEP_TOP, STEP_WIDTH = 3, 0.008, 0.25, 0.6, 1.0
STEPS_HALF = STEP_TOP / 2 + STEP_N * STEP_RUN - STEP_RUN   # centre to the first edge
TABLE_H, TABLE_LENGTH, TABLE_WIDTH = 0.40, 2.6, 1.4   # a stage to fall off (m); the steps fit on it
FIRM_SOLREF_S, FIRM_SUBSTEPS = 0.006, 2   # as Mjlab-Rise-Flat-SoCCat-V15-Firm (the default 20 ms contacts are foam-like)
# lay_down(): trunk (roll, pitch), height (m), legs, bend of the tail joints that keeps the cable above the floor
RUMP_LEGS = (0.0, 0.0, -1.5051, -0.0049, 0.8021, 0.0, 0.0, 1.5051, 0.0049, -0.8021)
LAY_DOWN = {"face_down": ((0.0, math.pi / 2), 0.10, None, 0.2), "face_up": ((0.0, -math.pi / 2), 0.10, None, -0.6),
            "left_side": ((-math.pi / 2, 0.0), 0.10, None, 0.2), "right_side": ((math.pi / 2, 0.0), 0.10, None, 0.2),
            "rump_sit": ((0.0, -0.40), 0.0653, RUMP_LEGS, 0.8)}
EYE_FWD, EYE_UP = 0.055, 0.01             # head camera offset from the head_pitch body (m, world frame at STAND)

COLORS = [("red", (0.9, 0.2, 0.2)), ("blue", (0.2, 0.4, 0.95)), ("green", (0.2, 0.8, 0.3)),
          ("yellow", (0.95, 0.85, 0.2)), ("purple", (0.6, 0.3, 0.85)), ("orange", (1.0, 0.55, 0.1))]
# kind -> geom type, half-size (box) or radius (sphere) in m, mass in kg, how many of it exist
OBJECT_KINDS = {
    "cube":       {"type": "box",    "half": 0.025, "mass": 0.04,  "count": 6, "note": "5 cm cube, 40 g"},
    "small_cube": {"type": "box",    "half": 0.015, "mass": 0.012, "count": 6, "note": "3 cm cube, 12 g"},
    "big_box":    {"type": "box",    "half": 0.05,  "mass": 0.15,  "count": 3, "note": "10 cm box, 150 g"},
    "crate":      {"type": "box",    "half": 0.08,  "mass": 0.15,  "count": 4, "note": "16 cm light crate, 150 g"},
    "big_crate":  {"type": "box",    "half": 0.10,  "mass": 0.25,  "count": 3, "note": "20 cm crate, 250 g"},
    "ball":       {"type": "sphere", "half": 0.03,  "mass": 0.03,  "count": 6, "note": "6 cm ball, 30 g"},
    "big_ball":   {"type": "sphere", "half": 0.07,  "mass": 0.06,  "count": 3, "note": "14 cm ball, 60 g"},
}
WALLS, WALL_H, WALL_THICK = 12, 0.40, 0.04   # walls to put out (m)
PROP_FRICTION = 0.35   # cardboard / plastic on a smooth floor (priority 1, so the floor's 1.0 does not win)
# The walker stands still on a zero-ish command: measured 0.09 m/s -> 0, 0.12 -> 0.14; behaviours never ask for less.
MIN_SPEED, MIN_TURN = 0.11, 0.3
ROLLING = 0.015   # rolling resistance of the balls (assumed: light ball on a hard floor); without it they never stop
GREET_LOOK_S, GREET_AWAY_S, GREET_EVERY_S = 2.5, 2.0, 20.0   # look this long -> wave; look away this long to get another
ARM_JOINTS = ("left_shoulder_pitch", "left_shoulder_roll", "right_shoulder_pitch", "right_shoulder_roll")
# heading hold: told to walk without turning, it steers back to the way it faced (alone the walker curves 2-4 deg/s)
HOLD_P, HOLD_I, HOLD_MAX = 1.5, 0.5, 0.4   # rad/s per rad, per rad s; rad/s at most
HOLD_SETTLE_S, HOLD_LET_GO = 0.3, math.radians(60)   # after a turn, wait before taking the heading; turned further by hand: take the new one
HEAD_RIGHT_MAX, HEAD_START_S = -0.30, 0.6   # head yaw limit while walking (rad); s of head straight to get going
FALLS_MAX, FALLS_WINDOW_S = 5, 60.0   # "don't stop" gives up after this many falls in a row
STOP_RE = re.compile(r"^\W*(?:(?:ok|okay|hey|please|now|no|robot|cat)\W+)*(?:stop|halt|freeze|whoa|enough|that'?s enough)\b", re.I)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_of(R: np.ndarray) -> float:
    return math.atan2(R[1, 0], R[0, 0])


# ----------------------------------------------------------------------------------------------
# Behaviours: small closed-loop controllers that produce the policy's (vx, vy, wz) command.

class Behavior:
    _ids = itertools.count(1)

    def __init__(self, kind: str, params: dict, timeout: float):
        self.id, self.kind, self.params = next(self._ids), kind, params
        self.status, self.message = "running", ""
        self.t0, self.timeout = None, timeout
        self.dont_stop, self.falls = False, []     # carry on after a fall; times of the falls so far

    def interrupted(self):
        """The robot fell and this action will go on once it is up again."""

    def finish(self, status: str, message: str = ""):
        self.status, self.message = status, message

    def info(self, now: float) -> dict:
        return {"id": self.id, "kind": self.kind, "params": self.params, "status": self.status,
                "message": self.message, "elapsed_s": round(now - self.t0, 2) if self.t0 is not None else 0.0}

    def command(self, sim: "SimCore") -> np.ndarray:  # override
        raise NotImplementedError


class TimedCommand(Behavior):
    def __init__(self, cmd, duration):
        super().__init__("command", {"vx": cmd[0], "vy": cmd[1], "wz": cmd[2], "duration_s": duration},
                         timeout=duration if duration else math.inf)
        self.cmd = np.asarray(cmd, dtype=np.float32)

    def command(self, sim):
        return self.cmd


class WalkTo(Behavior):
    """Go to a floor point (optionally ending at a heading). target_fn() -> (x, y) is re-evaluated
    every step, so it can follow a moving object. With `avoid` it goes around what its distance sensor and its eye
    have found (navigate.py). goal: () -> (x, y, how near to stop, radius of the thing there, its id), when the target is a
    thing: that one is no obstacle, and it may stop on any side of it."""

    REPLAN_S, GIVE_UP_S = 0.5, 12.0

    def __init__(self, kind, params, target_fn, heading=None, tol=0.05, speed=0.2, timeout=60.0, avoid=True, goal=None, steer=None):
        super().__init__(kind, params, timeout)
        self.target_fn, self.heading, self.tol, self.speed = target_fn, heading, tol, speed
        self.arrived, self.avoid, self.goal = False, avoid, goal
        # steer: None = follow the planned way; "way" / "straight" = reweight commands around that (steer.py), by the length of
        # the planned way still to go, or by the distance as the crow flies (only there to compare with)
        self.steer, self.steerer, self.togo, self.t_steer, self.last = steer, None, None, -1e9, np.zeros(3, np.float32)
        self.way, self.field, self.t_plan, self.t_check, self.stuck = None, None, -1e9, -1e9, None

    def _around(self, sim, x, y, tx, ty):
        """The next point to walk to: the target itself when nothing is in between, None when there is no way."""
        now = float(sim.data.time)
        gx, gy, stop, r, oid = self.goal() if self.goal else (tx, ty, 0.0, 0.0, None)
        if now - self.t_plan >= self.REPLAN_S or now < self.t_plan:
            points, discs = sim.obstacles([(gx, gy, r + 0.07)] if r else (), skip=oid)
            self.t_plan, self.field = now, sim.field((x, y), [(gx, gy)], points, discs)
            if self.steer == "way":
                self.togo = filled(sim.field((gx, gy), [(x, y)], points, discs).cost)
            elif self.steer:
                self.togo = np.hypot(self.field.xy[..., 0] - gx, self.field.xy[..., 1] - gy)
            self.way = None if self.field.open_line((x, y), (tx, ty)) else self.field.way((gx, gy), stop)
            self.straight = self.field.open_line((x, y), (tx, ty))
        if self.straight:
            return tx, ty
        if self.way is None:
            return None
        self.field.start = np.array([x, y])
        k = int(np.hypot(*(self.way - [x, y]).T).argmin())           # drop what lies behind
        self.way = np.vstack([[x, y], self.way[k + 1:]]) if k + 1 < len(self.way) else np.array([[x, y], self.way[-1]])
        return tuple(self.field.aim(self.way))

    def command(self, sim):
        x, y, yaw = sim.robot_xy_yaw()
        tx, ty = self.target_fn()
        if self.avoid and not self.arrived and math.hypot(tx - x, ty - y) >= self.tol:
            via, now = self._around(sim, x, y, tx, ty), float(sim.data.time)
            if via is None:                                      # wait, facing it: the way may clear, or it saw wrong
                self.stuck = now if self.stuck is None else self.stuck
                if now - self.stuck > self.GIVE_UP_S:
                    self.finish("failed", "there is no way through that I can see")
                    return np.zeros(3, np.float32)
                e = wrap(math.atan2(ty - y, tx - x) - yaw)
                return np.array([0, 0, np.clip(2.0 * e, -0.6, 0.6) if abs(e) > 0.2 else 0.0], np.float32)
            self.stuck = None
            if self.steer and math.hypot(tx - x, ty - y) > 0.25:
                if now - self.t_steer >= 0.2 or now < self.t_steer:
                    self.t_steer = now
                    self.steerer = self.steerer or Steerer(gain=gain_at(sim.vin))
                    follow = self._pass(sim, (tx, ty) if self.steer == "straight" else via, x, y, yaw)
                    u = self.steerer.command((x, y, yaw), sim.speed_now(), follow, sim.policy_limits(), self.field, self.togo, self.field.edge)
                    if u is None:                                # nothing safe: turn on the spot towards the way
                        u = [0, 0, math.copysign(0.5, wrap(math.atan2(via[1] - y, via[0] - x) - yaw))]
                    self.last = np.array(u, np.float32)
                return self.last
            if via != (tx, ty):
                return self._pass(sim, via, x, y, yaw)
        dx, dy = tx - x, ty - y
        c, s = math.cos(yaw), math.sin(yaw)
        fx, ly = c * dx + s * dy, -s * dx + c * dy          # target in the robot frame
        dist, bearing = math.hypot(fx, ly), math.atan2(ly, fx)
        lim = sim.policy_limits()
        if self.arrived or dist < self.tol:
            self.arrived = True
            heading = self.heading() if callable(self.heading) else self.heading
            if heading is None:
                self.finish("done", f"arrived ({dist * 100:.1f} cm from target)")
                return np.zeros(3, np.float32)
            e = wrap(heading - yaw)
            if abs(e) < 0.08:
                self.finish("done", f"arrived, heading error {math.degrees(e):+.0f} deg")
                return np.zeros(3, np.float32)
            return np.array([0, 0, np.clip(2.0 * e, -0.8, 0.8)], np.float32)
        if abs(bearing) > 0.6 and dist > 0.15:               # face the target first
            return np.array([0, 0, np.clip(2.0 * bearing, -0.8, 0.8)], np.float32)
        vx = float(np.clip(1.5 * fx, max(lim["vx"][0], -0.1), min(lim["vx"][1], self.speed)))
        vy = float(np.clip(1.5 * ly, max(lim["vy"][0], -0.1), min(lim["vy"][1], 0.1)))
        wz = float(np.clip(1.5 * bearing, -0.6, 0.6)) if dist > 0.15 else 0.0
        return np.array([vx, vy, wz], np.float32)

    def _pass(self, sim, via, x, y, yaw):
        """Walk towards a point on the way, without stopping there."""
        b = wrap(math.atan2(via[1] - y, via[0] - x) - yaw)
        if abs(b) > 0.7:
            return np.array([0, 0, np.clip(2.0 * b, -0.8, 0.8)], np.float32)
        lim = sim.policy_limits()
        v = min(lim["vx"][1], self.speed) * max(0.6, math.cos(1.5 * b))
        return np.array([v, 0.0, np.clip(1.8 * b, -0.7, 0.7)], np.float32)

    def interrupted(self):
        self.arrived, self.t_plan, self.stuck = False, -1e9, None    # the fall may have moved it: walk back first


class Find(Behavior):
    """Search the room for something and, if asked to, walk up to it: look all around, then go where most of the floor not
    looked at yet comes into view, until it is seen or there is nothing left to look at within `radius` m."""

    NEW_SECTOR, NEW_PLACE = 0.06, 0.25               # m2 of new floor that make a look, or a walk, worth it

    def __init__(self, sim, want: dict, approach=True, radius=3.0, standoff=0.12, speed=0.2):
        self.want = {k: v for k, v in want.items() if v}
        super().__init__("find", {**self.want, "approach": approach, "state": "look around", "found": None}, timeout=300.0)
        self.approach, self.standoff, self.speed = approach, standoff, speed
        self.home = np.array(sim.robot_xy_yaw()[:2])
        self.radius, self.floor = radius, SeenFloor(self.home, radius)
        self.walk, self.lost, self.t_look, self.sectors = None, 0, -1e9, None
        self.bad: list = []                          # places it could not get to

    def interrupted(self):
        if self.walk is not None:
            self.walk.interrupted()

    def _found(self, sim):
        x, y, _ = sim.robot_xy_yaw()
        hits = []
        for oid, kind, color, p, votes in sim.known_objects():
            if votes >= 2 and all({"id": oid, "kind": kind, "color": color}[k] == v for k, v in self.want.items()):
                hits.append((math.hypot(p[0] - x, p[1] - y), oid))
        return min(hits)[1] if hits else None

    def _go(self, state, walk, now):
        self.walk, self.params["state"] = walk, state
        walk.t0 = now

    def command(self, sim):
        now, still = float(sim.data.time), np.zeros(3, np.float32)
        x, y, yaw = sim.robot_xy_yaw()
        points = sim.map.points(least=1)
        if now - self.t_look >= 0.1:
            self.t_look = now
            self.floor.look(now, points, (x, y), yaw)
        oid = self._found(sim)
        if oid is not None and self.params["found"] != oid:
            self.params["found"] = oid
            sim.log(f"find: I see {oid}")
            if self.approach:
                self._go("walk up to it", sim.approach(oid, self.standoff, self.speed), now)
        if oid is not None and not self.approach:
            r = sim._rel(sim.object_xy(oid))
            self.finish("done", f"found {oid}, {r['distance_m']:.1f} m away at {r['bearing_deg']:+.0f} deg")
            return still
        if oid is None and self.params["found"]:             # not where it was thought to be: search on
            self.lost += 1
            self.params["found"], self.walk = None, None
            sim.log("find: it is not there any more, looking on")
        if self.walk is not None:
            try:
                cmd = self.walk.command(sim)
            except KeyError:                                 # its label changed with a better view
                self.params["found"], self.walk = None, None
                return still
            if self.walk.status == "running" and now - self.walk.t0 < self.walk.timeout:
                return cmd
            ok, why = self.walk.status == "done", self.walk.message or "timed out"
            if self.params["found"]:
                self.finish("done" if ok else "failed", f"found {self.params['found']}, {'standing in front of it' if ok else why}")
                return still
            if not ok:
                self.bad.append(self.place)
            self.walk, self.sectors = None, None
            self.params["state"] = "look around"
        new = self.floor.new_from(points, (x, y))            # which directions from here have floor not looked at?
        want = np.flatnonzero(new > self.NEW_SECTOR)
        if len(want):
            a = np.array([wrap(q) for q in (want + 0.4) * 2 * math.pi / len(new) - yaw])
            turn = getattr(self, "turning", 1.0)             # go on the way it is turning
            ahead = a * turn
            self.turning = turn if (ahead > -0.35).any() else -turn
            return np.array([0, 0, 0.5 * self.turning], np.float32)
        self.place = self._next_place(sim, points, x, y)
        if self.place is None or self.lost > 3:
            what = " ".join(str(self.want[k]) for k in ("id", "color", "kind") if k in self.want) or "anything"
            self.finish("failed", f"looked everywhere within {self.radius:g} m that I can get to: no {what}")
            return still
        sim.log(f"find: nothing here, going to look from ({self.place[0]:+.1f}, {self.place[1]:+.1f})")
        self._go("go and look elsewhere", WalkTo("walk_to", {}, lambda p=self.place: p, None, 0.12, self.speed, timeout=60.0), now)
        return still

    def _next_place(self, sim, points, x, y):
        solid, discs = sim.obstacles()
        r = self.radius
        f = Field((x, y), [self.home - r, self.home + r], solid, discs, margin=0.1, edge=sim.lab_edge if sim.lab else None)
        best, best_score = None, 0.0
        step = 8                                             # every 40 cm
        for i in range(step // 2, f.shape[0], step):
            for j in range(step // 2, f.shape[1], step):
                p, c = f.xy[i, j], f.cost[i, j]
                if not np.isfinite(c) or f.clear[i, j] < KEEP_OFF + CELL or np.hypot(*(p - self.home)) > r \
                        or any(math.dist(p, b) < 0.25 for b in self.bad):
                    continue
                new = self.floor.gain(points, p)
                if new > self.NEW_PLACE and new / (c + 1.0) > best_score:
                    best, best_score = (float(p[0]), float(p[1])), new / (c + 1.0)
        return best


class TurnTo(Behavior):
    def __init__(self, heading, params):
        super().__init__("turn", params, timeout=15.0)
        self.heading = heading

    def command(self, sim):
        e = wrap(self.heading - sim.robot_xy_yaw()[2])
        if abs(e) < 0.06:
            self.finish("done", f"heading error {math.degrees(e):+.0f} deg")
            return np.zeros(3, np.float32)
        return np.array([0, 0, np.clip(2.0 * e, -0.8, 0.8)], np.float32)


class Wave(Behavior):
    """Wave with one arm, standing or sitting. A fixed arm motion: the policy keeps the legs and the balance."""

    SECONDS, UP_S = 4.4, 1.2      # s in all; s to raise the arm (and to lower it)

    def __init__(self, arm: str = "right"):
        if arm not in ("left", "right"):
            raise KeyError(f"unknown arm {arm!r}; use left or right")
        super().__init__("wave", {"arm": arm}, timeout=10.0)
        self.arm = arm

    def command(self, sim):
        if float(sim.data.time) - self.t0 > self.SECONDS:
            self.finish("done", "waved" if self.kind == "wave" else "arm raised and lowered")
        return np.zeros(3, np.float32)

    def pose(self, now: float) -> dict:
        t = now - (self.t0 if self.t0 is not None else now)
        up = min(max(min(t, self.SECONDS - t) / self.UP_S, 0.0), 1.0)
        up = up * up * (3 - 2 * up)
        swing = 0.35 * math.sin(2 * math.pi * 1.3 * (t - self.UP_S)) if self.UP_S < t < self.SECONDS - self.UP_S else 0.0
        return {f"{self.arm}_shoulder_pitch": 2.3 * up, f"{self.arm}_shoulder_roll": 0.45 * up + swing}


class RaiseHand(Wave):
    """Hold one arm up, then lower it; standing or sitting."""

    SECONDS = 4.0

    def __init__(self, arm: str = "right"):
        super().__init__(arm)
        self.kind = "raise_hand"

    def pose(self, now: float) -> dict:
        t = now - (self.t0 if self.t0 is not None else now)
        up = min(max(min(t, self.SECONDS - t) / self.UP_S, 0.0), 1.0)
        up = up * up * (3 - 2 * up)
        return {f"{self.arm}_shoulder_pitch": 2.3 * up, f"{self.arm}_shoulder_roll": 0.2 * up}


class Posture(Behavior):
    """sit: stop walking, then the crouch-sit policy lowers the robot and holds it. stand_up: the reverse."""

    def __init__(self, sit: bool):
        super().__init__("sit" if sit else "stand_up", {}, timeout=8.0)
        self.t_sit = None

    def command(self, sim):
        now = float(sim.data.time)
        if self.kind == "sit":
            if self.t_sit is None and (sim.posture == "sit" or now - self.t0 > 0.6):   # come to a halt first
                sim.set_posture("sit")
                self.t_sit = now
            elif self.t_sit is not None and now - self.t_sit > 1.5 and sim.trunk_z() < 0.1:
                self.finish("done", "sitting (crouched)")
        elif sim.posture == "sit":
            sim.set_posture("standing_up")
        elif sim.posture == "stand":
            self.finish("done", "standing")
        return np.zeros(3, np.float32)


class PushObject(Behavior):
    """Push a spawned object `distance` m along a fixed world direction, closed loop.

    approach: walk to a point behind the object (on the far side from the push direction), going around it
    when the robot starts on the wrong side, and face the push direction. push: walk forward at `speed`
    while steering so the object stays centred in front and its path stays on the line it started on.
    If the object slips off to a side or gets away, approach again (up to `retries` times in a row without
    moving it). distance = None: keep pushing until stopped; a fall only interrupts it (get up, line up, go on)."""

    CONTACT = 0.085   # trunk centre to the front of the shell / feet (m) when the object touches

    def __init__(self, sim: "SimCore", oid: str, distance: float | None, direction: float, speed=0.2,
                 retries=6):
        self.oid = oid
        kind = (sim.memory.objects[oid]["kind"] if sim.perception_mode == "eye" and oid in sim.memory.objects
                else sim._slot(oid)["kind"])
        self.half = OBJECT_KINDS[kind]["half"]
        o = sim.object_xy(oid)
        self.endless = distance is None
        super().__init__("push_object", {"object": oid, "distance_m": "until stopped" if self.endless else round(distance, 3),
                                         "direction_deg": round(math.degrees(direction), 1)},
                         timeout=math.inf if self.endless else 45.0 + 60.0 * distance)
        self.last_o, self.t_start = o, float(sim.data.time)
        self.p0, self.dist, self.dir = o, math.inf if self.endless else float(distance), float(direction)
        self.best, self.t_push, self.sight = 0.0, 0.0, None   # furthest progress; push start; (time, xy) of a partial view
        self.d = np.array([math.cos(direction), math.sin(direction)])
        self.n = np.array([-self.d[1], self.d[0]])
        self.speed, self.retries, self.tries = speed, retries, 0
        self.phase, self.waypoint = "approach", None
        self.checks, self.t_verify, self.t_approach = 0, 0.0, None

    def _obj(self, sim):
        try:
            self.last_o = sim.object_xy(self.oid)
        except KeyError:      # eye mode: forgotten or relabelled meanwhile; go by where it was, then look again
            if sim.perception_mode != "eye":
                raise
        return self.last_o

    def _mem(self, sim):
        """Eye mode: the remembered object. Its label can change with the view (crate / big_crate), its colour not."""
        o = sim.memory.objects.get(self.oid)
        if o is None:
            same = [v for v in sim.memory.objects.values() if v["color"] == self.oid.rsplit("_", 1)[-1]
                    and v["last_seen_s"] >= self.t_start]
            o = max(same, key=lambda v: v["last_seen_s"]) if same else None
            if o is not None:
                self.oid = o["id"]
        return o

    def interrupted(self):
        """The robot fell: start over from lining up once it is back on its feet."""
        self.phase, self.waypoint, self.t_approach = "approach", None, None

    def _goto(self, sim, tx, ty, heading):
        x, y, yaw = sim.robot_xy_yaw()
        dx, dy = tx - x, ty - y
        c, s = math.cos(yaw), math.sin(yaw)
        fx, ly = c * dx + s * dy, -s * dx + c * dy
        dist, bearing = math.hypot(fx, ly), math.atan2(ly, fx)
        if dist < 0.03:
            return None, dist
        if abs(bearing) > 0.6 and dist > 0.12:
            return np.array([0, 0, np.clip(2.0 * bearing, -0.8, 0.8)], np.float32), dist
        vx, vy = float(np.clip(1.5 * fx, -0.1, 0.18)), float(np.clip(1.5 * ly, -0.1, 0.1))
        wz = float(np.clip(1.5 * bearing, -0.6, 0.6)) if dist > 0.12 else float(np.clip(1.5 * wrap(heading - yaw), -0.6, 0.6))
        return np.array([vx, vy, wz], np.float32), dist

    def command(self, sim):
        if self.phase == "verify":   # eye mode: back off until the object is in view again, then re-measure
            mem = self._mem(sim)
            if float(sim.data.time) - self.t_verify < 0.6 or mem is None or mem["last_seen_s"] < self.t_verify + 0.5:
                if float(sim.data.time) - self.t_verify > 20.0:
                    self.finish("failed", "lost sight of it and could not find it again")
                    return np.zeros(3, np.float32)
                if float(sim.data.time) - self.t_verify > 4.0:   # not behind the blind spot: look all around
                    return np.array([0, 0, 0.5], np.float32)
                return np.array([-0.1, 0, 0], np.float32)
            self.phase = "approach"
        if sim.perception_mode == "eye":
            self._mem(sim)                  # follow a changed label
        o = self._obj(sim)
        progress = float((o - self.p0) @ self.d)
        if progress >= self.dist - (0.05 if self.checks else 0.0):   # once checked by eye, 5 cm short is done
            mem = self._mem(sim) if sim.perception_mode == "eye" else None
            if mem is not None and float(sim.data.time) - mem["last_seen_s"] > 0.3 and self.checks < 2:
                self.checks += 1          # the estimate is dead reckoning: look again before declaring done
                self.phase, self.t_verify = "verify", float(sim.data.time)
                return np.zeros(3, np.float32)
            self.finish("done", f"pushed {progress:.2f} m (object {float((o - self.p0) @ self.n) * 100:+.0f} cm off the line)"
                        + (" by the eye's estimate" if mem is not None else ""))
            return np.zeros(3, np.float32)
        if progress > self.best + 0.05:     # it is moving: earlier slips do not count against it
            self.best, self.tries = progress, 0
        x, y, yaw = sim.robot_xy_yaw()
        r = np.array([x, y])
        back = self.half + self.CONTACT + 0.05
        # aim the push so the object drifts back onto its line: shift the approach point sideways
        off_line = float((o - self.p0) @ self.n)
        push_dir = self.dir - float(np.clip(2.0 * off_line, -0.35, 0.35))
        dvec = np.array([math.cos(push_dir), math.sin(push_dir)])
        if self.phase == "approach":
            if self.t_approach is None:
                self.t_approach = float(sim.data.time)
            elif float(sim.data.time) - self.t_approach > 15.0:   # cannot line up: count it as a failed try
                self.tries, self.t_approach, self.waypoint = self.tries + 1, None, None
                if self.tries > self.retries:
                    self.finish("failed", f"could not line up behind the object; pushed {progress:.2f} m")
                return np.zeros(3, np.float32)
            behind = o - dvec * back
            ahead = float((r - o) @ dvec)               # > 0: robot is on the far side, walk around
            side = float((r - o) @ self.n)
            if self.waypoint is None and ahead > -0.05:
                self.waypoint = o + self.n * (1 if side >= 0 else -1) * (back + 0.03) - dvec * 0.03
            if self.waypoint is not None:
                cmd, dist = self._goto(sim, *self.waypoint, push_dir)
                if cmd is not None:
                    return cmd
                self.waypoint = None
            cmd, dist = self._goto(sim, *behind, push_dir)
            if cmd is not None:
                return cmd
            e = wrap(push_dir - yaw)
            if abs(e) > 0.12:
                return np.array([0, 0, np.clip(2.0 * e, -0.8, 0.8)], np.float32)
            self.phase, self.t_approach, self.t_push = "push", None, float(sim.data.time)
        if sim.perception_mode == "eye":   # pushed blind for too long (big things should stay in view): go and look
            mem = self._mem(sim)
            last = max(self.t_push, mem["last_seen_s"] if mem else 0.0, self.sight[0] if self.sight else 0.0)
            if float(sim.data.time) - last > (3.0 if self.half >= 0.05 else 10.0):
                self.phase, self.t_verify = "verify", float(sim.data.time)
                return np.zeros(3, np.float32)
        # push: object in the robot frame
        c, s = math.cos(yaw), math.sin(yaw)
        rel = o - r
        fx, ly = c * rel[0] + s * rel[1], -s * rel[0] + c * rel[1]
        if fx < 0.02 or fx > self.half + self.CONTACT + 0.14 or abs(ly) > self.half + 0.06:
            self.tries += 1
            if self.tries > self.retries:
                self.finish("failed", f"lost the object {self.tries} times; pushed {progress:.2f} m")
                return np.zeros(3, np.float32)
            self.phase = "approach"
            sim.log(f"push: object slipped (forward {fx:.2f} m, left {ly:+.2f} m), lining up again")
            return np.zeros(3, np.float32)
        wz = float(np.clip(2.0 * wrap(push_dir - yaw) + 1.5 * ly, -0.5, 0.5))
        vy = float(np.clip(1.2 * ly, -0.08, 0.08))
        return np.array([self.speed, vy, wz], np.float32)



class Climb(Behavior):
    """Cross to the platform of the steps, or from the platform down the far side. The stairs walker drives while on
    them (SimCore._pick_walker), the normal one before and after. The robot is told where the steps are: it does not see them."""

    BEFORE = 0.25      # m from the first edge where it lines up

    def __init__(self, sim):
        super().__init__("climb", {}, timeout=120.0)
        self.up = sim.step_height() <= 0.0
        self.params = {"to": "the platform" if self.up else "the floor"}
        self.phase, self.side, self.walk = "approach" if self.up else "climb", None, None
        if not self.up:                                    # whichever way down it is facing
            self.side = 1.0 if math.cos(sim.robot_xy_yaw()[2] - sim.steps[2]) >= 0 else -1.0

    def interrupted(self):
        self.walk = None
        self.phase = "approach"

    def command(self, sim):
        if sim.steps is None:
            raise RuntimeError("the steps are gone")
        lx, ly, lyaw = sim.in_steps_frame()
        if self.side is None:                              # +1: walks along the steps' +x
            self.side = 1.0 if lx <= 0 else -1.0
        if self.phase == "approach" and sim.step_height() > 0:  # already on them (after a fall)
            self.phase = "climb"
        if self.phase == "approach":
            if self.walk is None:
                start = STEPS_HALF + self.BEFORE
                beside = abs(lx) < start - 0.05 and abs(ly) > STEP_WIDTH / 2 - 0.1
                spots = ([(-self.side * start, ly)] if beside else []) + [(-self.side * start, 0.0)]
                x, y, yaw = sim.steps
                c, s = math.cos(yaw), math.sin(yaw)
                heading = wrap(yaw + (0.0 if self.side > 0 else math.pi))
                self.walk = [WalkTo("walk_to", {}, lambda q=(x + c * a - s * b, y + s * a + c * b): q,
                                    heading if i == len(spots) - 1 else None, 0.06) for i, (a, b) in enumerate(spots)]
            w = self.walk[0]
            cmd = w.command(sim)
            if w.status != "running":
                self.walk.pop(0)
                if not self.walk:
                    self.phase, self.walk = "climb", None
            return cmd
        along, off = self.side * lx, self.side * ly        # forward and left of the centre line
        if along > (0.0 if self.up else STEPS_HALF + 0.2):
            self.finish("done", "on the platform" if self.up else "down the steps")
            return np.zeros(3, np.float32)
        e = wrap(lyaw - (0.0 if self.side > 0 else math.pi)) + float(np.clip(2.0 * off, -0.5, 0.5))
        if abs(e) > 0.8:                                   # face along the steps first
            return np.array([0, 0, np.clip(-2.0 * e, -0.8, 0.8)], np.float32)
        return np.array([0.2, 0, np.clip(-2.0 * e, -0.8, 0.8)], np.float32)


class KickBall(PushObject):
    """Walk up behind a ball, put it in front of one foot and kick it with the trained kick (policy `v15-kick`).

    The kick is trained for the right foot and cannot see the ball; the left foot uses its mirror image. Measured in the
    playground: it needs the ball's centre 6-10 cm ahead and 3-6 cm to the side, and it only starts from the default
    pose, so that pose is held first."""

    AHEAD, SIDE = 0.09, 0.045            # where the ball should be, robot frame (m)
    HOLD_S, KICK_S, AFTER_S = 0.4, 1.5, 1.0
    X_OK, Y_OK = (0.05, 0.105), (0.022, 0.068)
    BRAKE = 0.125                        # stop walking here: it coasts 2-6 cm

    def __init__(self, sim: "SimCore", oid: str, direction: float, foot: str | None = None):
        super().__init__(sim, oid, 0.3, direction)
        self.kind, self.timeout, self.retries = "kick", 60.0, 5
        self.foot = foot
        self.params = {"object": oid, "direction_deg": round(math.degrees(direction), 1), "foot": foot or "either"}
        self.t_phase, self.brake, self.t_line = 0.0, self.BRAKE, None

    def _enter(self, phase: str, now: float):
        self.phase, self.t_phase = phase, now

    def _ball(self, sim):
        """Ball centre in the robot frame: ahead, left."""
        x, y, yaw = sim.robot_xy_yaw()
        rel = self._obj(sim) - np.array([x, y])
        c, s = math.cos(yaw), math.sin(yaw)
        return c * rel[0] + s * rel[1], -s * rel[0] + c * rel[1]

    def _again(self, why: str):
        self.tries += 1
        if self.tries > self.retries:
            self.finish("failed", f"could not kick it: {why}")
        self.phase, self.waypoint, self.brake, self.t_line = "approach", None, self.BRAKE, None
        return np.zeros(3, np.float32)

    def command(self, sim):
        now, still = float(sim.data.time), np.zeros(3, np.float32)
        if sim.perception_mode == "eye":
            self._mem(sim)
        x, y, yaw = sim.robot_xy_yaw()
        if self.phase in ("approach", "creep"):
            o, r = self._obj(sim), np.array([x, y])
            if self.foot is None:            # the foot that needs the smaller side step
                self.foot = "right" if float((r - o) @ self.n) >= 0 else "left"
            side = self.SIDE if self.foot == "right" else -self.SIDE    # robot stands this far left of the ball's line
            ahead, left = self._ball(sim)
            err = left + side                # > 0: the ball is too far left for this foot
        if self.phase == "approach":
            back = 0.20
            if self.t_line is None:
                self.t_line = now
            elif now - self.t_line > 20.0:
                return self._again("could not line up")
            if self.waypoint is None and float((r - o) @ self.d) > -0.05:       # on the far side: walk around it
                self.waypoint = o + self.n * (1 if float((r - o) @ self.n) >= 0 else -1) * 0.20 - self.d * 0.05
            if self.waypoint is not None:
                cmd, _ = self._goto(sim, *self.waypoint, self.dir)
                if cmd is not None:
                    return cmd
                self.waypoint = None
            cmd, _ = self._goto(sim, *(o - self.d * back + self.n * side), self.dir)
            if cmd is not None:
                return cmd
            e = wrap(self.dir - yaw)
            if abs(e) > 0.12:
                return np.array([0, 0, np.clip(2.0 * e, -0.8, 0.8)], np.float32)
            self._enter("creep", now)
        if self.phase == "creep":            # slowly up to the ball, keeping it in front of the foot
            if ahead < self.brake:
                self._enter("hold", now)
                return still
            if ahead > 0.35 or abs(err) > 0.10 or now - self.t_phase > 8.0:
                return self._again("the ball got away")
            wz = float(np.clip(2.0 * wrap(self.dir - yaw), -0.4, 0.4))
            return np.array([0.11, float(np.clip(2.0 * err, -0.06, 0.06)), wz], np.float32)
        if self.phase == "hold" and now - self.t_phase >= self.HOLD_S:
            ahead, left = self._ball(sim)
            side = -left if self.foot == "right" else left
            if self.X_OK[1] < ahead < 0.2 and self.Y_OK[0] <= side <= self.Y_OK[1]:    # stopped short: a step more
                self.brake = self.X_OK[1] - 0.005
                self._enter("creep", now)
                return still
            if not (self.X_OK[0] <= ahead <= self.X_OK[1] and self.Y_OK[0] <= side <= self.Y_OK[1]):
                sim.log(f"kick: ball at {ahead * 100:.0f} cm ahead, {side * 100:.0f} cm to the side: lining up again")
                return self._again("could not line up")
            self.p0 = self._obj(sim).copy()
            sim.kick_policy().reset()
            self._enter("kick", now)
        elif self.phase == "kick" and now - self.t_phase >= self.KICK_S:
            sim.policy.reset()
            self._enter("after", now)
        elif self.phase == "after" and now - self.t_phase >= self.AFTER_S:
            if sim.perception_mode == "eye":   # the ball is gone from where the eye last saw it
                self.finish("done", f"kicked with the {self.foot} foot")
                return still
            gone = float(np.linalg.norm(self._obj(sim) - self.p0))
            if gone < 0.15:
                return self._again("missed the ball")
            self.finish("done", f"kicked with the {self.foot} foot; the ball rolled {gone:.1f} m so far")
        return still

    def act(self, sim, s: Signals) -> np.ndarray | None:
        """Joint offsets while holding the default pose or kicking; None: the walker drives."""
        if self.phase == "hold":
            return np.zeros(16, np.float32)
        if self.phase != "kick":
            return None
        if self.foot == "right":
            return sim.kick_policy().act(s, np.zeros(3, np.float32))
        flip = np.array([-1, 1, -1], np.float32)
        m = Signals(gyro=s.gyro * flip, gravity=s.gravity * -flip, joint_pos=_mirror16(s.joint_pos),
                    joint_vel=_mirror16(s.joint_vel), dt=s.dt)
        return _mirror16(sim.kick_policy().act(m, np.zeros(3, np.float32)))


class ChaseBall(Behavior):
    """Find a ball, walk to it, kick it, find it again (MicroSocCat#28). With the robot's own eye it only knows balls it has
    seen: it turns on the spot to search, and gives up after a full turn and a half without one."""

    SEARCH_S, ROLL_S = 19.0, 2.0         # 1.5 turns at 0.5 rad/s; time for a kicked ball to roll before looking again

    def __init__(self, kicks: int | None = None):
        super().__init__("chase_ball", {"kicks": kicks or "until stopped"}, timeout=math.inf)
        self.left, self.done, self.failed = kicks or math.inf, 0, 0
        self.phase, self.t, self.inner = "search", None, None

    def interrupted(self):
        self.phase, self.t, self.inner = "search", None, None

    def _nearest(self, sim):
        now, (x, y, _) = float(sim.data.time), sim.robot_xy_yaw()
        if sim.perception_mode == "eye":
            balls = [k for k, v in sim.memory.objects.items() if v["kind"] == "ball" and now - v["last_seen_s"] < 1.0]
        else:                                                     # not one that has rolled off the table
            z = sim.ground() - sim.step_height()
            balls = [k for k, v in sim.active.items() if v["kind"] == "ball" and abs(sim.data.xpos[v["body"]][2] - z) < 0.1]
        return min(balls, key=lambda k: float(np.hypot(*(sim.object_xy(k) - np.array([x, y])))), default=None)

    def command(self, sim):
        now, still = float(sim.data.time), np.zeros(3, np.float32)
        self.t = now if self.t is None else self.t
        if self.phase == "roll":
            if now - self.t > self.ROLL_S:
                self.phase, self.t = "search", now
            return still
        if self.phase == "search":
            oid = self._nearest(sim)
            if oid is None:
                if now - self.t > self.SEARCH_S or sim.perception_mode != "eye":
                    self.finish("done" if self.done else "failed", f"no ball in sight; kicked {self.done}")
                    return still
                return np.array([0, 0, 0.5], np.float32)
            x, y, _ = sim.robot_xy_yaw()
            o = sim.object_xy(oid)
            self.inner, self.phase = KickBall(sim, oid, math.atan2(o[1] - y, o[0] - x)), "kick"
            self.inner.t0 = now
        k = self.inner
        cmd = k.command(sim)
        if k.status == "running" and now - k.t0 > k.timeout:
            k.finish("failed", "timed out")
        if k.status == "running":
            return cmd
        self.phase, self.t, self.inner = "roll", now, None
        if k.status == "done":
            self.done, self.failed, self.left = self.done + 1, 0, self.left - 1
            sim.log(f"chase: {k.message}")
        else:
            self.failed += 1
            sim.log(f"chase: {k.message}; looking for it again")
        if self.left <= 0 or self.failed >= 3:
            self.finish("done" if self.done else "failed", f"kicked {self.done}" + (f"; then {k.message}" if self.failed else ""))
        return still

    def act(self, sim, s: Signals):
        return self.inner.act(sim, s) if self.inner is not None else None


class Greeter(GreeterMixin, Behavior):
    """Look for people and greet them, until stopped (greeter.py)."""

    def __init__(self, seed=0, limit=None):
        super().__init__("greeter", {"state": "scan", "person": None, "greeted": 0}, timeout=math.inf)
        self.start(seed, limit)


def _mirror16(x: np.ndarray) -> np.ndarray:
    """Left/right mirror of 16 joint targets in policy order (legs 0-4 / 5-9 swap with opposite signs,
    neck yaw flips, head pitch stays, arms 12-13 / 14-15 swap with the same signs)."""
    m = np.array(x, dtype=np.float32).copy()
    m[..., 0:5], m[..., 5:10] = -x[..., 5:10], -x[..., 0:5]
    m[..., 10] = -x[..., 10]
    m[..., 12:14], m[..., 14:16] = x[..., 14:16], x[..., 12:14]
    return m


class GetUpRoutines:
    """Open-loop get-up motions found by scripts/soccat_getup_search.py: per lying pose, joint-target knots
    0.4 s apart (policy order). The robot settles, plays the knots, ramps to STAND and holds it."""

    def __init__(self, directory: Path = GETUP_DIR):
        self.knots: dict[str, np.ndarray] = {}
        self.goal_pose: dict[str, np.ndarray] = {}   # routines that end in crouch_sit (--goal crouch): its pose
        for f in sorted(Path(directory).glob("best-*.npz")) if Path(directory).exists() else []:
            z = np.load(f, allow_pickle=True)
            if bool(z.get("ok", False)) or "force" in f.name:
                name = f.stem[len("best-"):].replace("-force", "")
                self.knots[name] = np.asarray(z["knots"], np.float32)
                if "goal" in z.files and str(z["goal"]) == "crouch":
                    self.goal_pose[name] = np.asarray(z["goal_pose"], np.float32)
        if "side" in self.knots and "side_mirror" not in self.knots:
            self.knots["side_mirror"] = _mirror16(self.knots["side"])
            if "side" in self.goal_pose:
                self.goal_pose["side_mirror"] = _mirror16(self.goal_pose["side"][None])[0]

    @staticmethod
    def classify(R: np.ndarray, z: float, stand_z: float) -> str:
        """Lying pose from the trunk rotation (columns = body axes in the world)."""
        if R[2, 2] > 0.5:
            return "upright" if z > 0.85 * stand_z else "rump_sit"
        ax = {"face_down": -R[2, 0], "face_up": R[2, 0], "side": R[2, 1], "side_mirror": -R[2, 1]}
        return max(ax, key=ax.get)

    def target(self, name: str, t: float, home: np.ndarray, start: np.ndarray):
        """Joint targets (policy order) t s into routine `name`, or None when it has finished."""
        k = self.knots[name]
        end = self.goal_pose.get(name, home)
        path = np.concatenate([start[None], k, end[None]])
        n_mot = len(k) * GETUP_KNOT_S
        if t < GETUP_SETTLE_S:
            return start
        t -= GETUP_SETTLE_S
        if t < n_mot:
            u = t / GETUP_KNOT_S
            i = int(u)
            return path[i] + (u - i) * (path[i + 1] - path[i])
        t -= n_mot
        if t < GETUP_RAMP_S:
            return path[-2] + (t / GETUP_RAMP_S) * (path[-1] - path[-2])
        return end if t < GETUP_RAMP_S + GETUP_HOLD_S else None

# ----------------------------------------------------------------------------------------------

class SimCore:
    def __init__(self, registry: PolicyRegistry, policy: str | None = None, plastic_gears=False,
                 vin=7.4, mass_kg=None, seed=0, robot: str = DEFAULT_ROBOT,
                 firm_floor: bool = False, lab: bool = False, servo: str = "xl330", servo_kp: float | None = None):
        self.servo, self.servo_kp, self.lab, self.vin = servo, servo_kp, lab, vin      # lab: the Makers Lab tables stand around the origin
        self.registry = registry
        self.spec = get_spec(robot)
        # servo gears: the model's training default (v1.4 metal hips/knees, v1.5 all plastic) unless forced
        plastic_gears = plastic_gears or not self.spec.metal_gears
        self.lock = threading.RLock()
        self.events = collections.deque(maxlen=60)
        self.plastic_gears = plastic_gears
        self.substeps = FIRM_SUBSTEPS if firm_floor else 1   # physics steps per 5 ms
        self._build(plastic_gears, vin, mass_kg, seed)

        self.cmd = np.zeros(3, np.float32)
        self.cmd_source = "none"
        self.behavior: Behavior | None = None
        self.last_behavior: Behavior | None = None
        self.paused, self.speed, self.auto_reset = False, 1.0, False
        self.getup_routines = GetUpRoutines()
        self.getup_policy = None
        if GETUP_POLICY in registry.names():
            try:
                self.getup_policy = registry.get(GETUP_POLICY)
            except Exception as e:  # noqa: BLE001
                self.log(f"get-up policy not loaded: {e}")
        self.auto_getup = bool(self.getup_policy or self.getup_routines.knots)   # try to get up after a fall (else wait for reset)
        self.getup: dict | None = None
        self.fallen, self.fallen_since = False, None
        self.greet, self.gaze = True, (False, 0.0)     # wave at someone who looks; (looking, when) from a real camera
        self.looked_s, self._away_s, self._greeted, self._greet_t, self._gaze_t = 0.0, 0.0, False, -1e9, 0.0
        self.free_play = False                         # the agent picks its own actions while nobody asks for anything
        self.play_home = [0.0, 0.0]                    # and stays around here
        self.dont_stop, self._drive_on = False, None   # carry on with any action after a fall (per action: b.dont_stop)
        self.push_force, self.push_until = np.zeros(3), -1.0
        self.pusher_enabled = False
        self.camera = {"position": [0.8, -0.8, 0.5], "look_at": [0.0, 0.0, 0.1], "up": [0, 0, 1],
                       "fov_deg": 50.0, "aspect": 4 / 3, "source": "default"}
        self.active: dict[str, dict] = {}        # spawned object id -> slot
        self.camera_setter = None                # set by a viewer: f(position, look_at)
        self.on_api_action = None                # set by a viewer: f(route, body) for its activity log
        self.inbox: collections.deque = collections.deque(maxlen=10)   # human utterances for the agent
        self.posture = "stand"   # stand | sit | standing_up: the last two run the crouch-sit policy (or the combined one's sit flag)
        self.posture_t = 0.0
        self.stops = 0   # how often someone said / pressed stop (the agent drops a plan made before it)
        # voice input (the agent process reads the mic; the viewer / API choose the mode)
        # what objects the LLM / behaviours use: "truth" = the simulator's positions, "eye" = only what the
        # head camera has seen (perception.py), remembered in world coordinates
        self.perception_mode = "truth"
        self.memory = ObjectMemory()
        # how far away a thing seen by the eye is: "depth" = the renderer's exact depth image, which no real camera has;
        # "floor" = from where it touches the floor in the picture, as one camera can
        self.eye_ranging, self.auto_perceive = "depth", True
        self.map = ObstacleMap()                       # what the distance sensor found standing around (navigate.py)
        self.walls: list[tuple] = []                   # (x, y, yaw, length) of the walls that are out
        self.localizer: Localizer | None = None        # corrects it by the map of the lab's tables, see localize
        self.odometry: dict | None = None              # errors of the robot's own sense of place, see set_odometry
        self._sense_rng = np.random.default_rng(seed + 1)
        self.mic = {"mode": "off", "hold_until": 0.0, "status": "voice off (needs agent.py --voice)"}
        self.steps: tuple | None = None                # (x, y, yaw) of the steps while they are out
        self.people: dict[str, tuple] = {}             # stand-ins that are out: name -> (x, y, yaw, height)
        self.table: tuple | None = None                # (x, y) of the table's centre while it is out
        self.ledge_guard, self.guard = True, LedgeGuard(seed)      # do not walk off edges (ledge.py)
        self._guard_t, self._blocked, self._step_until, self._step_seen, self._look_t0 = -1.0, None, -1.0, None, -1e9
        self.stairs_mode = False                       # drive with the stairs walker all the time
        self.policy = registry.get(policy or registry.default)
        self._driving = self.policy                    # the network whose last action is the robot's: see _pick_walker
        self.reset_robot(0.0, 0.0, 0.0)
        self.log(f"policy {self.policy.name} loaded")
        self._render_q: queue.Queue = queue.Queue()
        threading.Thread(target=self._render_worker, daemon=True).start()
        threading.Thread(target=self._perception_worker, daemon=True).start()

    # -- model ---------------------------------------------------------------------------------
    def _build(self, plastic, vin, mass_kg, seed):
        SPEC, SCENE = self.spec, self.spec.scene_xml
        base = mujoco.MjModel.from_xml_path(str(SCENE))
        key = base.key("STAND")
        # robot = free joint + servos + passive joints (v1.5 tail); props come after it in qpos / qvel
        self.nq_robot, self.nv_robot = base.nq, base.nv
        self.stand_qpos = np.array(key.qpos[:self.nq_robot])
        self.default = np.array(key.ctrl, dtype=np.float32)
        # eye camera on the head, looking along the trunk's forward axis at the STAND pose
        d0 = mujoco.MjData(base)
        mujoco.mj_resetDataKeyframe(base, d0, key.id)
        mujoco.mj_forward(base, d0)
        hid = base.body("head_pitch").id
        Rh, ph = d0.xmat[hid].reshape(3, 3), d0.xpos[hid]
        tilt = math.radians(20)   # look 20 deg down so the floor in front is in view
        fwd = np.array([math.cos(tilt), 0, -math.sin(tilt)])
        up = np.array([math.sin(tilt), 0, math.cos(tilt)])
        eye_world = ph + EYE_FWD * np.array([1.0, 0, 0]) + EYE_UP * np.array([0, 0, 1.0])
        eye_pos = Rh.T @ (eye_world - ph)
        xy = np.concatenate([Rh.T @ np.cross(fwd, up), Rh.T @ up])   # camera x = right, y = up

        self.slots: dict[str, dict] = {}
        park = itertools.count()

        def edit(spec: mujoco.MjSpec):
            for k in list(spec.keys):
                spec.delete(k)  # props change nq; the robot's STAND state is set by hand
            for t in spec.textures:
                if t.name == "groundplane":     # grey instead of blue: the eye goes by colour and would see blue things
                    t.rgb1, t.rgb2 = [0.30, 0.30, 0.31], [0.21, 0.21, 0.22]
            head = spec.body("head_pitch")
            head.add_camera(name="eye", pos=eye_pos, xyaxes=xy, fovy=70)
            wb = spec.worldbody
            pb = wb.add_body(name="pusher", mocap=True, pos=PUSHER_PARK)
            pb.add_geom(name="pusher", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[PUSHER_RADIUS, 0, 0],
                        rgba=[1.0, 0.35, 0.2, 0.55], contype=15, conaffinity=15, condim=3)
            add_people(wb)
            tb = wb.add_body(name="table", mocap=True, pos=[0.0, 0.0, -2.0])
            tb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, -0.02], size=[TABLE_LENGTH / 2, TABLE_WIDTH / 2, 0.02],
                        rgba=[0.62, 0.47, 0.33, 1.0], contype=15, conaffinity=15, condim=3)
            sb = wb.add_body(name="steps", mocap=True, pos=PUSHER_PARK)
            for i in range(1, STEP_N + 1):             # slabs on top of each other, reaching below the floor
                sb.add_geom(name=f"step{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, i * STEP_H - 0.1],
                            size=[STEPS_HALF - (i - 1) * STEP_RUN, STEP_WIDTH / 2, 0.1],
                            rgba=[0.55 + 0.1 * i, 0.5 + 0.1 * i, 0.4 + 0.1 * i, 1.0], contype=15, conaffinity=15, condim=3)
            if self.lab:
                makers_lab.add_lab(spec)
            for i in range(WALLS):                      # to walk around and to look behind
                b = wb.add_body(name=f"wall{i}", mocap=True, pos=[-40.0 - i, 20.0, -2.0])
                b.add_geom(name=f"wall{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.5, WALL_THICK / 2, WALL_H / 2], pos=[0, 0, WALL_H / 2],
                           rgba=[0.72, 0.72, 0.74, 1.0], contype=15, conaffinity=15, condim=3)
            for kind, k in OBJECT_KINDS.items():
                for (cname, rgb), _ in zip(COLORS, range(k["count"])):
                    oid = f"{kind}_{cname}"
                    i = next(park)
                    pos = [-30.0 - 0.3 * i, 30.0, k["half"]]
                    b = wb.add_body(name=f"obj_{oid}", pos=pos)
                    b.add_freejoint(name=f"obj_{oid}")
                    gt = mujoco.mjtGeom.mjGEOM_BOX if k["type"] == "box" else mujoco.mjtGeom.mjGEOM_SPHERE
                    size = [k["half"]] * 3 if k["type"] == "box" else [k["half"], 0, 0]
                    b.add_geom(name=f"obj_{oid}", type=gt, size=size, rgba=[*rgb, 1.0], mass=k["mass"],
                               contype=15, conaffinity=15, condim=6 if k["type"] == "sphere" else 3, priority=1,
                               friction=[PROP_FRICTION, 0.02, ROLLING * k["half"]] if k["type"] == "sphere"
                               else [PROP_FRICTION, 0.005, 0.0001])
                    self.slots[oid] = {"id": oid, "kind": kind, "color": cname, "park": np.array(pos)}

        bam_model = ip.load_bam_model(SPEC.kp_fw, vin, ip.BAM_MAX_CURRENT)   # the model's trained P gain
        if self.servo != "xl330":
            bam_model = servos.load(self.servo, vin, self.servo_kp, like=bam_model)
            plastic = True                                  # one motor model on every joint
            mass_kg = mass_kg or float(base.body_subtreemass[base.body("trunk_base").id]
                                       + base.nu * (servos.HD1910_KG - servos.XL330_KG))
        self.servo_kp, self.servo_stall = float(bam_model.actuator.kp), servos.stall(bam_model)
        self.servo_stiffness = servos.stiffness(bam_model)
        self.model, self.data, self.bam, _ = ip.load_mujoco_with_bam(
            str(SCENE), bam_model, PHYS_DT / self.substeps, VIN_SAG, min(ip.BAM_VIN_MIN, vin - VIN_FLOOR),
            per_joint_motors=() if plastic else ip.BAM_PER_JOINT_MOTORS, edit_spec=edit)
        m = self.model
        if self.substeps > 1:
            m.geom_solref[:] = (FIRM_SOLREF_S, 1.0)
            m.geom_solimp[:, :3] = (0.95, 0.99, 0.001)
        for name in ["table"] + [f"step{i}" for i in range(1, STEP_N + 1)]:      # these feel like the floor
            for k in ("solref", "solimp", "friction", "priority", "condim"):
                getattr(m, "geom_" + k)[m.geom(name).id] = getattr(m, "geom_" + k)[m.geom("floor").id]
        # the parked props 30 m away inflate the extent, which scales the near clip plane: keep the robot's
        m.stat.extent, m.stat.center[:] = base.stat.extent, base.stat.center
        robot_bodies = [i for i in range(1, m.nbody) if m.body_rootid[i] == m.body("trunk_base").id]
        if mass_kg:
            s = mass_kg / m.body_mass[robot_bodies].sum()
            m.body_mass[robot_bodies] *= s
            m.body_inertia[robot_bodies] *= s
        self.robot_mass = float(m.body_mass[robot_bodies].sum())
        SPEC = self.spec
        # Policies see joints in MuJoCo joint order (the body tree, as mjlab trains them); ctrl and the STAND
        # keyframe's ctrl are in actuator order. On SoCCat v1.4 the two differ at the arms: the spec's joint
        # lookup table maps between them.
        SPEC.check_actuators([m.joint(int(m.actuator_trnid[i, 0])).name for i in range(m.nu)])
        self.policy_index_of_actuator = np.array(SPEC.policy_index_of_ctrl)
        self.default_policy = SPEC.from_ctrl(self.default).astype(np.float32)
        self.qadr = [int(m.joint(n).qposadr[0]) for n in SPEC.joint_names]   # policy order
        # upper-body override (mimic / gestures): absolute joint angles for the head and arms, slewed;
        # the walking policy keeps the legs. Streamed poses expire 1 s after the last update.
        self.upper_idx = {n: SPEC.joint_names.index(n) for n in UPPER_JOINTS}
        self.upper_range = {n: tuple(m.jnt_range[m.joint(n).id]) for n in UPPER_JOINTS}
        self.upper_goal: dict[str, float] = {}
        self.upper_now: np.ndarray | None = None
        self.upper_expires = 0.0
        self._mirror = mirror_tables(m, list(SPEC.joint_names))
        self._yaw_wanted, self._arm_wanted = 0.0, 0.0     # last step's head yaw; right minus left shoulder pitch
        self.heading_hold = True
        self._hold: list | None = None         # [since, heading or None, summed error] while told to walk straight
        self._go_t: float | None = None         # since when the robot has been told to move
        self._mimic_until: float | None = None      # sim time: free play copies for a while, then plays on
        self._person_seen_t, self._people_t, self._see_rng = -1e9, -1e9, np.random.default_rng(seed)     # when its camera last had somebody in view
        self.mimic_on = False   # playground/mimic.py streams /upper_pose only while this is on
        self.dadr = [int(m.joint(n).dofadr[0]) for n in SPEC.joint_names]
        self.trunk = m.body("trunk_base").id
        self.gyro_adr = m.sensor_adr[m.sensor("imu_ang_vel").id]
        self.pusher_mocap = m.body_mocapid[m.body("pusher").id]
        self.steps_mocap = m.body_mocapid[m.body("steps").id]
        self.table_mocap = m.body_mocapid[m.body("table").id]
        for oid, slot in self.slots.items():
            j = m.joint(f"obj_{oid}")
            slot["qadr"], slot["dadr"] = int(j.qposadr[0]), int(j.dofadr[0])
            slot["body"] = m.body(f"obj_{oid}").id
        self.delay = ip.BamCommandDelay(ip.BAM_DELAY_MIN_LAG * self.substeps,
                                        ip.BAM_DELAY_MAX_LAG * self.substeps, seed=seed)   # same milliseconds

    # -- logging / small getters --------------------------------------------------------------
    def log(self, text: str):
        self.events.append((round(float(self.data.time), 2), text))

    def true_xy_yaw(self):
        p = self.data.xpos[self.trunk]
        return float(p[0]), float(p[1]), yaw_of(self.data.xmat[self.trunk].reshape(3, 3))

    def robot_xy_yaw(self):
        """Where the robot thinks it is: the simulator's exact pose, or with set_odometry() one that drifts."""
        if self.localizer is not None:
            return tuple(self.localizer.pose)
        return self.true_xy_yaw() if self.odometry is None else tuple(self.odometry["now"])

    def localize(self, start=None, seed=0):
        """On the lab's tables: correct the drift by the map of them (localize.py), from a roughly known start."""
        fixed = {g[1]: g[2] for g in makers_lab._items() if g[1].startswith("station")}
        at = np.array([c[:2] for c in fixed.values()])
        (a, b, _), u = makers_lab.STATION, np.linspace(-0.5, 0.5, 5)
        rim = np.array([[a * s, b * t] for s in u for t in u if max(abs(s), abs(t)) == 0.5])
        self.localizer = Localizer(start or self.robot_xy_yaw(), self.lab_edge, np.vstack([self.lab_divider(), (at[:, None] + rim).reshape(-1, 2)]),
                                   at, seed)

    def set_odometry(self, distance=0.92, turn=1.02, drift_deg_s=0.05) -> None:
        """Let the robot's sense of place drift as counting steps and a gyro would: it notices `distance` of the way it goes,
        `turn` of its turns, plus a slow drift. The numbers are assumptions. None as distance: exact again."""
        with self.lock:
            here = self.true_xy_yaw()
            self.odometry = None if distance is None else {"distance": distance, "turn": turn, "drift": math.radians(drift_deg_s),
                                                           "now": list(here), "true": here}

    def _count_steps(self):
        o = self.odometry
        x, y, yaw = self.true_xy_yaw()
        x0, y0, yaw0 = o["true"]
        dx, dy, a = x - x0, y - y0, o["now"][2] - yaw0
        o["true"] = (x, y, yaw)
        if self.localizer is not None:
            c, s = math.cos(yaw0), math.sin(yaw0)
            self.localizer.moved(o["distance"] * (c * dx + s * dy), o["distance"] * (-s * dx + c * dy),
                                 o["turn"] * wrap(yaw - yaw0) + o["drift"] * CONTROL_DT)
        o["now"][0] += o["distance"] * (math.cos(a) * dx - math.sin(a) * dy)
        o["now"][1] += o["distance"] * (math.sin(a) * dx + math.cos(a) * dy)
        o["now"][2] = wrap(o["now"][2] + o["turn"] * wrap(yaw - yaw0) + o["drift"] * CONTROL_DT)

    def _believer(self):
        """-> f(pos, mat): a sensor's pose in the world, moved to where the robot thinks it is now."""
        if self.odometry is None:
            return lambda pos, mat: (pos, mat)
        (x, y, yaw), (bx, by, byaw) = self.odometry["true"], self.robot_xy_yaw()
        c, s = math.cos(byaw - yaw), math.sin(byaw - yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        return lambda pos, mat: (R @ (pos - [x, y, 0]) + [bx, by, 0], R @ mat)

    def in_steps_frame(self):
        """-> x along the steps, y across, yaw relative to them."""
        x, y, yaw = self.robot_xy_yaw()
        sx, sy, syaw = self.steps
        c, s = math.cos(syaw), math.sin(syaw)
        return c * (x - sx) + s * (y - sy), -s * (x - sx) + c * (y - sy), wrap(yaw - syaw)

    @property
    def table_h(self) -> float:
        return makers_lab.TABLE_H if self.lab else TABLE_H

    @staticmethod
    def lab_edge(x, y):
        """How far inside the edge of the lab's tabletop (a long hexagon) a point is; negative outside."""
        half = sum(makers_lab.LONG if i % 2 == 0 else makers_lab.SHORT for i in range(makers_lab.TABLES_PER_SIDE)) / 2
        cut, deep = makers_lab.CUT, makers_lab.DEPTH
        return np.minimum(deep - np.abs(y), ((half - np.abs(x)) * deep - np.abs(y) * cut) / math.hypot(deep, cut))

    def lab_divider(self) -> np.ndarray:
        """The cable bar between the two halves, as obstacle points: like the tabletop, it is taken as known, it never moves."""
        (n, w, _), (xc, yc) = makers_lab.BAR, makers_lab.CLUSTER
        y = yc - makers_lab.BAR_GAP - w / 2
        return np.array([[xc + a, y + b] for a in np.linspace(-n / 2, n / 2, 51) for b in (-w / 2, 0.0, w / 2)])

    def field(self, start, around, points, discs) -> Field:
        """A map of ways (navigate.py), with what is known of the place."""
        if not self.lab:
            return Field(start, around, points, discs)
        return Field(start, [(-3.1, -0.7), (3.1, 0.7)], np.vstack([np.reshape(points, (-1, 2)), self.lab_divider()]), discs, 0.1, self.lab_edge)

    def speed_now(self) -> tuple:
        """Velocity in the robot's frame (forward, left, turn); on a robot this comes from its odometry."""
        R, v = self.data.xmat[self.trunk].reshape(3, 3), self.data.qvel
        yaw = yaw_of(R)
        return (math.cos(yaw) * v[0] + math.sin(yaw) * v[1], -math.sin(yaw) * v[0] + math.cos(yaw) * v[1], float(v[5]))

    def on_table(self, x=None, y=None) -> bool:
        if self.lab:
            here = x is None
            x, y = self.true_xy_yaw()[:2] if here else (x, y)
            return bool(self.lab_edge(x, y) > 0 and (not here or self.data.time <= 0 or self.data.xpos[self.trunk][2] > self.table_h))
        if self.table is None:
            return False
        x, y = self.robot_xy_yaw()[:2] if x is None else (x, y)
        return (abs(x - self.table[0]) <= TABLE_LENGTH / 2 and abs(y - self.table[1]) <= TABLE_WIDTH / 2
                and (self.data.time <= 0 or self.data.xpos[self.trunk][2] > TABLE_H))

    def ground(self) -> float:
        """Height of what the robot stands on, under its trunk."""
        return self.table_h * self.on_table() + self.step_height()

    def step_height(self) -> float:
        """How far up the steps the robot is (0 = beside them)."""
        if self.steps is None:
            return 0.0
        x, y, _ = self.in_steps_frame()
        if abs(y) > STEP_WIDTH / 2 or abs(x) > STEPS_HALF:
            return 0.0
        return STEP_H * min(STEP_N, 1 + int((STEPS_HALF - abs(x)) / STEP_RUN))

    def trunk_z(self) -> float:
        return float(self.data.xpos[self.trunk][2]) - self.ground()

    def _pick_walker(self):
        """The network that drives now: the stairs walker on the steps, else the chosen policy. It takes over mid-stride,
        so it gets the last action and the gait phase of the one before."""
        b = self.behavior
        climbing = self.stairs_mode or float(self.data.time) < self._step_until or (isinstance(b, Climb) and b.phase == "climb")
        pol = self.policy
        if climbing and not self.fallen and self.posture == "stand" and self.cmd[0] > -0.03:   # it can't walk backwards
            pol = self.stairs_policy()
        elif self.mimic_on and not self.fallen and self.posture == "stand":
            pol = self.copy_policy() or pol
        if pol is not self._driving:
            old, self._driving = self._driving, pol
            pol.last_action = old.last_action.copy()
            if pol.clock_period and getattr(old, "clock_period", None):
                pol.phase = old.phase
            pol.mirrored = False
        if getattr(pol, "one_sided", False):
            pol.mirror = self._mirror
            pol.mirrored = self._pick_side(pol.mirrored)
        return pol

    def _hold_heading(self, now: float) -> np.ndarray:
        """The command the walker gets: the asked one, plus steering back to the held heading when that asks for no turn.
        Only for plain commands: the behaviours that go somewhere steer themselves."""
        plain = self.behavior is None or self.behavior.kind == "command"
        if not (self.heading_hold and plain and self.cmd[:2].any() and self.cmd[2] == 0):
            self._hold = None if plain and not self.cmd.any() else [now, None, 0.0]
            return self.cmd
        yaw = self.robot_xy_yaw()[2]
        if self._hold is None:                                   # from standing: the way it faces now
            self._hold = [now, yaw, 0.0]
        since, held, total = self._hold
        if held is None:                                         # straight after a turn
            if now - since < HOLD_SETTLE_S:
                return self.cmd
            held = yaw
        e = wrap(held - yaw)
        if abs(e) > HOLD_LET_GO:
            held, e, total = yaw, 0.0, 0.0
        total = float(np.clip(total + e * CONTROL_DT, -0.4, 0.4))
        self._hold = [since, held, total]
        lim = self.policy_limits()["wz"]
        wz = np.clip(HOLD_P * e + HOLD_I * total, max(lim[0], -HOLD_MAX), min(lim[1], HOLD_MAX))
        return np.array([self.cmd[0], self.cmd[1], wz], np.float32)

    def _pick_side(self, mirrored: bool) -> bool:
        """Run the walker as its own mirror image? As trained it freezes when told to step left or to walk with its head
        turned right, and slides 6-12 cm when it waves its right arm; the other side of each is fine. So everything on
        its weak side goes through the mirror. Nothing one-sided asked for: stay as it is, no needless switching."""
        if self.fallen or self.posture != "stand":
            return False
        vx, vy, wz = self.cmd
        if not self.cmd.any():                                   # standing: the raised arm decides
            return self._arm_wanted > 0 if abs(self._arm_wanted) > 0.1 else mirrored
        if abs(vy) > 0.03 and abs(vx) < 0.05:
            return bool(vy > 0)
        return self._yaw_wanted < 0 if abs(self._yaw_wanted) > 0.1 else mirrored

    def _tof(self, dirs):
        """The head's distance sensor: how far away is the first thing along each ray."""
        m, d, hid = self.model, self.data, self.model.body("head_pitch").id
        out, geom, group = np.empty(len(dirs)), np.zeros(1, np.int32), np.array([1, 1, 1, 1, 1, 1], np.uint8)
        for i, v in enumerate(dirs):
            r = mujoco.mj_ray(m, d, self._tof_pos, v, group, 1, hid, geom)
            own = geom[0] >= 0 and m.body_rootid[m.geom_bodyid[geom[0]]] == m.body_rootid[self.trunk]
            out[i] = np.nan if own else np.inf if r < 0 else r
        return out

    def _sense(self, now: float):
        """One frame of the 8x8 sensor for the ledge guard and the obstacle map."""
        x, y, yaw = self.robot_xy_yaw()
        hid = self.model.body("head_pitch").id
        R = self.data.xmat[hid].reshape(3, 3)
        self._tof_pos = self.data.xpos[hid] + R @ SENSOR
        pos, mat = self._believer()(self._tof_pos, R)
        frame = {}

        def cast(dirs):
            frame["dirs"], frame["dist"] = dirs, self._tof(dirs if self.odometry is None else dirs @ mat @ R.T)
            return frame["dist"]
        self.guard.look(pos, mat, (x, y, self.ground()), cast)
        r = frame["dist"] * (1 + NOISE * self._sense_rng.standard_normal(len(frame["dist"])))
        if self.localizer is not None and not self.fallen:
            c, s = math.cos(yaw), math.sin(yaw)
            back = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])               # into the robot's own frame
            self.localizer.distances(back @ (pos - [x, y, self.ground()]), frame["dirs"] @ back.T, r, RANGE)
        if not self.fallen and self.data.xmat[self.trunk][8] > 0.9:
            self.map.look(pos, frame["dirs"], r, self.ground(), now, (x, y), RANGE)

    def known_objects(self) -> list[tuple]:
        """[(id, kind, colour, (x, y), times seen)] of what the robot knows of: the simulator's list or what its eye found."""
        if self.perception_mode == "eye":
            return [(k, o["kind"], o["color"], o["position"][:2], sum(o["votes"].values())) for k, o in list(self.memory.objects.items())]
        return [(k, s["kind"], s["color"], self.data.xpos[s["body"]][:2].tolist(), 9) for k, s in list(self.active.items())]

    def obstacles(self, without=(), skip=None) -> tuple:
        """What to walk around: (points, discs), leaving out discs `without` (x, y, r) and the object `skip`."""
        discs = [(*p, OBJECT_KINDS[kind]["half"]) for oid, kind, _, p, _ in self.known_objects()
                 if oid != skip and not any(math.dist(p, w[:2]) < w[2] for w in without)]
        return self.map.points(without=without), discs

    def distance_ahead(self) -> float:
        """From the robot's centre to the nearest thing standing in its way, by the head's distance sensor (inf: nothing seen)."""
        hid = self.model.body("head_pitch").id
        R = self.data.xmat[hid].reshape(3, 3)
        self._tof_pos = self.data.xpos[hid] + R @ SENSOR
        a = (np.arange(ZONES) + 0.5) / ZONES * FOV - FOV / 2
        el, az = np.meshgrid(a, a, indexing="ij")
        dirs = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1).reshape(-1, 3) @ R.T
        r = self._tof(dirs)
        x, y, yaw = self.robot_xy_yaw()
        best = math.inf
        for v, q in zip(dirs, r):
            if np.isfinite(q) and q < RANGE:
                p = self._tof_pos + v * q
                fwd = math.cos(yaw) * (p[0] - x) + math.sin(yaw) * (p[1] - y)
                left = -math.sin(yaw) * (p[0] - x) + math.cos(yaw) * (p[1] - y)
                if p[2] > self.ground() + 0.05 and abs(left) < 0.25 and fwd > 0:
                    best = min(best, fwd)
        return best

    def _mind_edges(self, now: float):
        """Look with the distance sensor; hold back any walk that leads over an edge; take the stairs walker for small steps."""
        look = now - self._guard_t >= 0.1 or now < self._guard_t
        if look:
            self._guard_t = now
            self._sense(now)
        if not self.ledge_guard or self.fallen:
            self._blocked = None
            return
        x, y, yaw = self.robot_xy_yaw()
        if look:
            self._step_seen = self.guard.step_ahead(x, y, yaw, float(self.cmd[0]), float(self.cmd[1]))
            if self._step_seen == "step":
                self._step_until = now + 1.5
        if self.posture != "stand" or not self.cmd[:2].any():
            if not self.cmd.any():
                self._blocked = None
            return
        why = self.guard.check(x, y, yaw, float(self.cmd[0]), float(self.cmd[1]))
        why = why or (self._step_seen if self._step_seen == "edge" else None)
        if why == "unseen" and self.lab:                # not seen yet, but known: the tabletop is on its map
            v = math.hypot(*self.cmd[:2])
            c, n = math.cos(yaw), math.sin(yaw)
            dx, dy = (c * self.cmd[0] - n * self.cmd[1]) / v, (n * self.cmd[0] + c * self.cmd[1]) / v
            if self.lab_edge(x + 0.17 * dx, y + 0.17 * dy) > 0.03:
                why = None
        if why not in ("edge", "unseen"):
            self._blocked = None
            return
        b = self.behavior
        if why == "unseen" and b is not None and b.kind != "command":      # turn on the spot and look, up to once around
            if now - self._look_t0 > 40.0:
                self._look_t0 = now
                self.log("looking at the floor around me first")
            if now - self._look_t0 < 12.0:
                self.cmd[:] = (0.0, 0.0, 0.6)
                self._blocked = None
                return
        self.cmd[:2] = 0
        say = "there is an edge in the way" if why == "edge" else "I have not seen the floor there"
        if self._blocked is None:
            self._blocked = now
            self.log(f"not going on: {say}")
        if b is not None and now - self._blocked > 2.0 and b.kind not in ("command", "greeter"):
            b.finish("failed", say)
            self._end_behavior()

    def place_person(self, name="Ada", x=None, y=None, yaw_deg=None, height_m=1.2, remove=False) -> dict:
        """Put a stand-in person somewhere (default: 2 m ahead, facing the robot), move them or take them away."""
        if name not in PEOPLE:
            raise KeyError(f"unknown person {name!r}; use {', '.join(PEOPLE)}")
        with self.lock:
            if remove:
                self.people.pop(name, None)
                set_person(self, name, -40.0, 10.0 + PEOPLE.index(name), 0.0, 1.2)
            else:
                rx, ry, ryaw = self.robot_xy_yaw()
                if x is None or y is None:
                    x, y = rx + 2 * math.cos(ryaw), ry + 2 * math.sin(ryaw)
                if math.hypot(x - rx, y - ry) < 0.3:
                    raise RuntimeError("the robot is in the way")
                yaw = math.atan2(ry - y, rx - x) if yaw_deg is None else math.radians(yaw_deg)
                height = float(np.clip(height_m, 0.5, 2.0))
                self.people[name] = (float(x), float(y), yaw, height)
                set_person(self, name, x, y, yaw, height)
            return {"people": self.people_info()}

    def people_info(self) -> list[dict]:
        return [{"name": n, "position": [round(x, 2), round(y, 2)], "yaw_deg": round(math.degrees(a)), "height_m": h}
                for n, (x, y, a, h) in self.people.items()]

    def greet_people(self, count: int | None = None) -> dict:
        """Look for people and greet them until stopped (or `count` of them): enrolled ones by name from 0.5 m, others with a wave."""
        return self._start(Greeter(limit=count))

    def place_table(self, remove=False) -> dict:
        """Put a table under the robot (with it and everything near it on top), or take it away."""
        with self.lock:
            x, y, yaw = self.robot_xy_yaw()
            self.clear_objects()
            if self.steps is not None:
                self.place_steps(remove=True)
            self.table = None if remove else (x, y)
            self.data.mocap_pos[self.table_mocap] = [0.0, 0.0, -2.0] if remove else [x, y, TABLE_H]
            self.data.qpos[2] = 0.2 if remove else TABLE_H + 0.2
            mujoco.mj_forward(self.model, self.data)
            self.reset_robot(x, y, math.degrees(yaw))
            self.log("table removed" if remove else f"on a table, {TABLE_LENGTH} x {TABLE_WIDTH} m, {TABLE_H} m high")
            return {"table": self.table_info()}

    def table_info(self) -> dict | None:
        if self.table is None:
            return None
        x, y, _ = self.robot_xy_yaw()
        edge = min(TABLE_LENGTH / 2 - abs(x - self.table[0]), TABLE_WIDTH / 2 - abs(y - self.table[1]))
        return {"centre": [round(v, 3) for v in self.table], "size_m": [TABLE_LENGTH, TABLE_WIDTH], "height_m": TABLE_H,
                "robot_on_it": self.on_table(), "robot_to_edge_m": round(edge, 2)}

    def stairs_policy(self):
        if STAIRS_POLICY not in self.registry.names():
            raise RuntimeError(f"no stairs policy ({STAIRS_POLICY}) on this machine")
        if not hasattr(self, "_stairs_pol"):
            self._stairs_pol = self.registry.get(STAIRS_POLICY)
        return self._stairs_pol

    def copy_policy(self):
        """The model that drives while copying a person, or None when this machine doesn't have it."""
        if COPY_POLICY not in self.registry.names():
            return None
        if not hasattr(self, "_copy_pol"):
            self._copy_pol = self.registry.get(COPY_POLICY)
        return self._copy_pol

    def set_mimic(self, on: bool, seconds: float | None = None) -> dict:
        """Copy the person's arms and head (playground/mimic.py streams them). The robot stands still meanwhile.
        With `seconds` it is one of free play's games: it ends by itself and free play goes on."""
        with self.lock:
            self.mimic_on = bool(on)
            self._mimic_until = float(self.data.time) + seconds if on and seconds else None
            if self.mimic_on:
                self.free_play &= self._mimic_until is not None
                b = self.behavior
                if b is not None and b.kind not in STILL_KINDS:
                    b.finish("cancelled", "copying the person: it stands still")
                    self._end_behavior()
                self.cmd[:] = 0
                self._drive_on = None
                self.cmd_source = "copy"
                self.log("copying the person: standing still" + ("" if self.copy_policy() is not None
                         else f" (no {COPY_POLICY} model here, so the main model copies)"))
            else:
                self.upper_goal = {}
                self.log("stopped copying the person")
            return {"on": self.mimic_on, "standing_still": self.mimic_on}

    def set_free_play(self, on: bool) -> dict:
        """Free play around where the robot is now. It needs its legs, so copying a person ends (and the other way round)."""
        with self.lock:
            if on and self.mimic_on:
                self.set_mimic(False)
            if on:
                self.play_home = [round(v, 3) for v in self.robot_xy_yaw()[:2]]
            self.free_play = bool(on)
            return {"free_play": self.free_play, "home": self.play_home}

    def _no_walking_while_copying(self, what: str):
        if self._mimic_until is not None:        # only a game: anything asked for goes first
            self.set_mimic(False)
        if self.mimic_on:
            raise RuntimeError(f"can't {what} while copying the person: it stands still then; turn copying off first")

    def policy_limits(self) -> dict:
        return getattr(self.policy, "limits", {"vx": (-0.2, 0.3), "vy": (-0.15, 0.15), "wz": (-1.0, 1.0)})

    # -- control ------------------------------------------------------------------------------
    def _signals(self) -> Signals:
        d = self.data
        g = ip.PolicyInference.quat_rotate_inverse(None, d.xquat[self.trunk], np.array([0.0, 0.0, -1.0]))
        return Signals(gyro=d.sensordata[self.gyro_adr:self.gyro_adr + 3].astype(np.float32),
                       gravity=np.asarray(g, np.float32),
                       joint_pos=(d.qpos[self.qadr] - self.default_policy).astype(np.float32),
                       joint_vel=d.qvel[self.dadr].astype(np.float32), dt=CONTROL_DT)

    def step(self):
        """One 50 Hz control step (call with the lock held)."""
        d = self.data
        now = float(d.time)
        if self.odometry is not None:
            self._count_steps()
        if now - self._gaze_t >= 0.1 or now < self._gaze_t:
            self._greet_step(now)
        b = self.behavior
        if self.posture == "sit" and not self.fallen and (b.kind not in ("sit", "stand_up", "wave", "raise_hand") if b else self.cmd.any()):
            self.set_posture("standing_up")     # asked to go somewhere: stand up first
        waits = self.posture == "standing_up" and b is not None and b.kind != "stand_up"
        if b is not None and not self.fallen and not waits:
            if b.t0 is None:
                b.t0 = now
            if now - b.t0 > b.timeout:
                if b.kind in ("command", "look_around"):
                    b.finish("done", "duration elapsed" if b.kind == "command" else
                             f"looked around; seen: {', '.join(self.memory.objects) or 'nothing'}")
                else:
                    b.finish("failed", "timed out")
            else:
                try:
                    c = b.command(self)
                except Exception as e:  # noqa: BLE001 - e.g. its object was removed; the simulation must go on
                    b.finish("failed", str(e).strip("'\""))
                if b.status == "running":
                    lim = self.policy_limits()
                    v = math.hypot(c[0], c[1])
                    if b.kind not in ("command", "look_around"):
                        if 0 < v < MIN_SPEED:
                            c = np.array([c[0] * MIN_SPEED / v, c[1] * MIN_SPEED / v, c[2]])
                        elif v == 0 and 0 < abs(c[2]) < MIN_TURN:
                            c = np.array([0, 0, math.copysign(MIN_TURN, c[2])])
                    self.cmd = np.array([np.clip(c[0], *lim["vx"]), np.clip(c[1], *lim["vy"]),
                                         np.clip(c[2], *lim["wz"])], np.float32)
            if b.status != "running":
                self._end_behavior()

        if self._mimic_until is not None and (now > self._mimic_until or now < self._mimic_until - 120):
            self.set_mimic(False)
        if self.mimic_on and self.posture == "stand":
            self.cmd[:] = 0                    # copying a person: feet stay put
        self._mind_edges(now)
        walker = self._pick_walker()
        if self.fallen:
            target = self._getup_step(now)
        elif self.posture != "stand":
            down = self.posture == "sit"
            if self._sits_itself():
                act = self.policy.act(self._signals(), np.zeros(3, np.float32), sit=down)
            else:                              # the separate crouch-sit policy
                p = self._crouch_policy()
                vx = 0.0 if p.sit_obs is not None else float(down)      # before issue #7 its vx was its sit flag
                act = p.act(self._signals(), np.array([vx, 0, 0], np.float32), sit=down)
            target = self._apply_upper(self.default_policy + act, now)
            target = target[self.policy_index_of_actuator]
            if self.posture == "standing_up" and now - self.posture_t > 1.0 and self._upright():
                self.set_posture("stand")
        else:
            b = self.behavior
            act = b.act(self, self._signals()) if isinstance(b, (KickBall, ChaseBall)) else None
            if act is None:
                act = walker.act(self._signals(), self._hold_heading(now))
            target = self._apply_upper(self.default_policy + act, now)
            target = target[self.policy_index_of_actuator]
        self.delay.command = np.array(target, dtype=float)
        if now < self.push_until:          # API / GUI push (leave xfrc alone otherwise: viewers perturb with it)
            d.xfrc_applied[self.trunk, :3] = self.push_force
            self._pushing = True
        elif getattr(self, "_pushing", False):
            d.xfrc_applied[self.trunk, :3] = 0
            self._pushing = False
        for _ in range(DECIMATION * self.substeps):
            self.delay.apply(self.bam)
            self.bam.update()
            mujoco.mj_step(self.model, d)

        R = d.xmat[self.trunk].reshape(3, 3)
        down = R[2, 2] < 0.5 or self.trunk_z() < 0.06
        # sitting on the rump is stable but the walker cannot leave it: 1 s there counts as down
        low = self.trunk_z() < 0.075 and "rump" not in self.policy.name
        self._low_since = (getattr(self, "_low_since", None) or float(d.time)) if low else None
        down = down or (low and d.time - self._low_since > 1.0)
        if down and not self.fallen:
            self.fallen, self.fallen_since = True, float(d.time)
            self.posture = "stand"
            drive = self.cmd.copy() if self.cmd_source == "gui" else None
            self.cmd[:] = 0
            self.log("robot fell over")
            b, now = self.behavior, float(d.time)
            if b is not None:
                endless = isinstance(b, PushObject) and b.endless
                b.falls = [t for t in b.falls if now - t < FALLS_WINDOW_S] + [now]
                if not (b.dont_stop or self.dont_stop or endless) or not self.auto_getup or b.kind in ("sit", "stand_up"):
                    b.finish("failed", "robot fell")
                elif len(b.falls) >= FALLS_MAX:
                    b.finish("failed", f"fell {FALLS_MAX} times within {FALLS_WINDOW_S:.0f} s")
                if b.status == "running":
                    b.interrupted()
                    self.log(f"behaviour #{b.id} {b.kind}: will carry on once up")
                else:
                    self._end_behavior()
            elif drive is not None and self.dont_stop and self.auto_getup:
                self._drive_on = drive
        if self.fallen and self.behavior is not None and getattr(self, "_getup_gave_up", False):
            self.behavior.finish("failed", "robot fell and could not get up")
            self._end_behavior()
        if self.fallen and self.auto_reset and self.getup is None and d.time - self.fallen_since > 2.0 \
                and (not self.auto_getup or getattr(self, "_getup_gave_up", False)):
            self.reset_robot()

    # -- getting up ----------------------------------------------------------------------------
    def _crouched(self) -> bool:
        R = self.data.xmat[self.trunk].reshape(3, 3)
        return R[2, 2] > math.cos(math.radians(25)) and self.trunk_z() > 0.075   # crouch_sit 93.5 mm

    def _sits_itself(self) -> bool:
        """The current walker is a combined walk-and-sit policy: one network, no handover."""
        return getattr(self.policy, "sit_obs", None) is not None

    def _gets_up_itself(self) -> bool:
        """The current policy also learnt the get-up: no separate get-up policy needed."""
        return getattr(self.policy, "getup_obs", None) is not None or self._unasked()

    def _unasked(self) -> bool:
        """It gets up from the tilt alone: keep running it through a fall."""
        return getattr(self.policy, "gets_up_unasked", False)

    def _crouch_policy(self):
        """The crouch-sit policy (stands up from crouch on a zero command), loaded on first use."""
        if not hasattr(self, "_crouch_pol"):
            names = [n for n in self.registry.names() if "sitcrouch" in n]
            names.sort(key=lambda n: (n != "v15-sitcrouch", n))
            try:
                self._crouch_pol = self.registry.get(names[0]) if names else None
            except Exception as e:  # noqa: BLE001
                self.log(f"get-up: cannot load the crouch-sit policy: {e}")
                self._crouch_pol = None
        return self._crouch_pol

    def kick_policy(self):
        if KICK_POLICY not in self.registry.names():
            raise RuntimeError(f"no kick policy ({KICK_POLICY}) on this machine")
        if not hasattr(self, "_kick_pol"):
            self._kick_pol = self.registry.get(KICK_POLICY)
        return self._kick_pol

    def _upright(self) -> bool:
        R = self.data.xmat[self.trunk].reshape(3, 3)
        return R[2, 2] > math.cos(math.radians(25)) and self.trunk_z() > 0.9 * self.stand_qpos[2]

    def _getup_step(self, now: float) -> np.ndarray:
        """Joint targets (actuator order) while fallen: hold STAND until settled, then play get-up routines."""
        home = self.default_policy
        g = self.getup
        if self._unasked() and self.auto_getup and not getattr(self, "_getup_gave_up", False):
            return self._getup_unasked_step(now)
        if g is None:
            if not self.auto_getup or getattr(self, "_getup_gave_up", False) or now - self.fallen_since < 1.0:
                return self.default.copy()
            if self.getup_policy is not None or self._gets_up_itself():
                return self._getup_policy_step(now)
            R = self.data.xmat[self.trunk].reshape(3, 3)
            pose = GetUpRoutines.classify(R, self.trunk_z(), float(self.stand_qpos[2]))
            if pose == "upright":
                self._recovered("it was not really down")
                return self.default.copy()
            if pose not in self.getup_routines.knots:
                self.log(f"get-up: no routine for {pose}; waiting for reset")
                self._getup_gave_up = True
                return self.default.copy()
            start = (self.data.qpos[self.qadr]).astype(np.float32)
            self.getup = g = {"pose": pose, "t0": now, "start": start, "attempt": getattr(self, "_getup_attempt", 0) + 1}
            self._getup_attempt = g["attempt"]
            self.log(f"get-up: lying {pose.replace('_', ' ')}, attempt {g['attempt']}")
        if g.get("phase") == "policy":
            return self._getup_policy_step(now)
        if g.get("phase") == "handover":   # crouch-sit policy, command 0 = stand up
            if self._upright():
                self.policy = g["prev_policy"]
                self.getup = None
                self._recovered(f"got up from {g['pose'].replace('_', ' ')} (via crouch, then the crouch-sit policy)")
                return self.default.copy()
            if now - g["t1"] > 4.0:
                self.policy = g["prev_policy"]
                self.policy.reset()
                g["phase"] = None
                tgt = None
            else:
                return (home + self.policy.act(self._signals(), np.zeros(3, np.float32)))[self.policy_index_of_actuator]
        else:
            tgt = self.getup_routines.target(g["pose"], now - g["t0"], home, g["start"])
        if tgt is None and g.get("phase") is None and g["pose"] in self.getup_routines.goal_pose \
                and self._crouched() and self._crouch_policy() is not None:
            g.update(phase="handover", t1=now, prev_policy=self.policy)
            self.policy = self._crouch_policy()
            self.policy.reset()
            self.log("get-up: crouched; crouch-sit policy standing up")
            return (home + self.policy.act(self._signals(), np.zeros(3, np.float32)))[self.policy_index_of_actuator]
        if tgt is None:
            self.getup = None
            if self._upright():
                self._recovered(f"got up from {g['pose'].replace('_', ' ')}")
            elif g["attempt"] >= GETUP_ATTEMPTS:
                self._getup_gave_up = True
                self.log(f"get-up: failed {g['attempt']} times" + ("; resetting" if self.auto_reset else "; call reset"))
            else:
                self.fallen_since = now   # settle again, re-classify, retry
            return self.default.copy()
        return tgt[self.policy_index_of_actuator]

    def _getup_unasked_step(self, now: float) -> np.ndarray:
        """The walking network itself, never reset, until upright for 0.3 s."""
        g = self.getup
        if g is None:
            R = self.data.xmat[self.trunk].reshape(3, 3)
            pose = GetUpRoutines.classify(R, self.trunk_z(), float(self.stand_qpos[2]))
            self.getup = g = {"pose": pose, "t0": now, "phase": "policy", "attempt": 1, "up": None}
        g["up"] = (g["up"] if g["up"] is not None else now) if self._upright() else None
        if g["up"] is not None and now - g["up"] > 0.3:
            self._recovered(f"up from {g['pose'].replace('_', ' ')} in {g['up'] - g['t0']:.1f} s")
        elif g["up"] is None and now - g["t0"] > GETUP_POLICY_S * GETUP_POLICY_ATTEMPTS:
            self.getup, self._getup_gave_up = None, True
            self.log("get-up: failed" + ("; resetting" if self.auto_reset else "; call reset"))
            return self.default.copy()
        act = self.policy.act(self._signals(), np.zeros(3, np.float32))
        return (self.default_policy + act)[self.policy_index_of_actuator]

    def _getup_policy_step(self, now: float) -> np.ndarray:
        """Closed-loop get-up with the trained policy until upright for 0.6 s; a try that fails is settled and retried."""
        g = self.getup
        if g is None:
            R = self.data.xmat[self.trunk].reshape(3, 3)
            pose = GetUpRoutines.classify(R, self.trunk_z(), float(self.stand_qpos[2]))
            self._getup_attempt = getattr(self, "_getup_attempt", 0) + 1
            self.getup = g = {"pose": pose, "t0": now, "phase": "policy", "attempt": self._getup_attempt, "up": None}
            (self.policy if self._gets_up_itself() else self.getup_policy).reset()
            self.log(f"get-up: {pose.replace('_', ' ')}, try {g['attempt']}")
        g["up"] = (g["up"] if g["up"] is not None else now) if self._upright() else None
        if g["up"] is not None and now - g["up"] > 0.6:
            self._recovered(f"up from {g['pose'].replace('_', ' ')} in {g['up'] - g['t0']:.1f} s (try {g['attempt']})")
            return self.default.copy()
        if now - g["t0"] > GETUP_POLICY_S and g["up"] is None:
            self.getup = None
            if g["attempt"] >= GETUP_POLICY_ATTEMPTS:
                self._getup_gave_up = True
                self.log(f"get-up: failed {g['attempt']} times" + ("; resetting" if self.auto_reset else "; call reset"))
            else:
                self.fallen_since = now   # relax toward STAND for 1 s, then try again
            return self.default.copy()
        zero = np.zeros(3, np.float32)
        act = (self.policy.act(self._signals(), zero, getup=True) if self._gets_up_itself()
               else self.getup_policy.act(self._signals(), zero))
        target = self.default_policy + act
        return target[self.policy_index_of_actuator]

    def lay_down(self, pose: str = "face_down") -> dict:
        """Put the robot down where it is, at rest, in one of LAY_DOWN (to try the get-up)."""
        if pose not in LAY_DOWN:
            raise KeyError(f"unknown pose {pose!r}; use {list(LAY_DOWN)}")
        (roll, pitch), z, legs, tail = LAY_DOWN[pose]
        with self.lock:
            self.reset_robot()
            d, m = self.data, self.model
            yaw = self.robot_xy_yaw()[2]
            cr, sr, cp, sp, cy, sy = (f(x / 2) for x in (roll, pitch, yaw) for f in (math.cos, math.sin))
            d.qpos[2] = z
            d.qpos[3:7] = [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                           cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]
            q = self.default_policy.copy()
            if legs is not None:
                q[:10] = legs
            d.qpos[self.qadr] = q
            for i in range(m.njnt):
                if (m.joint(i).name or "").startswith("passive_tail"):
                    d.qpos[m.jnt_qposadr[i]] = tail if m.joint(i).name.endswith("_pitch") else 0.0
            mujoco.mj_forward(m, d)
            self.bam.reset(d.qpos)
            self.delay.reset(q[self.policy_index_of_actuator])
            self.fallen, self.fallen_since = True, float(d.time)
            self.posture = "stand"
            self.log(f"laid down: {pose.replace('_', ' ')}")
            return {"pose": pose, "auto_getup": self.auto_getup}

    def _recovered(self, why: str):
        b, drive, self._drive_on = self.behavior, self._drive_on, None
        if b is not None and b.t0 is not None and b.falls:
            b.t0 += float(self.data.time) - b.falls[-1]      # time on the floor does not count
        self.fallen, self.getup = False, None
        self._getup_attempt, self._getup_gave_up = 0, False
        self.policy.reset()
        self.cmd[:] = 0 if drive is None else drive
        self.log(f"get-up: {why}; walking policy back in control")

    def _apply_upper(self, target: np.ndarray, now: float) -> np.ndarray:
        """Blend the head/arm joints toward the override (slew 4 rad/s), and back to the policy after it ends."""
        idx = list(self.upper_idx.values())
        b = self.behavior
        wanted = dict(PUSH_ARMS) if isinstance(b, PushObject) and b.phase == "push" and b.half >= 0.05 else {}
        if isinstance(b, Wave):
            wanted = b.pose(now)
        if isinstance(b, Greeter) and not self.fallen and self.posture == "stand":
            wanted = b.pose(now)
        if isinstance(b, Find) or (isinstance(b, WalkTo) and b.avoid):
            wanted["head_pitch"] = LOOK_DOWN     # nearer floor and lower things come into the distance sensor's view
        if self.upper_goal and (self.upper_expires <= 0 or time.time() < self.upper_expires):
            wanted.update(self.upper_goal)      # a gesture / mimic asked for from outside wins
        if self.ledge_guard and not self.fallen:        # nothing may turn its eyes off the floor while it walks
            if self.guard.careful and self.cmd.any():
                wanted["head_pitch"] = LOOK_DOWN
            elif self.cmd[:2].any() and "head_pitch" in wanted:
                wanted["head_pitch"] = max(wanted["head_pitch"], 0.0)
        if not self.cmd.any():
            self._go_t = None
        elif self._go_t is None:
            self._go_t = now
        self._yaw_wanted = wanted.get("neck_yaw", 0.0)
        self._arm_wanted = wanted.get("right_shoulder_pitch", 0.0) - wanted.get("left_shoulder_pitch", 0.0)
        side = -1.0 if getattr(self._driving, "mirrored", False) else 1.0
        if self._go_t is not None and side * self._yaw_wanted < -0.1:
            # the walker does not start with its head more than 10 deg to its right, and stops beyond about 20
            # (_pick_side avoids this by mirroring it, unless a sidestep needs the other side)
            wanted["neck_yaw"] = side * max(side * self._yaw_wanted, HEAD_RIGHT_MAX) if now - self._go_t > HEAD_START_S else 0.0
        active = bool(wanted)
        joints = self.spec.joint_names
        arm_goal = np.array([wanted[n] - self.default_policy[joints.index(n)] if n in wanted else 0.0 for n in ARM_JOINTS], np.float32)
        for p in {id(x): x for x in (self.policy, self._driving)}.values():
            if getattr(p, "arm_inputs", False):
                p.arm_goal = arm_goal
        if not active and self.upper_now is None:
            return target
        goal = target[idx].copy()
        if active:
            for n, v in wanted.items():
                goal[list(self.upper_idx).index(n)] = v
        cur = goal.copy() if self.upper_now is None else self.upper_now
        step = 4.0 * CONTROL_DT
        cur = cur + np.clip(goal - cur, -step, step)
        if not active and np.abs(cur - target[idx]).max() < 1e-3:
            self.upper_now = None
            return target
        self.upper_now = cur
        out = target.copy()
        out[idx] = cur
        return out

    def set_upper_pose(self, pose: dict | None, hold: bool = False) -> dict:
        """pose: {joint: angle_rad} for any of UPPER_JOINTS (absolute joint angles, clipped to the joint range);
        None / {} releases them back to the policy. hold=False: expires 1 s after the last call (streaming)."""
        with self.lock:
            if not pose:
                self.upper_goal = {}
                return {"upper_body": "policy"}
            bad = [n for n in pose if n not in self.upper_idx]
            if bad:
                raise KeyError(f"unknown joint(s) {bad}; use {list(self.upper_idx)}")
            self.upper_goal = {**self.upper_goal, **{n: float(np.clip(v, *self.upper_range[n])) for n, v in pose.items()}}
            self.upper_expires = 0.0 if hold else time.time() + 1.0
            return {"upper_body": {n: round(v, 3) for n, v in self.upper_goal.items()}, "hold": hold}

    def set_posture(self, posture: str):
        """Sit down / stand up: a combined policy does it itself, otherwise the crouch-sit policy takes over (lock held)."""
        if posture == self.posture:
            return
        if self._sits_itself():
            pass
        elif self._crouch_policy() is None:
            raise RuntimeError("no sit policy (v15-sitcrouch) on this machine")
        elif "stand" in (posture, self.posture):     # the other network takes over: it starts without memory
            (self.policy if posture == "stand" else self._crouch_policy()).reset()
        self.posture, self.posture_t = posture, float(self.data.time)
        if posture == "sit":
            self.cmd[:] = 0

    def wave(self, arm: str = "right") -> dict:
        return self._start(Wave(arm))

    def raise_hand(self, arm: str = "right") -> dict:
        return self._start(RaiseHand(arm))

    # -- somebody is looking ---------------------------------------------------------------------
    def person_looking(self) -> bool:
        """Is the person looking at the robot's face? From a camera (playground/mimic.py reports it) when one is running,
        else from the viewer: robot near the middle of the screen, seen from its front, less than 2 m away."""
        if time.time() - self.gaze[1] < 1.5:
            return self.gaze[0]
        if self.camera["source"] == "default":
            return False
        c = self.camera_info()
        s = c["robot_on_screen"]
        return bool(s and abs(s["x"]) < 0.4 and abs(s["y"]) < 0.4 and c["distance_to_robot_m"] < 2.0
                    and abs(c["camera_relative_to_robot"]["bearing_deg"]) < 50)

    def _greet_step(self, now: float):
        """Wave at someone who has been looking for a few seconds; once per look, and not again for a while."""
        looking = self.person_looking()
        if self.free_play and self.people and not 0 <= now - self._people_t < 0.5:
            self._people_t = now
            if see_people(self, self._see_rng):
                self._person_seen_t = now
        dt, self._gaze_t = now - self._gaze_t, now
        self.looked_s = self.looked_s + dt if looking else 0.0
        self._away_s = 0.0 if looking else self._away_s + dt
        self._greeted &= self._away_s < GREET_AWAY_S
        if (self.greet and not self._greeted and self.looked_s > GREET_LOOK_S and now - self._greet_t > GREET_EVERY_S
                and self.behavior is None and not self.fallen and not self.cmd.any()):
            self._greeted, self._greet_t = True, now
            self.log("someone is looking at me: waving")
            self._start(Wave())

    def sit(self) -> dict:
        return self._start(Posture(True))

    def stand_up(self) -> dict:
        return self._start(Posture(False))

    def get_up(self) -> dict:
        """Start (or restart) getting up now, whatever auto_getup says."""
        with self.lock:
            if not self.fallen:
                return {"status": "not fallen"}
            self._getup_attempt, self._getup_gave_up, self.getup = 0, False, None
            self.fallen_since = float(self.data.time) - 1.0
            prev, self.auto_getup = self.auto_getup, True
            target = self._getup_step(float(self.data.time))
            self.auto_getup = prev if self.getup is None else True
            return {"status": "getting up" if self.getup else "no routine", "pose": (self.getup or {}).get("pose")}

    def _end_behavior(self):
        b = self.behavior
        self.last_behavior, self.behavior = b, None
        self.cmd[:] = 0
        self.log(f"behaviour #{b.id} {b.kind}: {b.status} {b.message}".strip())

    def run(self, stop: threading.Event):
        """Real-time loop (scaled by self.speed)."""
        nxt = time.perf_counter()
        while not stop.is_set():
            if not self.paused:
                with self.lock:
                    self.step()
            nxt += CONTROL_DT / max(self.speed, 1e-3)
            dt = nxt - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
            elif dt < -0.25:
                nxt = time.perf_counter()  # fell behind (e.g. paused in a debugger): don't sprint

    # -- commands (all take the lock) ----------------------------------------------------------
    def _start(self, b: Behavior) -> dict:
        with self.lock:
            if self.fallen:
                raise RuntimeError("the robot has fallen; call reset first")
            if b.kind not in STILL_KINDS and not (b.kind == "command" and not any(b.params[k] for k in ("vx", "vy", "wz"))):
                self._no_walking_while_copying(b.kind.replace("_", " "))
            if self.behavior is not None:
                self.behavior.finish("cancelled", f"replaced by #{b.id}")
                self._end_behavior()
            self.behavior = b
            self.cmd_source = "behaviour"
            self.log(f"behaviour #{b.id} {b.kind} started {b.params}")
            return b.info(float(self.data.time))

    def set_command(self, vx, vy, wz, duration=None, source="api") -> dict:
        lim = self.policy_limits()
        cmd = [float(np.clip(vx, *lim["vx"])), float(np.clip(vy, *lim["vy"])), float(np.clip(wz, *lim["wz"]))]
        if duration is None and source == "gui":  # GUI sliders: plain velocity, no behaviour bookkeeping
            if self.mimic_on:
                return {"command": [0.0, 0.0, 0.0], "note": "copying the person: it stands still"}
            with self.lock:
                if self.behavior is not None:
                    self.behavior.finish("cancelled", "manual drive")
                    self._end_behavior()
                self.cmd[:] = cmd
                self.cmd_source = "gui"
            return {"command": cmd}
        b = TimedCommand(cmd, duration)
        out = self._start(b)
        self.cmd_source = source
        return out

    def hear(self, text: str, source: str = "") -> dict:
        """Something a human said or typed: queued for the agent. "Stop ..." acts at once, without waiting for it."""
        text = text.strip()[:300]
        self.log(f'human{" (voice)" if source == "voice" else ""}: "{text}"')
        if STOP_RE.match(text) and not re.search(r"\b(copy|mimic|imitat|mirror)", text, re.I):
            self.inbox.clear()
            self.stop()
        self.inbox.append(text)
        return {"queued": True}

    def stop(self) -> dict:
        self.stops += 1
        self.free_play = False
        if self._mimic_until is not None:
            self.set_mimic(False)
        with self.lock:
            if self.behavior is not None:
                self.behavior.finish("cancelled", "stop")
                self._end_behavior()
            self.cmd[:] = 0
            self._drive_on = None
            self.cmd_source = "stop"
        return {"stopped": True}

    def walk_to(self, x, y, heading_deg=None, frame="world", tolerance=0.05, speed=0.2, avoid=True, steer=None) -> dict:
        """avoid: go around what is in the way (else in a straight line, whatever stands there)."""
        with self.lock:
            rx, ry, yaw = self.robot_xy_yaw()
            if frame == "robot":   # x = forward, y = left of the robot's current pose
                c, s = math.cos(yaw), math.sin(yaw)
                x, y = rx + c * x - s * y, ry + s * x + c * y
                if heading_deg is not None:
                    heading_deg = math.degrees(yaw) + heading_deg
            dist = math.hypot(x - rx, y - ry)
        h = None if heading_deg is None else math.radians(heading_deg)
        params = {"x": round(x, 3), "y": round(y, 3), "heading_deg": heading_deg}
        return self._start(WalkTo("walk_to", params, lambda: (x, y), h, tolerance, speed,
                                  timeout=(30.0 if avoid else 15.0) + dist / 0.05, avoid=avoid, steer=steer))

    def approach(self, oid, standoff=0.12, speed=0.2, avoid=True) -> WalkTo:
        """The walk up to an object, ending `standoff` m short of it and facing it."""
        self.object_xy(oid)   # raises if unknown / not seen
        kind = self.memory.objects[oid]["kind"] if self.perception_mode == "eye" else self._slot(oid)["kind"]
        half = OBJECT_KINDS[kind]["half"]
        back = standoff + half

        def target():  # a point `standoff` short of the object's centre, on the robot-object line
            ox, oy = self.object_xy(oid)
            rx, ry, _ = self.robot_xy_yaw()
            dx, dy = ox - rx, oy - ry
            n = math.hypot(dx, dy) or 1.0
            return (ox - dx / n * back, oy - dy / n * back) if n > back else (rx, ry)

        def face():  # end facing the object
            ox, oy = self.object_xy(oid)
            rx, ry, _ = self.robot_xy_yaw()
            return math.atan2(oy - ry, ox - rx)

        dist = math.hypot(*(self.object_xy(oid) - np.array(self.robot_xy_yaw()[:2])))
        return WalkTo("go_to_object", {"object": oid, "standoff_m": standoff}, target, face, 0.04, speed,
                      timeout=(30.0 if avoid else 15.0) + dist / 0.05, avoid=avoid, goal=lambda: (*self.object_xy(oid), back, half, oid))

    def go_to_object(self, oid, standoff=0.12, speed=0.2, avoid=True) -> dict:
        with self.lock:
            b = self.approach(oid, standoff, speed, avoid)
        return self._start(b)

    def find(self, what=None, kind=None, color=None, approach=True, radius=3.0, standoff=0.12) -> dict:
        """Search for an object by id ("ball_red") or by kind and / or colour, and walk up to it."""
        if what in OBJECT_KINDS:
            what, kind = None, what
        elif what in dict(COLORS):
            what, color = None, what
        if what:
            kind, _, color = what.rpartition("_")
        if (kind and kind not in OBJECT_KINDS) or (color and color not in dict(COLORS)) or not (kind or color):
            raise KeyError(f"cannot look for {what or kind or color!r}; kinds: {', '.join(OBJECT_KINDS)}; colours: {', '.join(dict(COLORS))}")
        with self.lock:
            b = Find(self, {"kind": kind, "color": color}, approach, float(np.clip(radius, 0.5, 6.0)), standoff)
        return self._start(b)

    def place_walls(self, walls: list[dict]) -> dict:
        """Put out walls (40 cm high), replacing those there: [{"x", "y", "yaw_deg", "length"}], centre and direction; [] = none."""
        if len(walls) > WALLS:
            raise ValueError(f"at most {WALLS} walls")
        new = [(float(w["x"]), float(w["y"]), math.radians(float(w.get("yaw_deg", 0.0))), float(np.clip(w.get("length", 1.0), 0.05, 8.0)))
               for w in walls]
        with self.lock:
            m, d = self.model, self.data
            for i in range(WALLS):
                g, k = m.geom(f"wall{i}").id, m.body_mocapid[m.body(f"wall{i}").id]
                x, y, a, n = new[i] if i < len(new) else (-40.0 - i, 20.0, 0.0, 1.0)
                m.geom_size[g][0], m.geom_rbound[g] = n / 2, math.hypot(n / 2, WALL_THICK / 2, WALL_H / 2)
                d.mocap_pos[k] = [x, y, 0.0 if i < len(new) else -2.0]
                d.mocap_quat[k] = [math.cos(a / 2), 0, 0, math.sin(a / 2)]
            self.walls = new
            self.map.clear()
            mujoco.mj_forward(m, d)
            return {"walls": self.walls_info()}

    def walls_info(self) -> list[dict]:
        return [{"x": round(x, 2), "y": round(y, 2), "yaw_deg": round(math.degrees(a), 1), "length": n} for x, y, a, n in self.walls]

    def push_object(self, oid, distance=0.2, direction_deg=None, frame="robot", to=None, speed=0.2) -> dict:
        """Push `oid` `distance` m. Direction: `to` = [x, y] world goal (distance = how far the object is from it),
        else direction_deg (frame robot: relative to the robot's heading; world: absolute), else straight away
        from the robot (along the robot -> object line). distance = None: keep pushing until stop()."""
        with self.lock:
            o = self.object_xy(oid)
            kind = (self.memory.objects[oid]["kind"] if self.perception_mode == "eye" else self._slot(oid)["kind"])
            rx, ry, yaw = self.robot_xy_yaw()
            if to is not None:
                dx, dy = float(to[0]) - o[0], float(to[1]) - o[1]
                direction, distance = math.atan2(dy, dx), math.hypot(dx, dy)
            elif direction_deg is not None:
                direction = math.radians(direction_deg) + (yaw if frame == "robot" else 0.0)
            else:
                direction = math.atan2(o[1] - ry, o[0] - rx)
            if OBJECT_KINDS[kind]["type"] == "sphere":
                speed = min(speed, 0.12)   # a ball rolls away from a fast push and leaves the line
            b = PushObject(self, oid, None if distance is None else float(distance), wrap(direction), speed=speed)
        return self._start(b)

    def kick(self, oid=None, direction_deg=None, frame="robot", to=None, foot=None) -> dict:
        """Kick a ball (the nearest one if oid is None) straight away from the robot, or in a direction / toward `to`."""
        if foot not in (None, "left", "right"):
            raise KeyError(f"unknown foot {foot!r}; use left or right")
        with self.lock:
            self.kick_policy()
            rx, ry, yaw = self.robot_xy_yaw()
            kinds = ({k: v["kind"] for k, v in self.memory.objects.items()} if self.perception_mode == "eye"
                     else {k: v["kind"] for k, v in self.active.items()})
            if oid is None:
                balls = [k for k, v in kinds.items() if v == "ball"]
                if not balls:
                    raise KeyError("no ball to kick")
                oid = min(balls, key=lambda k: math.hypot(*(self.object_xy(k) - np.array([rx, ry]))))
            o = self.object_xy(oid)
            if kinds[oid] != "ball":
                raise KeyError(f"{oid} is not a ball; push it instead")
            if to is not None:
                direction = math.atan2(float(to[1]) - o[1], float(to[0]) - o[0])
            elif direction_deg is not None:
                direction = math.radians(direction_deg) + (yaw if frame == "robot" else 0.0)
            else:
                direction = math.atan2(o[1] - ry, o[0] - rx)
            return self._start(KickBall(self, oid, wrap(direction), foot))

    def place_steps(self, x=None, y=None, yaw_deg=None, remove=False) -> dict:
        """Put the steps out (default: ahead of the robot, across its path), move them, or take them away."""
        with self.lock:
            if remove:
                self.steps = None
                self.data.mocap_pos[self.steps_mocap] = PUSHER_PARK
                self.log("steps removed")
                return {"steps": None}
            if self.step_height() > 0:
                raise RuntimeError("the robot is standing on the steps")
            rx, ry, ryaw = self.robot_xy_yaw()
            yaw = ryaw if yaw_deg is None else math.radians(yaw_deg)
            if x is None or y is None:
                d = STEPS_HALF + 0.4
                x, y = rx + d * math.cos(ryaw), ry + d * math.sin(ryaw)
            old, self.steps = self.steps, (float(x), float(y), wrap(yaw))
            lx, ly, _ = self.in_steps_frame()
            if abs(lx) < STEPS_HALF + 0.12 and abs(ly) < STEP_WIDTH / 2 + 0.12:
                self.steps = old
                raise RuntimeError("the robot is in the way")
            self.data.mocap_pos[self.steps_mocap] = [x, y, TABLE_H if self.on_table(x, y) else 0.0]
            self.data.mocap_quat[self.steps_mocap] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            mujoco.mj_forward(self.model, self.data)
            self.log(f"steps at ({x:+.2f}, {y:+.2f})")
            return {"steps": self.steps_info()}

    def steps_info(self) -> dict | None:
        if self.steps is None:
            return None
        x, y, yaw = self.steps
        lx, ly, _ = self.in_steps_frame()
        edge = math.hypot(max(abs(lx) - STEPS_HALF, 0.0), max(abs(ly) - STEP_WIDTH / 2, 0.0))
        return {"position": [round(x, 3), round(y, 3)], "yaw_deg": round(math.degrees(yaw), 1),
                "size": f"{STEP_N} steps of {STEP_H * 1000:.0f} mm up to a platform, {STEP_N} down the other side",
                "relative_to_robot": self._rel((x, y)), "distance_to_edge_m": round(edge, 2), "robot_on_them": self.step_height() > 0}

    def climb(self) -> dict:
        """Walk onto the platform of the steps; from the platform: down the far side."""
        with self.lock:
            self.stairs_policy()
            if self.steps is None:
                raise KeyError("no steps here (place them first)")
            return self._start(Climb(self))

    def set_stairs_mode(self, on: bool) -> dict:
        if on:
            self.stairs_policy()
        self.stairs_mode = bool(on)
        return {"stairs_mode": self.stairs_mode}

    def chase_ball(self, kicks: int | None = None) -> dict:
        """Look for a ball, kick it, look for it again ... until stopped, out of sight, or `kicks` times."""
        self.kick_policy()
        return self._start(ChaseBall(kicks))

    def look(self, yaw_deg=0.0, pitch_deg=0.0, seconds=5.0) -> dict:
        """Point the head (+ = left, + = down) for a while, standing or walking; then the policy has it back."""
        want = {"neck_yaw": math.radians(float(yaw_deg)), "head_pitch": math.radians(float(pitch_deg))}
        with self.lock:
            self.set_upper_pose(want)
            self.upper_expires = time.time() + max(0.0, float(seconds))
            return {"look": {n: round(math.degrees(self.upper_goal[n]), 1) for n in want}, "seconds": seconds}

    def set_ledge_guard(self, on: bool) -> dict:
        with self.lock:
            self.ledge_guard, self._blocked = bool(on), None
            return {"ledge_guard": self.ledge_guard}

    def look_around(self, turns=1.0) -> dict:
        """Turn in place `turns` full circles at 0.5 rad/s so the head camera sweeps the room."""
        b = TimedCommand([0.0, 0.0, 0.5], duration=2 * math.pi * turns / 0.5)
        b.kind, b.params = "look_around", {"turns": turns}
        return self._start(b)

    def turn_to(self, heading_deg, relative=False) -> dict:
        with self.lock:
            yaw = self.robot_xy_yaw()[2]
        h = yaw + math.radians(heading_deg) if relative else math.radians(heading_deg)
        return self._start(TurnTo(wrap(h), {"heading_deg": round(math.degrees(wrap(h)), 1)}))

    def wait(self, behavior_id: int | None = None, timeout=60.0) -> dict:
        """Block (without the lock) until the given / current behaviour ends; returns its info."""
        t_end = time.time() + timeout
        with self.lock:
            b = self.behavior if behavior_id is None or (self.behavior and self.behavior.id == behavior_id) \
                else self.last_behavior
        if b is None:
            return {"status": "idle"}
        while b.status == "running" and time.time() < t_end:
            time.sleep(0.05)
        return b.info(float(self.data.time))

    def reset_robot(self, x=None, y=None, yaw_deg=None) -> dict:
        with self.lock:
            d = self.data
            if x is None or y is None or yaw_deg is None:
                cx, cy, cyaw = self.robot_xy_yaw() if d.time > 0 else (0.0, 0.0, 0.0)
                x = cx if x is None else x
                y = cy if y is None else y
                yaw = cyaw if yaw_deg is None else math.radians(yaw_deg)
            else:
                yaw = math.radians(yaw_deg)
            q = self.stand_qpos.copy()
            q[0], q[1], q[2] = x, y, q[2] + 0.005
            d.xpos[self.trunk][:2] = x, y
            q[2] += self.table_h * self.on_table(x, y) if self.lab else self.ground()
            q[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            d.qpos[:self.nq_robot] = q
            d.qvel[:self.nv_robot] = 0
            d.xfrc_applied[self.trunk] = 0
            mujoco.mj_forward(self.model, d)
            self.bam.reset(d.qpos)
            self.delay.reset(self.default)
            self.policy.reset()
            self._driving = self.policy
            self._hold = None
            self.play_home = [x, y]
            self.guard.reset()
            self.map.clear()
            if self.odometry is not None:
                self.odometry.update(now=[x, y, yaw], true=(x, y, yaw))
            self.localizer = None
            self._guard_t, self._blocked, self._step_until, self._step_seen, self._look_t0 = -1.0, None, -1.0, None, -1e9
            if self.behavior is not None:
                self.behavior.finish("cancelled", "robot reset")
                self._end_behavior()
            self.cmd[:] = 0
            self.posture = "stand"
            self.fallen, self.getup = False, None
            self._getup_attempt, self._getup_gave_up = 0, False
            self.log(f"robot reset at ({x:+.2f}, {y:+.2f}), yaw {math.degrees(yaw):+.0f} deg")
            return {"position": [x, y], "yaw_deg": math.degrees(yaw)}

    def set_policy(self, name: str) -> dict:
        pol = self.registry.get(name)   # load outside the lock (ONNX session creation)
        with self.lock:
            self.policy = self._driving = pol
            self.posture = "stand"
            self.policy.reset()
            self.log(f"switched policy to {name}")
            return self.policy_info()

    def policy_info(self) -> dict:
        p = self.policy
        if hasattr(p, "info"):
            return p.info()
        return {"name": p.name, "description": getattr(p, "description", ""), "limits": self.policy_limits()}

    def push(self, fx, fy, fz=0.0, duration=0.1, frame="world") -> dict:
        """Apply a force (N) to the trunk for `duration` s. frame='robot': x forward, y left."""
        with self.lock:
            f = np.array([fx, fy, fz], float)
            if frame == "robot":
                yaw = self.robot_xy_yaw()[2]
                c, s = math.cos(yaw), math.sin(yaw)
                f[:2] = [c * fx - s * fy, s * fx + c * fy]
            self.push_force, self.push_until = f, float(self.data.time) + duration
            self.log(f"push {np.round(f, 1).tolist()} N for {duration:.2f} s")
        return {"force_world_N": f.tolist(), "duration_s": duration}

    # -- pusher sphere -------------------------------------------------------------------------
    def set_pusher(self, pos=None, enabled=None) -> dict:
        with self.lock:
            if enabled is not None:
                self.pusher_enabled = bool(enabled)
                if not enabled:
                    self.data.mocap_pos[self.pusher_mocap] = PUSHER_PARK
            if pos is not None:
                self.pusher_enabled = True
                p = np.array(pos, float)
                p[2] = max(p[2], PUSHER_RADIUS)
                self.data.mocap_pos[self.pusher_mocap] = p
            return {"enabled": self.pusher_enabled, "position": self.data.mocap_pos[self.pusher_mocap].tolist()}

    # -- objects -------------------------------------------------------------------------------
    def object_xy(self, oid: str) -> np.ndarray:
        """Where the robot believes `oid` is: simulator truth, or (eye mode) the perception memory. In eye mode
        an object being pushed is often below the camera's view: while it was last seen in contact range,
        assume it travels with the robot's front."""
        if self.perception_mode != "eye":
            return self.data.xpos[self._slot(oid)["body"]][:2].copy()
        o = self.memory.objects.get(oid)
        if o is None:
            raise KeyError(f"I have not seen {oid!r}; seen: {', '.join(self.memory.objects) or 'nothing yet'} "
                           f"(look around first)")
        p = np.array(o["position"][:2])
        b = self.behavior
        if isinstance(b, PushObject) and b.phase == "push" and float(self.data.time) - o["last_seen_s"] > 0.3:
            x, y, yaw = self.robot_xy_yaw()
            f = np.array([math.cos(yaw), math.sin(yaw)])
            p = np.array([x, y]) + (PushObject.CONTACT + b.half + 0.01) * f
            if b.sight is not None and float(self.data.time) - b.sight[0] < 1.0:   # part of it is in view: which side?
                left = np.array([-f[1], f[0]])
                p = p + left * float(np.clip((b.sight[1] - np.array([x, y])) @ left, -0.2, 0.2))
            o["position"][:2] = [float(p[0]), float(p[1])]
        return p

    def _slot(self, oid: str) -> dict:
        if oid not in self.active:
            raise KeyError(f"no spawned object {oid!r}; spawned: {', '.join(self.active) or 'none'}")
        return self.active[oid]

    def spawn(self, kind="cube", x=None, y=None, z=None, frame="world", color=None) -> dict:
        if kind not in OBJECT_KINDS:
            raise KeyError(f"unknown kind {kind!r}; kinds: {', '.join(OBJECT_KINDS)}")
        with self.lock:
            free = [s for s in self.slots.values() if s["kind"] == kind and s["id"] not in self.active
                    and (color is None or s["color"] == color)]
            if not free:
                raise RuntimeError(f"no free {color + ' ' if color else ''}{kind} left (remove one first)")
            used = {s["color"] for s in self.active.values()}
            slot = next((s for s in free if s["color"] not in used), free[0])  # prefer an unused colour
            rx, ry, yaw = self.robot_xy_yaw()
            if x is None or y is None:   # default: 25 cm in front of the robot
                frame, x, y = "robot", 0.20 + 1.5 * OBJECT_KINDS[kind]["half"], 0.0
            if frame == "robot":
                c, s = math.cos(yaw), math.sin(yaw)
                x, y = rx + c * x - s * y, ry + s * x + c * y
            half = OBJECT_KINDS[kind]["half"]
            z = self.table_h * self.on_table(x, y) + (half + 0.002 if z is None else max(z, half))
            qa, da = slot["qadr"], slot["dadr"]
            self.data.qpos[qa:qa + 7] = [x, y, z, 1, 0, 0, 0]
            self.data.qvel[da:da + 6] = 0
            mujoco.mj_forward(self.model, self.data)
            self.active[slot["id"]] = slot
            self.log(f"spawned {slot['id']} at ({x:+.2f}, {y:+.2f}, {z:.2f})")
            return self._obj_info(slot)

    def remove(self, oid: str) -> dict:
        with self.lock:
            slot = self._slot(oid)
            qa, da = slot["qadr"], slot["dadr"]
            self.data.qpos[qa:qa + 7] = [*slot["park"], 1, 0, 0, 0]
            self.data.qvel[da:da + 6] = 0
            del self.active[oid]
            self.log(f"removed {oid}")
            return {"removed": oid}

    def clear_objects(self) -> dict:
        ids = list(self.active)
        for oid in ids:
            self.remove(oid)
        return {"removed": ids}

    def move_object(self, oid, x, y, z=None) -> dict:
        with self.lock:
            slot = self._slot(oid)
            half = OBJECT_KINDS[slot["kind"]]["half"]
            qa, da = slot["qadr"], slot["dadr"]
            self.data.qpos[qa:qa + 7] = [x, y, self.table_h * self.on_table(x, y) + half + 0.002 if z is None else z, 1, 0, 0, 0]
            self.data.qvel[da:da + 6] = 0
            return self._obj_info(slot)

    def _rel(self, p) -> dict:
        rx, ry, yaw = self.robot_xy_yaw()
        dx, dy = p[0] - rx, p[1] - ry
        c, s = math.cos(yaw), math.sin(yaw)
        fx, ly = c * dx + s * dy, -s * dx + c * dy
        return {"forward_m": round(float(fx), 3), "left_m": round(float(ly), 3),
                "distance_m": round(float(math.hypot(dx, dy)), 3),
                "bearing_deg": round(math.degrees(math.atan2(ly, fx)), 1)}

    def _objects_info(self) -> list[dict]:
        if self.perception_mode != "eye":
            return [self._obj_info(s) for s in self.active.values()]
        now = float(self.data.time)
        return [{"id": oid, "kind": o["kind"], "color": o["color"], "size": OBJECT_KINDS[o["kind"]]["note"],
                 "position": [round(v, 3) for v in o["position"]], "relative_to_robot": self._rel(o["position"]),
                 "seen_s_ago": round(now - o["last_seen_s"], 1)} for oid, o in self.memory.objects.items()]

    def _obj_info(self, slot) -> dict:
        k = OBJECT_KINDS[slot["kind"]]
        p = self.data.xpos[slot["body"]]
        return {"id": slot["id"], "kind": slot["kind"], "color": slot["color"], "size": k["note"],
                "position": [round(float(v), 3) for v in p], "relative_to_robot": self._rel(p)}

    # -- state for the UI / LLM ----------------------------------------------------------------
    def camera_info(self) -> dict:
        cam = dict(self.camera)
        pos, look = np.array(cam["position"], float), np.array(cam["look_at"], float)
        fwd = look - pos
        fwd /= np.linalg.norm(fwd) or 1.0
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right) or 1.0
        up = np.cross(right, fwd)
        trunk = self.data.xpos[self.trunk]
        v = trunk - pos
        depth = float(v @ fwd)
        tan_v = math.tan(math.radians(cam["fov_deg"]) / 2)
        screen = None
        if depth > 1e-3:   # robot's position on the user's screen: x right, y up, each in [-1, 1]
            sx = float(v @ right) / depth / (tan_v * cam.get("aspect", 4 / 3))
            sy = float(v @ up) / depth / tan_v
            screen = {"x": round(sx, 2), "y": round(sy, 2), "visible": abs(sx) <= 1 and abs(sy) <= 1}
        rel = self._rel(pos)
        return {"position": [round(float(x), 3) for x in pos], "look_at": [round(float(x), 3) for x in look],
                "fov_deg": round(cam["fov_deg"], 1), "source": cam["source"],
                "view_direction": [round(float(x), 3) for x in fwd],
                "screen_right_direction": [round(float(x), 3) for x in right],
                "camera_relative_to_robot": {**rel, "height_m": round(float(pos[2]), 3)},
                "distance_to_robot_m": round(float(np.linalg.norm(v)), 3),
                "robot_on_screen": screen}

    def state(self) -> dict:
        with self.lock:
            d = self.data
            R = d.xmat[self.trunk].reshape(3, 3)
            lin = R.T @ d.qvel[0:3]
            p = d.xpos[self.trunk]
            b = self.behavior or self.last_behavior
            return {
                "time_s": round(float(d.time), 2), "paused": self.paused, "speed": self.speed, "stops": self.stops,
                "robot": {"position": [round(float(v), 3) for v in p],
                          "yaw_deg": round(math.degrees(yaw_of(R)), 1),
                          "velocity": {"forward_mps": round(float(lin[0]), 3), "left_mps": round(float(lin[1]), 3),
                                       "yaw_rate_radps": round(float(d.qvel[5]), 3)},
                          "fallen": self.fallen, "posture": self.posture,
                          "getting_up": {"pose": self.getup["pose"], "attempt": self.getup["attempt"]} if self.getup else
                          {"pose": "settling", "attempt": getattr(self, "_getup_attempt", 0)}
                          if self.fallen and self.auto_getup and self.getup_policy
                          and not getattr(self, "_getup_gave_up", False) else None,
                          "tilt_deg": round(math.degrees(math.acos(np.clip(R[2, 2], -1, 1))), 1),
                          "mass_kg": round(self.robot_mass, 3),
                          "servos": f"{self.servo}, P {self.servo_kp:g}" if self.servo != "xl330" else "all plastic gears" if self.plastic_gears else "metal-gear hips/knees"},
                "command": {"vx": round(float(self.cmd[0]), 3), "vy": round(float(self.cmd[1]), 3),
                            "wz": round(float(self.cmd[2]), 3), "source": self.cmd_source},
                "behaviour": b.info(float(d.time)) if b else None,
                "policy": self.policy_info(), "driving": getattr(self._driving, "name", None),
                "stairs_mode": self.stairs_mode, "steps": self.steps_info(), "table": self.table_info(),
                "people": self.people_info(), "walls": self.walls_info(),
                "nearest_obstacle_m": self.map.ahead(*self.robot_xy_yaw()),
                "ledge_guard": {"on": self.ledge_guard, "edge_seen": self.guard.careful, "holding_back": self._blocked is not None},
                "pusher": {"enabled": self.pusher_enabled,
                           "position": [round(float(v), 3) for v in d.mocap_pos[self.pusher_mocap]]},
                "objects": self._objects_info(),
                "perception": self.perception_mode, "free_play": self.free_play, "play_home": self.play_home,
                "person_looking_s": round(self.looked_s, 1),
                "copying": self.mimic_on, "webcam": time.time() - self.gaze[1] < 3.0,
                "person_seen_s_ago": round(float(d.time) - self._person_seen_t, 1) if 0 <= float(d.time) - self._person_seen_t < 1e6 else None,
                "camera": self.camera_info(),
                "recent_events": [f"t={t}: {e}" for t, e in list(self.events)[-8:]],
            }

    def describe(self) -> dict:
        free = {k: [c for c, _ in COLORS[:v["count"]]] for k, v in OBJECT_KINDS.items()}
        return {
            "robot": f"SoCCat {self.spec.model_version}: ~1 kg, ~25 cm tall cat-shaped biped with 16 XL330 servos (legs, neck, arms). "
                     "It walks with a learned velocity policy; it has no hands, but it can nudge or push light "
                     "objects with its body and feet by walking into them.",
            "frames": "World: metres, x/y on the floor, z up; yaw counter-clockwise from +x. Robot frame: "
                      "forward = heading, left = 90 deg counter-clockwise. The robot starts at the origin facing +x.",
            "walking": "Commands are body-frame velocities: vx forward (m/s), vy left (m/s), wz turn left (rad/s). "
                       "The gait stands still for |v| < ~0.1 m/s. Realistic: forward 0.12-0.25, back 0.1, "
                       "sideways 0.1, turning up to ~0.85 rad/s. Heading drifts ~1 deg/s when walking "
                       "open-loop, so prefer walk_to / go_to_object (closed loop) for reaching places.",
            "objects": {k: v["note"] for k, v in OBJECT_KINDS.items()},
            "object_ids": "<kind>_<color>, e.g. cube_red; available colours per kind: " + str(free),
            "pusher": "A ~6 cm sphere the human drags in the viewer (or you place) that physically pushes things.",
            "camera": "camera = the human's current viewpoint in the viewer. Use it to interpret 'left', 'towards "
                      "me', etc.; get_image(view='user') shows exactly what they see.",
            "falls": "If the robot falls, it tries to get up by itself (get_up restarts that; robot.getting_up "
                     "shows progress) when get-up motions are installed; otherwise, or if that fails, call reset "
                     "(it stands up where it fell).",
            "policies": self.registry.describe(),
        }

    # -- offscreen rendering for the LLM -------------------------------------------------------
    def eye_rgbd(self, width=320, height=240, timeout=10.0) -> dict:
        done, box = threading.Event(), {}
        self._render_q.put(("eye_rgbd", int(width), int(height), box, done))
        if not done.wait(timeout):
            raise TimeoutError("render timed out")
        if "error" in box:
            raise RuntimeError(box["error"])
        return box

    def perceive(self) -> list[dict]:
        """One look through the head camera: detections (world positions), and update the memory."""
        f = self.eye_rgbd()
        f["cam_pos"][2] -= self.ground()              # heights above what it stands on
        cut = []   # blobs cut off by the image edge: no size or label, but they show where a big object is
        by_floor = self.eye_ranging == "floor"
        if by_floor:
            dets = detect_by_floor(f["rgb"], f["cam_pos"], f["cam_mat"], f["fovy"])
        else:
            dets = detect(f["rgb"], f["depth"], f["cam_pos"], f["cam_mat"], f["fovy"], cut)
        b = self.behavior
        if isinstance(b, PushObject):
            mine = [c for c in cut if c["color"] == b.oid.rsplit("_", 1)[-1] and c["range_m"] < 0.35]
            if mine:
                b.sight = (f["t"], np.array(max(mine, key=lambda c: c["pixels"])["position"][:2]))
        H, W = f["depth"].shape
        fl = (H / 2) / math.tan(math.radians(f["fovy"]) / 2)

        def in_view(p):   # would this remembered object be visible now (in frame, in range, not hidden)?
            c = f["cam_mat"].T @ (np.array([p[0], p[1], max(p[2], 0.01)]) - f["cam_pos"])
            if c[2] > -0.05 or -c[2] > 1.2:
                return False
            u, v = W / 2 + fl * c[0] / -c[2], H / 2 - fl * c[1] / -c[2]
            if not (5 <= u < W - 5 and 5 <= v < H - 5):
                return False
            if by_floor:                             # no depth image: hidden if the distance sensor found something before it
                a = f["cam_pos"][:2]
                return not any(np.hypot(*(a + t * (np.array(p[:2]) - a) - q)) < 0.08 for t in np.linspace(0.2, 0.85, 10) for q in solid)
            return f["depth"][int(v), int(u)] > -c[2] - 0.05
        with self.lock:
            solid = self.map.points(least=1) if by_floor else ()
            self.memory.update(dets, f["t"], in_view)
        return dets

    def _perception_worker(self, hz=4.0):
        while True:
            time.sleep(1.0 / hz)
            if self.perception_mode == "eye" and self.auto_perceive and not self.paused:
                try:
                    self.perceive()
                except Exception as e:  # noqa: BLE001
                    self.log(f"perception error: {type(e).__name__}: {e}")
                    time.sleep(2.0)

    def render(self, view="user", width=640, height=480, timeout=10.0) -> bytes:
        done = threading.Event()
        box = {}
        self._render_q.put((view, int(width), int(height), box, done))
        if not done.wait(timeout):
            raise TimeoutError("render timed out")
        if "error" in box:
            raise RuntimeError(box["error"])
        return box["png"]

    def _render_worker(self):
        renderers: dict = {}
        rdata = mujoco.MjData(self.model)
        while True:
            view, w, h, box, done = self._render_q.get()
            try:
                if view == "eye_rgbd":
                    with self.lock:
                        mujoco.mj_copyData(rdata, self.model, self.data)
                        pose = self._believer()
                    mujoco.mj_forward(self.model, rdata)
                    for key, depth in (((w, h, "rgb"), False), ((w, h, "depth"), True)):
                        if key not in renderers:
                            self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, w)
                            self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, h)
                            renderers[key] = mujoco.Renderer(self.model, h, w)
                            if depth:
                                renderers[key].enable_depth_rendering()
                    cid = self.model.camera("eye").id
                    for key in ((w, h, "rgb"), (w, h, "depth")):
                        renderers[key].update_scene(rdata, camera=cid)
                    box["rgb"], box["depth"] = renderers[(w, h, "rgb")].render(), renderers[(w, h, "depth")].render()
                    box["cam_pos"], box["cam_mat"] = pose(rdata.cam_xpos[cid].copy(), rdata.cam_xmat[cid].reshape(3, 3).copy())
                    box["fovy"], box["t"] = float(self.model.cam_fovy[cid]), float(rdata.time)
                    done.set()
                    continue
                with self.lock:
                    mujoco.mj_copyData(rdata, self.model, self.data)
                    cam_state = dict(self.camera)
                    rx, ry, yaw = self.robot_xy_yaw()
                mujoco.mj_forward(self.model, rdata)
                if (w, h) not in renderers:
                    self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, w)
                    self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, h)
                    renderers[(w, h)] = mujoco.Renderer(self.model, h, w)
                r = renderers[(w, h)]
                cam = mujoco.MjvCamera()
                fovy = self.model.vis.global_.fovy
                if view == "eye":
                    cam.type, cam.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, self.model.camera("eye").id
                else:
                    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                    if view == "user":
                        pos, look = np.array(cam_state["position"]), np.array(cam_state["look_at"])
                        self.model.vis.global_.fovy = cam_state["fov_deg"]
                    elif view == "top":
                        look = np.array([rx, ry, 0.0])
                        pos = look + np.array([0.0, -0.001, 1.6])
                    elif view == "follow":
                        look = np.array([rx, ry, 0.1])
                        pos = look + np.array([-0.7 * math.cos(yaw), -0.7 * math.sin(yaw), 0.35])
                    else:
                        raise ValueError("view must be user, eye, top or follow")
                    dv = look - pos
                    dist = float(np.linalg.norm(dv))
                    cam.lookat[:] = look
                    cam.distance = dist
                    cam.azimuth = math.degrees(math.atan2(dv[1], dv[0]))
                    cam.elevation = math.degrees(math.asin(np.clip(dv[2] / dist, -1, 1)))
                r.update_scene(rdata, cam)
                img = r.render()
                self.model.vis.global_.fovy = fovy
                box["png"] = _png(img)
            except Exception as e:  # noqa: BLE001 - reported to the caller
                box["error"] = f"{type(e).__name__}: {e}"
            done.set()


def _png(img: np.ndarray) -> bytes:
    import io

    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()
