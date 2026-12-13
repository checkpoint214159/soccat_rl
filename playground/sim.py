"""Real-time interactive SoCCat simulation core (PROTOTYPE, local only).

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
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np

from policies import PolicyRegistry, Signals

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import infer_policy as ip  # noqa: E402  (BAM actuator + command delay, as in training)
from mjlab_microduck.robot.specs import get_spec  # noqa: E402

SPEC = get_spec("soccat")   # v1.4: the policies here, and its joint lookup table (joint_map.yaml)
SCENE = SPEC.scene_xml
PHYS_DT, DECIMATION = 0.005, 4
CONTROL_DT = PHYS_DT * DECIMATION
N_ROBOT_Q, N_ROBOT_V = 23, 22          # free joint + 16 joints; props come after the robot
PUSHER_RADIUS = 0.03
PUSHER_PARK = np.array([0.0, 0.0, -1.0])  # below the floor = disabled
EYE_FWD, EYE_UP = 0.055, 0.01             # head camera offset from the head_pitch body (m, world frame at STAND)

COLORS = [("red", (0.9, 0.2, 0.2)), ("blue", (0.2, 0.4, 0.95)), ("green", (0.2, 0.8, 0.3)),
          ("yellow", (0.95, 0.85, 0.2)), ("purple", (0.6, 0.3, 0.85)), ("orange", (1.0, 0.55, 0.1))]
# kind -> geom type, half-size (box) or radius (sphere) in m, mass in kg, how many of it exist
OBJECT_KINDS = {
    "cube":       {"type": "box",    "half": 0.025, "mass": 0.04,  "count": 6, "note": "5 cm cube, 40 g"},
    "small_cube": {"type": "box",    "half": 0.015, "mass": 0.012, "count": 6, "note": "3 cm cube, 12 g"},
    "big_box":    {"type": "box",    "half": 0.05,  "mass": 0.15,  "count": 3, "note": "10 cm box, 150 g"},
    "ball":       {"type": "sphere", "half": 0.03,  "mass": 0.03,  "count": 6, "note": "6 cm ball, 30 g"},
}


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
    every step, so it can follow a moving object."""

    def __init__(self, kind, params, target_fn, heading=None, tol=0.05, speed=0.2, timeout=60.0):
        super().__init__(kind, params, timeout)
        self.target_fn, self.heading, self.tol, self.speed = target_fn, heading, tol, speed
        self.arrived = False

    def command(self, sim):
        x, y, yaw = sim.robot_xy_yaw()
        tx, ty = self.target_fn()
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
        vx = float(np.clip(1.5 * fx, max(lim["vx"][0], -0.15), min(lim["vx"][1], self.speed)))
        vy = float(np.clip(1.5 * ly, max(lim["vy"][0], -0.1), min(lim["vy"][1], 0.1)))
        n = math.hypot(vx, vy)
        if 0 < n < 0.06:                                    # the gait stands still below ~0.03 m/s
            vx, vy = vx * 0.06 / n, vy * 0.06 / n
        wz = float(np.clip(1.5 * bearing, -0.6, 0.6)) if dist > 0.15 else 0.0
        return np.array([vx, vy, wz], np.float32)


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


# ----------------------------------------------------------------------------------------------

class SimCore:
    def __init__(self, registry: PolicyRegistry, policy: str | None = None, plastic_gears=False,
                 vin=7.4, mass_kg=None, seed=0):
        self.registry = registry
        self.lock = threading.RLock()
        self.events = collections.deque(maxlen=60)
        self.plastic_gears = plastic_gears
        self._build(plastic_gears, vin, mass_kg, seed)

        self.cmd = np.zeros(3, np.float32)
        self.cmd_source = "none"
        self.behavior: Behavior | None = None
        self.last_behavior: Behavior | None = None
        self.paused, self.speed, self.auto_reset = False, 1.0, False
        self.fallen, self.fallen_since = False, None
        self.push_force, self.push_until = np.zeros(3), -1.0
        self.pusher_enabled = False
        self.camera = {"position": [0.8, -0.8, 0.5], "look_at": [0.0, 0.0, 0.1], "up": [0, 0, 1],
                       "fov_deg": 50.0, "aspect": 4 / 3, "source": "default"}
        self.active: dict[str, dict] = {}        # spawned object id -> slot
        self.camera_setter = None                # set by a viewer: f(position, look_at)
        self.on_api_action = None                # set by a viewer: f(route, body) for its activity log
        self.inbox: collections.deque = collections.deque(maxlen=10)   # human utterances for the agent
        self.policy = registry.get(policy or registry.default)
        self.reset_robot(0.0, 0.0, 0.0)
        self.log(f"policy {self.policy.name} loaded")
        self._render_q: queue.Queue = queue.Queue()
        threading.Thread(target=self._render_worker, daemon=True).start()

    # -- model ---------------------------------------------------------------------------------
    def _build(self, plastic, vin, mass_kg, seed):
        base = mujoco.MjModel.from_xml_path(str(SCENE))
        key = base.key("STAND")
        self.stand_qpos = np.array(key.qpos[:N_ROBOT_Q])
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
            head = spec.body("head_pitch")
            head.add_camera(name="eye", pos=eye_pos, xyaxes=xy, fovy=70)
            wb = spec.worldbody
            pb = wb.add_body(name="pusher", mocap=True, pos=PUSHER_PARK)
            pb.add_geom(name="pusher", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[PUSHER_RADIUS, 0, 0],
                        rgba=[1.0, 0.35, 0.2, 0.55], contype=15, conaffinity=15, condim=3)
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
                               contype=15, conaffinity=15, condim=4 if k["type"] == "sphere" else 3,
                               friction=[0.8, 0.02, 0.002] if k["type"] == "sphere" else [0.8, 0.005, 0.0001])
                    self.slots[oid] = {"id": oid, "kind": kind, "color": cname, "park": np.array(pos)}

        bam_model = ip.load_bam_model(ip.BAM_KP_FW, vin, ip.BAM_MAX_CURRENT)
        self.model, self.data, self.bam, _ = ip.load_mujoco_with_bam(
            str(SCENE), bam_model, PHYS_DT, None, ip.BAM_VIN_MIN,
            per_joint_motors=() if plastic else ip.BAM_PER_JOINT_MOTORS, edit_spec=edit)
        m = self.model
        # the parked props 30 m away inflate the extent, which scales the near clip plane: keep the robot's
        m.stat.extent, m.stat.center[:] = base.stat.extent, base.stat.center
        robot_bodies = [i for i in range(1, m.nbody) if m.body_rootid[i] == m.body("trunk_base").id]
        if mass_kg:
            s = mass_kg / m.body_mass[robot_bodies].sum()
            m.body_mass[robot_bodies] *= s
            m.body_inertia[robot_bodies] *= s
        self.robot_mass = float(m.body_mass[robot_bodies].sum())
        # Policies see joints in MuJoCo joint order (the body tree, as mjlab trains them); ctrl and the STAND
        # keyframe's ctrl are in actuator order. On SoCCat v1.4 the two differ at the arms: the spec's joint
        # lookup table maps between them.
        SPEC.check_actuators([m.joint(int(m.actuator_trnid[i, 0])).name for i in range(m.nu)])
        self.policy_index_of_actuator = np.array(SPEC.policy_index_of_ctrl)
        self.default_policy = SPEC.from_ctrl(self.default).astype(np.float32)
        self.qadr = [int(m.joint(n).qposadr[0]) for n in SPEC.joint_names]   # policy order
        self.dadr = [int(m.joint(n).dofadr[0]) for n in SPEC.joint_names]
        self.trunk = m.body("trunk_base").id
        self.gyro_adr = m.sensor_adr[m.sensor("imu_ang_vel").id]
        self.pusher_mocap = m.body_mocapid[m.body("pusher").id]
        for oid, slot in self.slots.items():
            j = m.joint(f"obj_{oid}")
            slot["qadr"], slot["dadr"] = int(j.qposadr[0]), int(j.dofadr[0])
            slot["body"] = m.body(f"obj_{oid}").id
        self.delay = ip.BamCommandDelay(ip.BAM_DELAY_MIN_LAG, ip.BAM_DELAY_MAX_LAG, seed=seed)

    # -- logging / small getters --------------------------------------------------------------
    def log(self, text: str):
        self.events.append((round(float(self.data.time), 2), text))

    def robot_xy_yaw(self):
        p = self.data.xpos[self.trunk]
        return float(p[0]), float(p[1]), yaw_of(self.data.xmat[self.trunk].reshape(3, 3))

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
        b = self.behavior
        if b is not None and not self.fallen:
            if b.t0 is None:
                b.t0 = now
            if now - b.t0 > b.timeout:
                if b.kind == "command":
                    b.finish("done", "duration elapsed")
                else:
                    b.finish("failed", "timed out")
            else:
                c = b.command(self)
                if b.status == "running":
                    lim = self.policy_limits()
                    self.cmd = np.array([np.clip(c[0], *lim["vx"]), np.clip(c[1], *lim["vy"]),
                                         np.clip(c[2], *lim["wz"])], np.float32)
            if b.status != "running":
                self._end_behavior()

        if self.fallen:
            target = self.default.copy()
        else:
            target = (self.default_policy + self.policy.act(self._signals(), self.cmd))[self.policy_index_of_actuator]
        self.delay.command = np.array(target, dtype=float)
        if now < self.push_until:          # API / GUI push (leave xfrc alone otherwise: viewers perturb with it)
            d.xfrc_applied[self.trunk, :3] = self.push_force
            self._pushing = True
        elif getattr(self, "_pushing", False):
            d.xfrc_applied[self.trunk, :3] = 0
            self._pushing = False
        for _ in range(DECIMATION):
            self.delay.apply(self.bam)
            self.bam.update()
            mujoco.mj_step(self.model, d)

        R = d.xmat[self.trunk].reshape(3, 3)
        down = R[2, 2] < 0.5 or d.xpos[self.trunk][2] < 0.06
        if down and not self.fallen:
            self.fallen, self.fallen_since = True, float(d.time)
            self.cmd[:] = 0
            if self.behavior is not None:
                self.behavior.finish("failed", "robot fell")
                self._end_behavior()
            self.log("robot fell over")
        if self.fallen and self.auto_reset and d.time - self.fallen_since > 2.0:
            self.reset_robot()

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

    def stop(self) -> dict:
        with self.lock:
            if self.behavior is not None:
                self.behavior.finish("cancelled", "stop")
                self._end_behavior()
            self.cmd[:] = 0
            self.cmd_source = "stop"
        return {"stopped": True}

    def walk_to(self, x, y, heading_deg=None, frame="world", tolerance=0.05, speed=0.2) -> dict:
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
                                  timeout=15.0 + dist / 0.05))

    def go_to_object(self, oid, standoff=0.12, speed=0.2) -> dict:
        slot = self._slot(oid)
        half = OBJECT_KINDS[slot["kind"]]["half"]

        def target():  # a point `standoff` short of the object's centre, on the robot-object line
            ox, oy = self.data.xpos[slot["body"]][:2]
            rx, ry, _ = self.robot_xy_yaw()
            dx, dy = ox - rx, oy - ry
            n = math.hypot(dx, dy) or 1.0
            back = standoff + half
            return (ox - dx / n * back, oy - dy / n * back) if n > back else (rx, ry)

        with self.lock:
            dist = math.hypot(*(self.data.xpos[slot["body"]][:2] - np.array(self.robot_xy_yaw()[:2])))
        def face():  # end facing the object
            ox, oy = self.data.xpos[slot["body"]][:2]
            rx, ry, _ = self.robot_xy_yaw()
            return math.atan2(oy - ry, ox - rx)

        b = WalkTo("go_to_object", {"object": oid, "standoff_m": standoff}, target, face, 0.04, speed,
                   timeout=15.0 + dist / 0.05)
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
            q[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            d.qpos[:N_ROBOT_Q] = q
            d.qvel[:N_ROBOT_V] = 0
            d.xfrc_applied[self.trunk] = 0
            mujoco.mj_forward(self.model, d)
            self.bam.reset(d.qpos)
            self.delay.reset(self.default)
            self.policy.reset()
            if self.behavior is not None:
                self.behavior.finish("cancelled", "robot reset")
                self._end_behavior()
            self.cmd[:] = 0
            self.fallen = False
            self.log(f"robot reset at ({x:+.2f}, {y:+.2f}), yaw {math.degrees(yaw):+.0f} deg")
            return {"position": [x, y], "yaw_deg": math.degrees(yaw)}

    def set_policy(self, name: str) -> dict:
        pol = self.registry.get(name)   # load outside the lock (ONNX session creation)
        with self.lock:
            self.policy = pol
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
                frame, x, y = "robot", 0.25, 0.0
            if frame == "robot":
                c, s = math.cos(yaw), math.sin(yaw)
                x, y = rx + c * x - s * y, ry + s * x + c * y
            half = OBJECT_KINDS[kind]["half"]
            z = half + 0.002 if z is None else max(z, half)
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
            self.data.qpos[qa:qa + 7] = [x, y, half + 0.002 if z is None else z, 1, 0, 0, 0]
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
                "time_s": round(float(d.time), 2), "paused": self.paused, "speed": self.speed,
                "robot": {"position": [round(float(v), 3) for v in p],
                          "yaw_deg": round(math.degrees(yaw_of(R)), 1),
                          "velocity": {"forward_mps": round(float(lin[0]), 3), "left_mps": round(float(lin[1]), 3),
                                       "yaw_rate_radps": round(float(d.qvel[5]), 3)},
                          "fallen": self.fallen, "tilt_deg": round(math.degrees(math.acos(np.clip(R[2, 2], -1, 1))), 1),
                          "mass_kg": round(self.robot_mass, 3),
                          "servos": "all plastic gears" if self.plastic_gears else "metal-gear hips/knees"},
                "command": {"vx": round(float(self.cmd[0]), 3), "vy": round(float(self.cmd[1]), 3),
                            "wz": round(float(self.cmd[2]), 3), "source": self.cmd_source},
                "behaviour": b.info(float(d.time)) if b else None,
                "policy": self.policy_info(),
                "pusher": {"enabled": self.pusher_enabled,
                           "position": [round(float(v), 3) for v in d.mocap_pos[self.pusher_mocap]]},
                "objects": [self._obj_info(s) for s in self.active.values()],
                "camera": self.camera_info(),
                "recent_events": [f"t={t}: {e}" for t, e in list(self.events)[-8:]],
            }

    def describe(self) -> dict:
        free = {k: [c for c, _ in COLORS[:v["count"]]] for k, v in OBJECT_KINDS.items()}
        return {
            "robot": "SoCCat v1.4: ~1 kg, ~25 cm tall cat-shaped biped with 16 XL330 servos (legs, neck, arms). "
                     "It walks with a learned velocity policy; it has no hands, but it can nudge or push light "
                     "objects with its body and feet by walking into them.",
            "frames": "World: metres, x/y on the floor, z up; yaw counter-clockwise from +x. Robot frame: "
                      "forward = heading, left = 90 deg counter-clockwise. The robot starts at the origin facing +x.",
            "walking": "Commands are body-frame velocities: vx forward (m/s), vy left (m/s), wz turn left (rad/s). "
                       "The gait stands still for |v| < ~0.03 m/s. Realistic: forward 0.05-0.25, back up to 0.2, "
                       "sideways up to ~0.09, turning up to ~0.85 rad/s. Heading drifts ~1 deg/s when walking "
                       "open-loop, so prefer walk_to / go_to_object (closed loop) for reaching places.",
            "objects": {k: v["note"] for k, v in OBJECT_KINDS.items()},
            "object_ids": "<kind>_<color>, e.g. cube_red; available colours per kind: " + str(free),
            "pusher": "A ~6 cm sphere the human drags in the viewer (or you place) that physically pushes things.",
            "camera": "camera = the human's current viewpoint in the viewer. Use it to interpret 'left', 'towards "
                      "me', etc.; get_image(view='user') shows exactly what they see.",
            "falls": "If the robot falls, it stops; call reset (it stands up where it fell).",
            "policies": self.registry.describe(),
        }

    # -- offscreen rendering for the LLM -------------------------------------------------------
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
