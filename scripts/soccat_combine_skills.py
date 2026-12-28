"""One network that walks, sits AND gets up: three policies distilled into one (DAgger).

Extends soccat_combine_walk_sit.py (read that first) with the get-up. Differences:
- Env: the walker's, but on the strict-collision robot with firm contacts (as the get-up was trained), falls do not end
  the episode, and odd-numbered envs start lying (front, back, sides, rump) and restart soon after they are up.
  Even-numbered envs walk / sit and get a hard shove now and then, so the student also sees real falls.
- No get-up flag and no waiting after a fall (Microduck's velstand rule; docs/obs_contract.md has no such input). The get-up
  policy labels every state tilted more than 35 deg (or slumped low) until the robot is back within 15 deg; the network keeps
  its walking command and has to tell from its own sensors.
- --push-practice: some walking spells go against a drag force (a pushed crate), half of them with the arms held out as
  the playground does. Without it the first run (seed 1) walked up to a crate, leaned on it and froze.
- --back-gain: the walker is asked for this times the backward speed (it does 0.04 m/s for 0.10, ~0.1 for 0.22).
- --stairs: the walking half gets steps up and down (2-12 mm), bumps and flat ground, and --walker is the stairs walker;
  lying starts and crates stay on the flat. Heights are then measured from the ground under the trunk.
- --arm-practice: part of the time the arms are moved from outside (copying a person, gestures) and the network has to keep its
  balance; it sees them through its joint inputs only. --arm-inputs adds four inputs with where they are going (experiment:
  not in docs/obs_contract.md). To add this to a finished network, give it as --init, --walker, --sitter and --riser.
- --ppo: rewards as well as teachers, to get past them: see soccat_combine_rl.py.
- Labels: down -> get-up policy, else as before. Get-up frames are rare and count more in the loss.
- Checkpoints from before the 68-input layout have to be converted first: scripts/soccat_convert_layout.py (a combined one with
  --sit-col 61). It cannot tell whether a network already gets up: say so with --init-gets-up.

    python scripts/soccat_combine_skills.py --init walk-sit.pt --walker W.pt --sitter S.pt --riser R.pt --out DIR
    python scripts/soccat_combine_skills.py --to-onnx model.pt --walker-onnx W.onnx --out X.onnx
"""
import argparse
import copy
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from soccat_combine_walk_sit import (  # noqa: E402
    BODY, SAT_Z, SIT, TWIST, UP_Z, Actor, Schedule, check_width, label, load, student_state_dict, to_onnx)

TRY_S, UP_S = 3.0, 0.6
LYING = (0.0, 0.0, 0.0, 0.2, 0.4, 0.4)   # spawn buckets of soccat_rise_env_cfg: stand, crouch, rock, rump, front, back
STANDING = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def reset_mixed(env, env_ids):
    """Odd envs start lying, even ones standing."""
    from mjlab_microduck.tasks.soccat_rise_env_cfg import reset_rise_state
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None or isinstance(env_ids, slice) else env_ids
    for odd, probs in ((1, LYING), (0, STANDING)):
        reset_rise_state(env, ids[ids % 2 == odd], bucket_probs=probs, assist_max=0.0)


def trunk_height_sensor():
    """Trunk height above the ground under it: mean of five rays, so that a step edge does not read as sitting down."""
    from mjlab.sensor import ObjRef, RingPatternCfg, TerrainHeightSensorCfg
    return TerrainHeightSensorCfg(
        name="trunk_height", frame=ObjRef(type="body", name="trunk_base", entity="robot"), ray_alignment="yaw", max_distance=1.0,
        exclude_parent_body=True, include_geom_groups=(0,), reduction="mean",
        pattern=RingPatternCfg(rings=(RingPatternCfg.Ring(radius=0.04, num_samples=4),)))


def assign_terrain(env):
    """Lying starts (odd envs) on the flat; the others 30% flat, 40% stairs up, 15% down, 15% bumps. -> types, names"""
    t = env.scene.terrain
    names = list(t.cfg.terrain_generator.sub_terrains)
    assert t.terrain_origins.shape[1] == len(names), "one column per terrain"
    share = torch.tensor([{"flat": 0.3, "stairs_up": 0.4, "stairs_down": 0.15, "bumps": 0.15}[k] for k in names], device=env.device)
    kind = torch.multinomial(share, env.num_envs, replacement=True)
    kind[1::2] = names.index("flat")
    t.terrain_types[:] = kind
    return kind, names


def make_env_cfg(impacts=False, stairs=False):
    from mjlab.managers import EventTermCfg, TerminationTermCfg
    from mjlab.tasks.registry import load_env_cfg

    import mjlab_microduck.tasks  # noqa: F401
    from mjlab_microduck.tasks.soccat_rise_env_cfg import blown_up, firm_contacts, make_soccat_rise_env_cfg
    cfg = load_env_cfg("Mjlab-Velocity-Stairs-SoCCat-V15" if stairs else "Mjlab-Velocity-Flat-SoCCat-V15-QuietArms")
    rough = cfg.sim
    rise = make_soccat_rise_env_cfg(assist=False, strict=True, gentle=impacts)   # not firm yet: firm_contacts below does it once
    cfg.scene.entities = {**cfg.scene.entities, "robot": rise.scene.entities["robot"]}
    cfg.sim = rise.sim
    if stairs:                                         # edges and several boxes at once need more contacts and iterations
        cfg.sim.nconmax = max(cfg.sim.nconmax or 0, rough.nconmax or 0)
        cfg.sim.mujoco.iterations = max(cfg.sim.mujoco.iterations, rough.mujoco.iterations)
        cfg.sim.mujoco.ls_iterations = max(cfg.sim.mujoco.ls_iterations, rough.mujoco.ls_iterations)
        cfg.scene.sensors = (*cfg.scene.sensors, trunk_height_sensor())
    if impacts:                                        # floor force on head, arms and trunk, for --ppo
        cfg.scene.sensors = (*cfg.scene.sensors, *(x for x in rise.scene.sensors if x.name.endswith("_floor")))
    cfg = firm_contacts(cfg)
    cfg.terminations.pop("fell_over")
    cfg.terminations["blown_up"] = TerminationTermCfg(func=blown_up, time_out=False, params={})
    cfg.events["set_ground_state"] = EventTermCfg(func=reset_mixed, mode="reset", params={})
    return cfg


def set_supply(cfg, lo: float, hi: float, floor: float):
    """Servo supply voltage for this run: each robot gets one in [lo, hi], sagging under load down to `floor` at most.
    The default is the robot cfg's (soccat_v15_constants: a 5 V supply)."""
    return set_actuators(cfg, "--supply", vin_range=(lo, hi), vin_min=floor)


def set_actuators(cfg, flag: str, **fields):
    robot = cfg.scene.entities["robot"]
    ours = [getattr(x, "vin_range", None) is not None for x in robot.articulation.actuators]
    if not any(ours):
        raise ValueError(f"no BAM actuator with a voltage range on the robot: {flag} would do nothing")
    acts = tuple(replace(x, **fields) if mine else x for x, mine in zip(robot.articulation.actuators, ours))
    cfg.scene.entities = {**cfg.scene.entities, "robot": replace(robot, articulation=replace(robot.articulation, actuators=acts))}
    return cfg


def widen_normalizer(student, other):
    """Give every input a spread that also covers `other` (lying poses), leaving the network's output unchanged."""
    k = other.mean.shape[1]
    m0, s0 = student.mean.clone(), student.std.clone()
    m1, s1 = m0.clone(), s0.clone()
    m1[:, :k] = (m0[:, :k] + other.mean) / 2
    s1[:, :k] = ((s0[:, :k] ** 2 + other.std ** 2) / 2 + ((m0[:, :k] - other.mean) / 2) ** 2).sqrt()
    keep = torch.arange(m0.shape[1]) >= TWIST.start                         # commands keep their scaling
    m1[:, keep], s1[:, keep] = m0[:, keep], s0[:, keep]
    lin = student.mlp[0]
    lin.bias.data += lin.weight.data @ ((m1 - m0) / (s0 + 1e-2))[0]
    lin.weight.data *= (s1 + 1e-2) / (s0 + 1e-2)
    student.mean.copy_(m1), student.std.copy_(s1)


def new_student(sd, riser, gets_up):
    s = Actor(sd)
    if not gets_up:                                   # a three-skill network continues unchanged
        widen_normalizer(s, riser)
    return s


class Falls:
    """Who is down (until standing for a moment), who the get-up policy labels, and for how long."""

    def __init__(self, n, dt, dev):
        self.dt = dt
        self.down, self.rise = (torch.zeros(n, dtype=torch.bool, device=dev) for _ in range(2))
        self.low, self.t, self.up = (torch.zeros(n, device=dev) for _ in range(3))

    def reset(self, ids):
        for x in (self.down, self.rise, self.low, self.t, self.up):
            x[ids] = 0

    def update(self, z, cos):
        """-> (fell now, got up now, try failed now)"""
        dt = self.dt
        self.low = torch.where(z < 0.075, self.low + dt, 0.0)
        fell = ~self.down & ((cos < 0.5) | (z < 0.06) | (self.low > 1.0))
        self.down |= fell
        upright = (cos > math.cos(math.radians(25))) & (z > 0.105)
        self.t = torch.where(fell, 0.0, self.t + dt)
        self.up = torch.where(self.down & upright, self.up + dt, 0.0)
        got = self.down & (self.up > UP_S)
        failed = self.down & ~got & (self.t > TRY_S) & (self.up == 0)
        self.t = torch.where(failed, 0.0, self.t)
        self.down &= ~got
        on = (cos < math.cos(math.radians(35))) | (self.low > 0.3)
        self.rise = on | (self.rise & ~((cos > math.cos(math.radians(15))) & (z > 0.09)))
        return fell, got, failed


ARM_ACT, ARM_OUT = slice(50, 54), (0.8, 0.0, 0.8, 0.0)    # last-action columns of the arms; held-out pose (pitch, roll) x 2


class Pushing:
    """Walking spells against a crate: it resists up to its friction force, also at rest, so it can hold up a leaning robot;
    it never pulls."""

    GIVE = 200.0    # N/m until the crate slides

    def __init__(self, n, dt, dev, robot, share):
        self.dt, self.dev, self.robot, self.share = dt, dev, robot, share
        z = lambda *k: torch.zeros(n, *k, device=dev)  # noqa: E731
        self.left, self.drag, self.lever, self.out, self.press, self.cmd = z(), z(), z(), z(), z(), z(3)
        self.body = [robot.body_names.index("trunk_base")]
        self.arms, self.own = torch.tensor(ARM_OUT, device=dev), z(4)

    @property
    def on(self):
        return self.left > 0

    def update(self, free):
        """free: envs that are up, walking and not sitting down. Starts spells so that about `share` of them push."""
        k = len(free)
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(k, device=self.dev)  # noqa: E731
        self.left = torch.where(free, (self.left - self.dt).clamp(min=0.0), 0.0)
        mean_s = 5.0
        new = free & ~self.on & (torch.rand(k, device=self.dev) < self.dt * self.share / (1 - self.share) / mean_s)
        self.left = torch.where(new, u(2.0, 8.0), self.left)
        self.drag = torch.where(new, u(0.2, 1.5), self.drag)           # N; the 250 g crate drags with about 0.9 N
        self.lever = torch.where(new, u(-0.03, 0.05), self.lever)      # m above the trunk's centre
        self.out = torch.where(new, (torch.rand(k, device=self.dev) < 0.5) * u(0.8, 1.1), self.out)
        c = torch.stack([u(0.12, 0.25), u(-0.04, 0.04), u(-0.4, 0.4)], 1)
        self.cmd = torch.where(new.unsqueeze(1), c, self.cmd)
        q = self.robot.data.root_link_quat_w
        yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        fwd = torch.stack([torch.cos(yaw), torch.sin(yaw)], 1)
        v = (self.robot.data.root_link_lin_vel_w[:, :2] * fwd).sum(1)
        v = torch.nan_to_num(v)
        self.press = torch.minimum((self.press + self.GIVE * self.dt * v).clamp(min=0.0), self.drag) * (self.on & ~new)
        f = -self.press
        force, torque = torch.zeros(k, 1, 3, device=self.dev), torch.zeros(k, 1, 3, device=self.dev)
        force[:, 0, :2] = f.unsqueeze(1) * fwd
        torque[:, 0, 0], torque[:, 0, 1] = -self.lever * force[:, 0, 1], self.lever * force[:, 0, 0]
        self.robot.write_external_wrench_to_sim(force, torque, body_ids=self.body)
        return v

    def student_obs(self, sobs):
        on = self.on.unsqueeze(1)
        sobs[:, TWIST] = torch.where(on, self.cmd, sobs[:, TWIST])
        sobs[:, ARM_ACT] = torch.where(on & (self.out > 0).unsqueeze(1), self.own, sobs[:, ARM_ACT])   # the policy's own output

    def arms_out(self, act):
        """The arms are held out by the runtime, whatever the policy says."""
        self.own = act[:, 12:16].clone()
        hold = (self.on & (self.out > 0)).unsqueeze(1)
        act[:, 12:16] = torch.where(hold, self.out.unsqueeze(1) * self.arms, act[:, 12:16])
        return act


class ArmsMoved:
    """Spells in which something outside moves both arms: a new random pose every 0.4-2 s, reached at 1-4 rad/s (the
    playground's limit is 4). Half the spells stay in everyday poses, half use the full range."""

    LO, HI = (-2.2, -0.1, -2.2, -0.1), (2.6, 1.7, 2.6, 1.7)         # rad: pitch, roll, left then right
    LO_EASY, HI_EASY = (-0.3, 0.0, -0.3, 0.0), (1.6, 0.8, 1.6, 0.8)
    JOINTS = ("left_shoulder_pitch", "left_shoulder_roll", "right_shoulder_pitch", "right_shoulder_roll")
    ACT, ONE, RATE = slice(12, 16), 0.3, (1.0, 4.0)                 # action columns; share of spells with one arm only; rad/s

    def __init__(self, n, dt, dev, robot, share, inputs):
        self.dt, self.dev, self.robot, self.share, self.inputs = dt, dev, robot, share, inputs
        t = lambda x: torch.tensor(x, device=dev)  # noqa: E731
        self.lo, self.hi, self.lo_easy, self.hi_easy = t(self.LO), t(self.HI), t(self.LO_EASY), t(self.HI_EASY)
        self.left, self.next, self.rate = (torch.zeros(n, device=dev) for _ in range(3))
        self.easy = torch.zeros(n, dtype=torch.bool, device=dev)
        k = len(self.JOINTS)
        self.goal, self.cur, self.own = (torch.zeros(n, k, device=dev) for _ in range(3))
        self.rest = robot.data.default_joint_pos[:, [robot.joint_names.index(j) for j in self.JOINTS]]
        self.size = 1.0                                            # grows during training
        self.since = torch.full((n,), 1e9, device=dev)             # s since the arms were last moved

    @property
    def on(self):
        return self.left > 0

    def update(self, free, act):
        """free: envs that are up and not pushing; act: the action just applied (a spell starts from there)."""
        k = len(free)
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(k, device=self.dev)  # noqa: E731
        self.since = torch.where(self.on, 0.0, self.since + self.dt)
        self.left = torch.where(free, (self.left - self.dt).clamp(min=0.0), 0.0)
        mean_s = 7.0
        new = free & ~self.on & (torch.rand(k, device=self.dev) < self.dt * self.share / (1 - self.share) / mean_s)
        self.left = torch.where(new, u(4.0, 10.0), self.left)
        self.easy = torch.where(new, torch.rand(k, device=self.dev) < 0.5, self.easy)
        self.cur = torch.where(new.unsqueeze(1), act[:, self.ACT] + self.rest, self.cur)
        self.next = torch.where(new, 0.0, self.next - self.dt)
        change = self.on & (self.next <= 0)
        r = torch.rand(k, len(self.JOINTS), device=self.dev)
        easy = self.easy.unsqueeze(1)
        lo, hi = torch.where(easy, self.lo_easy, self.lo), torch.where(easy, self.hi_easy, self.hi)
        pose = self.rest + self.size * (lo + (hi - lo) * r - self.rest)
        side = torch.arange(len(self.JOINTS), device=self.dev) // 2 == torch.randint(2, (k, 1), device=self.dev)
        one = (torch.rand(k, 1, device=self.dev) < self.ONE) & side                    # often one arm only
        pose = torch.where(one, self.rest, pose)
        self.goal = torch.where(change.unsqueeze(1), pose, self.goal)
        self.rate = torch.where(change, u(*self.RATE), self.rate)
        self.next = torch.where(change, u(0.4, 2.0), self.next)
        step = self.rate.unsqueeze(1) * self.dt
        self.cur = torch.where(self.on.unsqueeze(1), self.cur + torch.minimum(torch.maximum(self.goal - self.cur, -step), step), self.cur)

    def student_obs(self, sobs):
        on = self.on.unsqueeze(1)
        cols = slice(38 + self.ACT.start, 38 + self.ACT.stop)                       # the inputs that show the last action
        sobs[:, cols] = torch.where(on, self.own, sobs[:, cols])                    # as at run time: the policy's own output
        return torch.cat([sobs, torch.where(on, self.goal - self.rest, 0.0)], 1) if self.inputs else sobs

    def move(self, act):
        self.own = act[:, self.ACT].clone()
        act[:, self.ACT] = torch.where(self.on.unsqueeze(1), self.cur - self.rest, act[:, self.ACT])
        return act


class HeadMoved(ArmsMoved):
    """The same for the head: something outside points it (look, greeting, following a person)."""

    LO, HI = (-1.05, -0.26), (1.05, 0.17)                           # rad: neck yaw (+ = left), head pitch (+ = down)
    LO_EASY, HI_EASY = (-0.5, -0.15), (0.5, 0.1)
    JOINTS, ACT, ONE, RATE = ("neck_yaw", "head_pitch"), slice(10, 12), 0.0, (0.5, 3.0)


class Starts:
    """Starting from a standstill: 1-2.5 s told to stand, then one command for 2-4 s, often a sidestep (both models froze
    there). Shown to the student and used for its rewards; the teachers' answers count for less (they freeze too)."""

    def __init__(self, n, dt, dev, share):
        self.dt, self.dev, self.share = dt, dev, share
        self.left, self.still = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        self.cmd = torch.zeros(n, 3, device=dev)

    @property
    def on(self):
        return self.left > 0

    def update(self, free):
        k = len(free)
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(k, device=self.dev)  # noqa: E731
        self.left = torch.where(free, (self.left - self.dt).clamp(min=0.0), 0.0)
        self.still = (self.still - self.dt).clamp(min=0.0)
        new = free & ~self.on & (torch.rand(k, device=self.dev) < self.dt * self.share / (1 - self.share) / 4.5)
        side = torch.where(torch.rand(k, device=self.dev) < 0.5, 1.0, -1.0)
        kind = torch.randint(5, (k,), device=self.dev)      # 0, 1 sidestep, 2 diagonal, 3 backwards, 4 slow forward or a turn
        vy = torch.where(kind <= 2, side * u(0.05, 0.1), 0.0)
        vx = torch.where(kind == 2, u(0.08, 0.18), torch.where(kind == 3, -u(0.05, 0.15), torch.where(kind == 4, u(0.05, 0.12), 0.0)))
        wz = torch.where((kind == 4) & (torch.rand(k, device=self.dev) < 0.4), side * u(0.3, 0.8), 0.0)
        cmd = torch.stack([vx, vy, wz], 1)
        self.cmd = torch.where(new.unsqueeze(1), cmd, self.cmd)
        self.still = torch.where(new, u(1.0, 2.5), self.still)
        self.left = torch.where(new, self.still + u(2.0, 4.0), self.left)

    def student_obs(self, sobs):
        shown = torch.where((self.still > 0).unsqueeze(1), 0.0, self.cmd)
        sobs[:, TWIST] = torch.where(self.on.unsqueeze(1), shown, sobs[:, TWIST])


def add_inputs(student, k):
    """k more inputs at the end that change nothing until trained."""
    lin = student.mlp[0]
    new = torch.nn.Linear(lin.in_features + k, lin.out_features)
    new.weight.data.zero_()
    new.weight.data[:, :lin.in_features], new.bias.data = lin.weight.data, lin.bias.data
    student.mlp[0] = new
    student.mean, student.std = torch.cat([student.mean, torch.zeros(1, k)], 1), torch.cat([student.std, torch.ones(1, k)], 1)
    return student


def train(a):
    from mjlab.envs import ManagerBasedRlEnv

    torch.manual_seed(a.seed)
    cfg = make_env_cfg(impacts=a.ppo, stairs=a.stairs)
    if a.supply:
        cfg = set_supply(cfg, *a.supply)
    if a.servo_current_limit is not None:
        cfg = set_actuators(cfg, "--servo-current-limit", supply_current_limit=a.servo_current_limit or None)
    print("servo supply, current limit:", [(x.vin_range, x.vin_min, x.supply_current_limit)
                                          for x in cfg.scene.entities["robot"].articulation.actuators
                                          if getattr(x, "vin_range", None) is not None], flush=True)
    cfg.scene.num_envs, cfg.seed = a.envs, a.seed
    env = ManagerBasedRlEnv(cfg, device=a.device)
    dev, n, dt = env.device, env.num_envs, env.step_dt
    assert abs(dt - 0.02) < 1e-9, dt
    ck = load(a.init)
    walker, sitter, riser = (Actor(load(p)["actor_state_dict"]).eval() for p in (a.walker, a.sitter, a.riser))
    backer = Actor(load(a.backer)["actor_state_dict"]).eval().to(dev) if a.backer else None
    check_width(init=Actor(ck["actor_state_dict"]), walker=walker, sitter=sitter, riser=riser, **({"backer": backer} if backer else {}))
    assert backer or not a.backer_more, "--backer-more needs --backer"
    student = new_student(ck["actor_state_dict"], riser, a.init_gets_up or ck.get("gets_up_unasked", False))
    student = (add_inputs(student, 4) if a.arm_inputs else student).to(dev)
    walker, sitter, riser = walker.to(dev), sitter.to(dev), riser.to(dev)
    opt = torch.optim.Adam(student.parameters(), lr=a.lr)
    fade = lambda it: min(1.0, max(0.0, (it - a.critic_warm) / max(a.anchor_fade, 1))) if a.ppo and not a.resume else float(a.resume)  # noqa: E731
    to = lambda start, end, it: start + (end - start) * fade(it)                                          # noqa: E731
    low = 1e-5 / a.lr
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: (low + (1 - low) * 0.5 * (1 + math.cos(math.pi * it / a.iters)))
                                              * to(1.0, a.copy_lr_end, it))

    kind, names = assign_terrain(env) if a.stairs else (None, [])
    env.reset()
    env.common_step_counter = 5500 * 24       # the walker's curricula at their end
    env.curriculum_manager.compute()
    obs = env.reset()[0]["actor"]
    sch, fl = Schedule(n, dt, dev), Falls(n, dt, dev)
    robot = env.scene["robot"]
    push = Pushing(n, dt, dev, robot, a.push_practice) if a.push_practice > 0 else None
    assert a.arm_practice > 0 or not a.arm_inputs, "--arm-inputs needs --arm-practice"
    arms = ArmsMoved(n, dt, dev, robot, a.arm_practice, a.arm_inputs) if a.arm_practice > 0 else None
    head = HeadMoved(n, dt, dev, robot, a.head_practice, False) if a.head_practice > 0 else None
    starts = Starts(n, dt, dev, a.start_practice) if a.start_practice > 0 else None
    push_v = {}
    idx = torch.arange(n, device=dev)
    lying_env = idx % 2 == 1
    control = idx < n // 8
    clean = ~control & (idx < n // 4)
    sigma = torch.where(control | clean, 0.0, 0.1 * torch.rand(n, device=dev)).unsqueeze(1)
    rl = None
    if a.ppo:
        from soccat_combine_rl import Rl
        rl = Rl(a, student, env, ~(control | clean), load(a.init)["combine_rl"] if a.resume else None)
        sigma = None
        critic_obs = env.obs_buf["critic"]
        known = lambda: (fl.down, fl.rise, fl.t.clamp(max=5), sch.sit, sch.rising, sch.halt, sch.t.clamp(max=5), lying_env,  # noqa: E731
                         *((push.on, push.press, push.drag, push.out) if push else ()),
                         *((arms.on, arms.goal, arms.cur, arms.rate) if arms else ()),
                         *((head.on, head.goal, head.cur, head.rate) if head else ()), *((starts.on,) if starts else ()))
    end_in = torch.full((n,), 1e9, device=dev)     # seconds until a lying env that got up starts over
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def pose():
        g = robot.data.projected_gravity_b
        z = env.scene["trunk_height"].data.heights[:, 0] if a.stairs else robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        return z, torch.nan_to_num(-g[:, 2], nan=-1.0)

    keys = ("walk", "sit", "f_walk", "f_sit", "sat", "sat_n", "up", "up_n", "err", "err_n", "got", "tries", "got_t",
            "fgot", "ftries", "back", "back_cmd", "climb", "climb_cmd", "arm", "f_arm", "calm", "f_calm")
    steps_up = (kind == names.index("stairs_up")) if a.stairs else torch.zeros(n, dtype=torch.bool, device=dev)
    level = (kind == names.index("flat")) if a.stairs else torch.ones(n, dtype=torch.bool, device=dev)
    buf, stats, t0 = [], {}, time.time()
    for it in range(a.iters):
        if it % a.log_every == 0:
            stats = {g: dict.fromkeys(keys, 0.0) for g in ("student", "control")}
            push_v = {g: [0.0, 0.0, 0.0] for g in stats}
        so, la, wt, rs = [], [], [], []
        if arms:
            arms.size = 1.0 if a.resume else min(1.0, 0.4 + 0.6 * it / 300)
        if head:
            head.size = arms.size if arms else 1.0
        rise_w = to(a.rise_weight, a.rise_weight if a.rise_end is None else a.rise_end, it)
        with torch.no_grad():
            for _ in range(24):
                sobs = sch.student_obs(obs)
                if push:
                    push.student_obs(sobs)
                if starts:
                    starts.student_obs(sobs)
                if head:
                    head.student_obs(sobs)
                full = arms.student_obs(sobs) if arms else sobs       # the student's inputs; the teachers know 68
                lobs = sobs.clone()
                vx = lobs[:, TWIST.start]
                lobs[:, TWIST.start] = torch.where(vx < 0, torch.minimum(vx, (a.back_gain * vx).clamp(min=-0.3)), vx)
                y = label(walker, sitter, sch, lobs, obs)          # gives the walker its own body command in SIT ...
                if backer:
                    by = backer(sobs)
                    use = vx < -0.03
                    if a.backer_more and push:
                        use = use | push.on
                    y = torch.where((use & ~sch.sit & ~sch.rising).unsqueeze(1), by, y)
                if fl.rise.any():
                    r = sobs.clone()
                    r[:, TWIST], r[:, SIT], r[:, BODY] = 0.0, 0.0, 0.0
                    y = torch.where(fl.rise.unsqueeze(1), by if a.backer_more else riser(r), y)
                mix = (torch.rand(n, device=dev) < 0.5) & ~clean if it < a.warm else torch.zeros_like(control)
                if rl:
                    mean = student(full)
                    noise = torch.where((control | clean).unsqueeze(1), 0.0, rl.std) * torch.randn_like(y)
                    act = torch.where(control.unsqueeze(1), y, mean) + noise
                    rl.before(rl.state(critic_obs, sobs, *known()), full, act.clone(), mean)
                    own = act.clone()
                else:
                    act = torch.where((control | mix).unsqueeze(1), y, student(full)) + sigma * torch.randn_like(y)
                if push:
                    act = push.arms_out(act)
                if arms:
                    act = arms.move(act)
                if head:
                    act = head.move(act)
                so.append(full), la.append(y), rs.append(fl.rise.clone()), wt.append(torch.where(
                    fl.rise, rise_w, torch.where(sch.sit | sch.rising, 1.0, rl.anchor() if rl else 1.0)))
                for m in (arms, head, starts):         # the teachers never had their arms moved: they advise, no more
                    if m:
                        wt[-1] = torch.where(m.on & ~fl.rise, a.arm_weight * wt[-1], wt[-1])
                if rl:                                 # the asked speed counts for more while something else moves it
                    busy = torch.zeros(n, dtype=torch.bool, device=dev)
                    for m in (arms, head):
                        if m:
                            busy |= m.on
                    rl.speed_gain = torch.where(busy, a.moved_speed_gain, 1.0)
                o, _, term, trunc, _ = env.step(act)
                obs = o["actor"]
                critic_obs = o["critic"]
                z, cos = pose()
                v = robot.data.root_link_lin_vel_b
                ended = term | trunc
                was_down, t_try, from_lying = fl.down.clone(), fl.t.clone(), lying_env
                fell, got, failed = fl.update(z, cos)
                if push:
                    free = level & ~lying_env & ~fl.down & ~fl.rise & ~sch.sit & ~sch.rising & ~sch.halt & ~ended
                    pushing = push.on.clone()
                    ahead = push.update(free)
                    for g, m in (("student", clean), ("control", control)):
                        m = m & pushing & free
                        push_v[g][0] += ahead[m].sum().item(); push_v[g][1] += (ahead[m].abs() < 0.02).sum().item()
                        push_v[g][2] += m.sum().item()
                if head:
                    head.update(~lying_env & ~fl.down & ~fl.rise & ~ended & ~(push.on if push else False), act)
                if starts:
                    starts.update(~lying_env & ~fl.down & ~fl.rise & ~ended & ~sch.sit & ~sch.rising & ~sch.halt
                                  & ~(push.on if push else False))
                if arms:
                    moved = arms.on | (arms.since < 1.5)        # a spell ends at 35 deg of tilt, a fall counts from 60
                    arms.update(~lying_env & ~fl.down & ~fl.rise & ~ended & ~(push.on if push else False), act)
                    for g, m in (("student", clean), ("control", control)):
                        m = m & ~lying_env & ~was_down & ~ended
                        for k, p in (("arm", moved), ("calm", ~moved)):
                            stats[g][k] += (m & p).sum().item() * dt / 60
                            stats[g]["f_" + k] += (m & p & fell).sum().item()
                walking = ~(sch.sit | sch.rising | was_down)
                if rl:
                    rl.after(sobs[:, TWIST], v, robot.data.root_link_ang_vel_b[:, 2], z, cos, was_down | fl.down,
                             walking & ~fl.down, fell, term, trunc, own)
                for g, m in (("student", clean), ("control", control)):
                    s, m = stats[g], m & ~ended
                    for k, p in (("walk", walking | sch.rising & ~was_down), ("sit", sch.sit & ~was_down)):
                        p = p & ~lying_env
                        s[k] += (m & p).sum().item() * dt / 60
                        s["f_" + k] += (m & p & fell).sum().item()
                    late = m & sch.sit & (sch.t > 2.0) & ~fl.down
                    s["sat"] += (late & (z < SAT_Z) & (z > 0.08)).sum().item(); s["sat_n"] += late.sum().item()
                    late = m & ~sch.sit & (sch.t > 2.0) & (sch.t < 4.0) & ~fl.down
                    s["up"] += (late & (z > UP_Z)).sum().item(); s["up_n"] += late.sum().item()
                    late = m & walking & ~sch.halt & (sch.t > 3.0) & (sch.left > 0) & ~fl.down & ~lying_env
                    s["err"] += ((v[:, :2] - sobs[:, TWIST][:, :2]).norm(dim=1) * late).sum().item(); s["err_n"] += late.sum().item()
                    if a.stairs:                       # speed made along the asked direction on steps of 7-12 mm
                        ask = sobs[:, TWIST][:, :2]
                        size = ask.norm(dim=1)
                        on = late & steps_up & (env.scene.terrain.terrain_levels >= 5) & (size > 0.08)
                        s["climb"] += ((v[:, :2] * ask).sum(1) / size.clamp(min=1e-6) * on).sum().item()
                        s["climb_cmd"] += (size * on).sum().item()
                        late = late & level
                    late = late & (sobs[:, TWIST.start] < -0.05) & (sobs[:, TWIST.start] > -0.16)
                    s["back"] += (v[:, 0] * late).sum().item(); s["back_cmd"] += (sobs[:, TWIST.start] * late).sum().item()
                    s["got"] += (m & got & lying_env).sum().item(); s["tries"] += (m & (got | failed) & lying_env).sum().item()
                    s["fgot"] += (m & got & ~lying_env).sum().item(); s["ftries"] += (m & (got | failed) & ~lying_env).sum().item()
                    s["got_t"] += ((t_try - UP_S) * (m & got)).sum().item()
                sch.update(z)
                # down: no posture command; up again: a fresh walking / standing segment
                new = (fell | got) & ~ended
                if new.any():
                    sch.reset(new.nonzero().flatten())
                sch.left = torch.where(fl.down, 99.0, sch.left)
                sch.left = torch.where(got, 1.0 + 4.0 * torch.rand(n, device=dev), sch.left)
                end_in = torch.where(got & lying_env, 0.5 + 2.0 * torch.rand(n, device=dev), end_in - dt)
                over = (end_in <= 0) & lying_env
                env.episode_length_buf = torch.where(over, env.max_episode_length, env.episode_length_buf)
                end_in = torch.where(over | ended, 1e9, end_in)
                # hard shoves on the walking / sitting envs, about one per 12 s: about half of them end in a fall
                hit = ~lying_env & ~fl.down & ~ended & (torch.rand(n, device=dev) < dt / 12)
                ids = hit.nonzero().flatten()
                if len(ids):
                    vel = env.sim.data.qvel[ids, :6].clone()
                    ang, mag = 2 * math.pi * torch.rand(len(ids), device=dev), 0.4 + 0.8 * torch.rand(len(ids), device=dev)
                    vel[:, 0] += mag * torch.cos(ang)
                    vel[:, 1] += mag * torch.sin(ang)
                    env.sim.data.qvel[ids, :6] = vel
                ids = ended.nonzero().flatten()
                if len(ids):
                    sch.reset(ids), fl.reset(ids)
        if rl:
            with torch.no_grad():
                last = sch.student_obs(obs)
                if push:
                    push.student_obs(last)
                last = rl.state(critic_obs, last, *known())
            rl.update(last)
        buf.append((torch.cat(so), torch.cat(la), torch.cat(wt), torch.cat(rs)))
        buf = buf[-a.keep:]
        X, Y, W, RS = (torch.cat([b[i] for b in buf]) for i in range(4))
        ok = (torch.isfinite(X).all(1) & torch.isfinite(Y).all(1) & (W > 0)).nonzero().flatten()
        tot, rise_sq, rise_n = 0.0, 0.0, 0
        for _ in range(a.steps):
            i = ok[torch.randint(len(ok), (min(16384, len(ok)),), device=dev)]
            sq = (student(X[i]) - Y[i]).pow(2).mean(1)
            loss = (W[i] * sq).sum() / W[i].sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            m = RS[i]
            tot += sq[~m].mean().item(); rise_sq += sq[m].sum().item(); rise_n += int(m.sum())
        sched.step()
        if (it + 1) % a.log_every == 0:
            print(f"it {it + 1} bc_rmse walk/sit {(tot / a.steps) ** .5:.4f} get-up {(rise_sq / max(rise_n, 1)) ** .5:.4f} rad, "
                  f"get-up share {RS[ok].float().mean().item():.2f}, {(time.time() - t0) / (it + 1):.2f} s/it", flush=True)
            if rl:
                print(rl.report(), flush=True)
            for g, s in stats.items():
                pc = lambda k, d: f"{100 * s[k] / max(s[d], 1):.1f}%"  # noqa: B023, E731
                print(f"   {g:8s} get-up lying {pc('got', 'tries')} of {int(s['tries'])} after falls {pc('fgot', 'ftries')} of "
                      f"{int(s['ftries'])} in {s['got_t'] / max(s['got'] + s['fgot'], 1):.2f} s | falls/min (shoved) walk "
                      f"{s['f_walk'] / max(s['walk'], 1e-6):.2f} sit {s['f_sit'] / max(s['sit'], 1e-6):.2f} | sitting {pc('sat', 'sat_n')} "
                      f"up again {pc('up', 'up_n')} | speed error {s['err'] / max(s['err_n'], 1):.3f}"
                      f" | backwards {100 * s['back'] / min(s['back_cmd'], -1e-6):.0f}% of the asked speed"
                      + (f" | stairs up at {100 * s['climb'] / max(s['climb_cmd'], 1e-6):.1f}% of the asked speed" if a.stairs else "")
                      + (f" | pushing at {push_v[g][0] / max(push_v[g][2], 1):.3f} m/s, stuck {100 * push_v[g][1] / max(push_v[g][2], 1):.1f}%"
                         if push else "")
                      + (f" | falls/min arms moved {s['f_arm'] / max(s['arm'], 1e-6):.2f} ({s['arm']:.0f} min) not moved "
                         f"{s['f_calm'] / max(s['calm'], 1e-6):.2f}" if arms else ""), flush=True)
        if (it + 1) % a.save_every == 0 or it + 1 == a.iters:
            c = copy.deepcopy(ck)
            c["gets_up_unasked"] = True
            c["actor_state_dict"] = student_state_dict(student, ck["actor_state_dict"])
            if rl:
                c["combine_rl"] = {"log_std": rl.log_std.detach().cpu(), "critic": rl.critic.state_dict()}
            torch.save(c, out / f"model_{it + 1}.pt")
    env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("init", "walker", "sitter", "riser", "to-onnx", "walker-onnx"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--rise-weight", type=float, default=3.0)
    ap.add_argument("--init-gets-up", action="store_true", help="--init already gets up (a converted checkpoint does not say so): "
                    "continue it unchanged")
    ap.add_argument("--ppo", action="store_true", help="rewards on top of the teachers; try --lr 3e-4 --steps 20 --keep 1")
    ap.add_argument("--gear-weight", type=float, default=1.0, help="price of motor torque above the gear-wear limit")
    ap.add_argument("--impact-weight", type=float, default=1.0, help="price of hard landings (times the get-up task's own weights)")
    ap.add_argument("--anchor-end", type=float, default=0.2, help="--ppo: the walker's pull once faded")
    ap.add_argument("--anchor-fade", type=int, default=500)
    ap.add_argument("--backer", help="combined model that teaches walking backwards instead of --walker (the stairs walker "
                    "does 0.03 m/s for 0.22); use --back-gain 1 with it")
    ap.add_argument("--backer-more", action="store_true", help="--backer also teaches pushing (the stairs walker moves a crate "
                    "1.1 m in 20 s, the combined model 2.7) and getting up")
    ap.add_argument("--stairs", action="store_true", help="steps and bumps for the walking half; --walker is the stairs walker")
    ap.add_argument("--resume", action="store_true", help="--ppo: --init is a --ppo checkpoint; start with every pull already "
                    "faded and the full penalties")
    ap.add_argument("--speed-tol", type=float, default=0.1, help="--ppo: m/s of speed error the speed reward forgives; at 0.1, "
                    "standing still earns a third of it for a 0.1 m/s command")
    ap.add_argument("--rise-end", type=float, help="--ppo: the get-up teacher's weight once faded (default: no fading)")
    ap.add_argument("--copy-lr-end", type=float, default=1.0, help="--ppo: the copying step size once faded, as a share; Adam "
                    "cancels the weights' overall size, so without this copying outvotes the rewards about 10 to 1")
    ap.add_argument("--critic-warm", type=int, default=40, help="--ppo: iterations in which only the value network learns")
    ap.add_argument("--back-gain", type=float, default=1.0, help="ask the walker for this times the backward speed")
    ap.add_argument("--push-practice", type=float, default=0.0, help="share of walking time spent pushing, e.g. 0.3")
    ap.add_argument("--arm-practice", type=float, default=0.0, help="share of the upright time with the arms moved from outside, e.g. 0.5")
    ap.add_argument("--arm-inputs", action="store_true", help="four more inputs: where the arms are going")
    ap.add_argument("--arm-weight", type=float, default=0.25, help="the teachers' weight while the arms, head or start practice run")
    ap.add_argument("--head-practice", type=float, default=0.0, help="share of the upright time with the head moved from outside")
    ap.add_argument("--start-practice", type=float, default=0.0, help="share of the walking time spent starting from standstill")
    ap.add_argument("--supply", type=float, nargs=3, metavar=("LO", "HI", "FLOOR"),
                    help="servo supply voltage: per-robot range and the lowest it sags to, "
                         "e.g. 6.5 8.2 6.0 for the battery the policies up to 2026-12-22 trained on (default: the robot cfg's 4.5 5.0 4.5)")
    ap.add_argument("--servo-current-limit", type=float, metavar="A",
                    help="firmware cap on each servo's supply current; 0 = no cap; the robot must run the same one (default: the robot cfg's 0.6)")
    ap.add_argument("--supply-weight", type=float, default=0.05, help="--ppo: price of the servos drawing more than 4 A together, per A and s")
    ap.add_argument("--moved-speed-gain", type=float, default=1.0, help="--ppo: speed reward times this while arms or head are moved")
    for k, v in dict(iters=3000, envs=4096, steps=32, keep=6, warm=100, seed=1, log_every=25, save_every=250).items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=int, default=v)
    a = ap.parse_args()
    if a.to_onnx:
        to_onnx(a, {"gets_up_unasked": "1"})
    else:
        train(a)
