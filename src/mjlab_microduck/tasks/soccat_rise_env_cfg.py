"""SoCCat v1.5 Rise: rock from the rump (or from lying) onto the feet with momentum, then stand.

Why a new task: the StandUp recipe (soccat_skills_env_cfg) got up 0% of the time, and neither did two open-loop
searches. Static analysis (scripts/soccat_static_feasibility.py): with the trunk 60-70 mm up the CoM is ~60 mm behind
the feet whatever the arms do, so there is no slow path from the rump sit (61 mm) to the lowest holdable crouch
(~75 mm). The rise needs forward momentum. StandUp never spawned that phase, and taxed body rotation.

Kept from StandUp: robot, 68-D observations, actions, DR, goal rewards (so policies are interchangeable and
scripts/soccat_skills_eval.py applies). Changed:
- Spawns: a bank of mid-rock states (rock_bank.npz) with forward pitch rate (reverse curriculum, as microduck's
  roulade), the settled rump sit, lying, crouch, stand.
- Assist: a constant upward force on the trunk, up to ASSIST_MAX of the weight, per env; it shrinks when that env ends
  a hard episode standing and grows when it does not. PROBE_PROB of the hard episodes get none: the
  Curriculum/rise/*_noassist values are the real success rates.
- Shaping: paid differences of a potential (CoM over the feet + uprightness x height); rocking in place nets zero.
  Replaces com_upward_velocity, which bouncing can farm.
- Motion blockers near zero; action-rate ramp delayed until after discovery; no pushes during discovery.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import torch
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg, TerminationTermCfg

from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_microduck.robot.soccat_v15_constants import (
    SOCCAT_V15_DIR, SOCCAT_V15_MASS_KG, SOCCAT_V15_STRICT_COLLISION, SOCCAT_V15_POSE_PITCH, SOCCAT_V15_POSE_Z, SOCCAT_V15_POSES)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.soccat_mimic import ramp_weights
from mjlab_microduck.tasks.soccat_power import add_power_costs
from mjlab_microduck.tasks.soccat_skills_env_cfg import make_soccat_standup_env_cfg

STAND_Z = SOCCAT_V15_POSE_Z["stand"]
BUCKETS = ("stand", "crouch", "rock", "rump", "face_down", "face_up")
HARD = 2                                   # buckets >= HARD get the assist
BUCKET_PROBS = (0.08, 0.10, 0.36, 0.20, 0.13, 0.13)
OMEGA_MAX = 6.0                            # rad/s, forward pitch rate of rock spawns (uniform from 0)
ASSIST_MAX, PROBE_PROB = 0.6, 0.25
# Bend of the 4 tail pitch joints (rad) by trunk pitch, so the cable spawns clear of the floor and the body. Straight,
# it spawned up to 13 cm under the floor and the firm contacts whipped it out (22% of episodes blew up).
TAIL_PITCH_EDGES = (-0.85, -0.65, -0.55, -0.25, -0.15, -0.05, 0.15)
TAIL_BEND = (-1.2, 1.1, 0.9, 0.7, 0.35, 0.25, 0.2, 0.0)
WEIGHT_N = SOCCAT_V15_MASS_KG * 9.81


def _state(env):
    if not hasattr(env, "_rise"):
        n, dev = env.num_envs, env.device
        b = np.load(SOCCAT_V15_DIR / "rock_bank.npz")
        env._rise = dict(
            bank={k: torch.as_tensor(b[k], dtype=torch.float32, device=dev) for k in b.files},
            bucket=torch.zeros(n, dtype=torch.long, device=dev), probe=torch.zeros(n, dtype=torch.bool, device=dev),
            level=torch.ones(n, device=dev), phi=torch.zeros(n, device=dev),
            ema={k: float("nan") for k in BUCKETS[HARD:]})
    return env._rise


def _height(env):
    return torch.nan_to_num(env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0)


def _cos_tilt(env):
    q = env.scene["robot"].data.root_link_quat_w
    return torch.nan_to_num(1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2), nan=-1.0)


def reset_rise_state(env, env_ids, bucket_probs=BUCKET_PROBS, omega_max=OMEGA_MAX, assist_max=ASSIST_MAX,
                     probe_prob=PROBE_PROB, joint_noise=0.05, tilt_noise=0.08):
    if env_ids is None or len(env_ids) == 0:
        return
    s = _state(env); ids = env_ids.to(env.device, dtype=torch.long); n = len(ids); dev = env.device
    robot = env.scene["robot"]; d = env.sim.data
    rnd = lambda lo, hi: lo + (hi - lo) * torch.rand(n, device=dev)  # noqa: E731
    b = torch.multinomial(torch.tensor(bucket_probs, device=dev), n, replacement=True)
    cols = torch.tensor([7 + j for j in microduck_mdp._servo_joint_ids(env, robot)], device=dev)
    q = d.qpos[ids][:, cols].clone()                       # HOME, from reset_robot_joints
    pitch, roll = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    z = STAND_Z + rnd(0.0, 0.008)
    vel = torch.zeros(n, 3, device=dev)                    # body-x, z, pitch rate
    for name, i in (("crouch_sit", 1), ("rump_sit", 3)):
        m = b == i
        q[m, :10] = torch.tensor(SOCCAT_V15_POSES[name], device=dev)
        pitch[m] = SOCCAT_V15_POSE_PITCH[name]; z[m] = SOCCAT_V15_POSE_Z[name] + 0.004
    m = b == 2
    if m.any():
        k = torch.randint(len(s["bank"]["z"]), (int(m.sum()),), device=dev); bank = s["bank"]
        q[m], pitch[m], z[m] = bank["q"][k], bank["pitch"][k], bank["z"][k]
        w = rnd(0.0, omega_max)[m]; c = bank["contact"][k]
        vel[m] = torch.stack([w * c[:, 1], -w * c[:, 0], w], 1)   # rotation about the floor contact
    lying = b >= 4
    pitch[b == 4], pitch[b == 5] = math.pi / 2, -math.pi / 2
    z[lying] = rnd(0.07, 0.11)[lying]
    q = q + joint_noise * torch.randn_like(q)
    lim = robot.data.joint_pos_limits[ids][:, cols - 7]
    q = torch.maximum(torch.minimum(q, lim[..., 1]), lim[..., 0])
    noisy = b != 2                                          # bank states are placed exactly on the floor
    pitch = pitch + tilt_noise * torch.randn(n, device=dev) * noisy
    roll = roll + 0.5 * tilt_noise * torch.randn(n, device=dev) * noisy
    yaw = rnd(-math.pi, math.pi)
    # lying: random roll about the spine (body z), so some starts are partly on the side
    spine = rnd(-math.pi / 2, math.pi / 2) * (b == 5)
    cr, sr, cp, sp, cy, sy = (f(x / 2) for x in (roll, pitch, yaw) for f in (torch.cos, torch.sin))
    quat = torch.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                        cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], 1)
    ct, st = torch.cos(spine / 2), torch.sin(spine / 2); w, x, y, zz = quat.unbind(1)
    quat = torch.stack([w * ct - zz * st, x * ct + y * st, y * ct - x * st, w * st + zz * ct], 1)
    d.qpos[ids, 2] = z + microduck_mdp._env_origin_z(env, ids)
    d.qpos[ids, 3:7] = quat
    d.qpos[ids[:, None], cols[None]] = q
    tails = [7 + i for i, nm in enumerate(robot.joint_names) if nm.startswith("passive_tail")]
    bend = torch.tensor(TAIL_BEND, device=dev)[torch.bucketize(pitch, torch.tensor(TAIL_PITCH_EDGES, device=dev))]
    for c in tails:
        d.qpos[ids, c] = bend if robot.joint_names[c - 7].endswith("_pitch") else 0.0
    d.qvel[ids] = 0.0
    d.qvel[ids, 0], d.qvel[ids, 1] = vel[:, 0] * torch.cos(yaw), vel[:, 0] * torch.sin(yaw)
    d.qvel[ids, 2], d.qvel[ids, 4] = vel[:, 1], vel[:, 2]
    s["bucket"][ids] = b
    s["probe"][ids] = torch.rand(n, device=dev) < probe_prob
    f = torch.zeros(n, 1, 3, device=dev)
    f[:, 0, 2] = assist_max * WEIGHT_N * s["level"][ids] * ((b >= HARD) & ~s["probe"][ids])
    robot.write_external_wrench_to_sim(f, torch.zeros_like(f), env_ids=ids, body_ids=[robot.body_names.index("trunk_base")])


def rise_assist(env, env_ids, down=0.05, up=0.025, max_tilt_deg=25.0, min_z=0.85 * STAND_Z):
    """Runs before each reset, on the final state of the finished episodes: adapt the assist, log success rates."""
    s = _state(env)
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None or isinstance(env_ids, slice) else env_ids.long()
    blown = env.termination_manager.get_term("blown_up")[ids]
    ids = ids[(env.episode_length_buf[ids] >= 0.9 * env.max_episode_length) | blown]   # full episodes, or blown up = failed
    if len(ids):
        ok = ~env.termination_manager.get_term("blown_up")[ids] & (_cos_tilt(env)[ids] > math.cos(math.radians(max_tilt_deg))) & (_height(env)[ids] > min_z)
        b, probe = s["bucket"][ids], s["probe"][ids]
        helped = (b >= HARD) & ~probe
        s["level"][ids] = torch.where(helped, (s["level"][ids] + torch.where(ok, -down, up)).clamp(0.0, 1.0), s["level"][ids])
        for i, name in enumerate(BUCKETS[HARD:], HARD):
            m = (b == i) & probe
            if m.any():
                v, old, a = float(ok[m].float().mean()), s["ema"][name], min(1.0, 0.02 * int(m.sum()))
                s["ema"][name] = v if math.isnan(old) else (1 - a) * old + a * v
    out = {f"{k}_noassist": (0.0 if math.isnan(v) else v) for k, v in s["ema"].items()}
    return out | {"assist_level": float(s["level"].mean())}


def rise_potential(env, reach=0.12):
    """Paid change of the potential, per second (the reward manager multiplies by dt)."""
    s = _state(env); robot = env.scene["robot"]
    feet = robot.data.body_link_pos_w[:, [robot.body_names.index(f"{x}_ankle") for x in ("left", "right")], :2].mean(1)
    com = env.sim.data.subtree_com[:, robot.indexing.root_body_id, :2]
    off = (torch.nan_to_num(com - feet, nan=reach)).norm(dim=-1).clamp(max=reach) / reach
    phi = -off + _cos_tilt(env).clamp(min=0.0) * (_height(env) / STAND_Z).clamp(0.0, 1.0)
    diff = torch.where(env.episode_length_buf <= 1, torch.zeros_like(phi), phi - s["phi"])
    s["phi"] = phi.clone()
    return diff / env.step_dt


def blown_up(env, max_lin=8.0, max_ang=60.0, max_joint=150.0):
    """Solver blow-ups (finite but absurd velocities): reset before they reach the observation normalizer."""
    v = env.sim.data.qvel                                   # free joint first (the robot is the only entity)
    ok = ((v[:, :3].norm(dim=-1) < max_lin) & (v[:, 3:6].norm(dim=-1) < max_ang)
          & (v[:, 6:].abs().amax(-1) < max_joint))
    return ~ok                                              # NaN compares False, so it is caught too


def stabilise_ppo(alg, max_std=1.0, max_reward=1.0):
    """Cap the action noise and the per-step reward. Run 1361878: with the light action-rate penalty the entropy bonus
    drove the noise 1.0 -> 2.3 and success collapsed; one blow-up (step reward < -1e4) wrecked the critic."""
    update, step = alg.update, alg.process_env_step

    def capped_update(*a, **k):
        out = update(*a, **k)
        with torch.no_grad():
            alg.actor.distribution.std_param.clamp_(0.02, max_std)
        return out

    alg.update = capped_update
    alg.process_env_step = lambda obs, rewards, dones, extras: step(
        obs, rewards.clamp(-max_reward, max_reward), dones, extras)


def firm_contacts(cfg, timeconst=0.006, substeps=2):
    """Firm floor and body contacts. With the default soft ones (20 ms) the first get-up policy (run 1361879, "100%")
    pushed its arms 15-20 mm INTO the floor; with firm contacts it got up 15-30% of the time. MuJoCo needs
    timeconst >= 2 x timestep, so the physics step is divided by `substeps`; the control rate and the motor delay
    in milliseconds stay the same."""
    inner = cfg.scene.spec_fn

    def spec_fn(spec):
        if inner is not None:
            inner(spec)
        for g in spec.geoms:
            g.solref[:] = (timeconst, 1.0)
            g.solimp[:3] = (0.95, 0.99, 0.001)

    cfg.scene.spec_fn = spec_fn
    cfg.sim.mujoco.timestep /= substeps
    assert timeconst >= 2 * cfg.sim.mujoco.timestep
    cfg.decimation *= substeps
    robot = cfg.scene.entities["robot"]                     # shared between tasks: replace, never mutate
    acts = tuple(replace(a, delay_min_lag=a.delay_min_lag * substeps, delay_max_lag=a.delay_max_lag * substeps)
                 for a in robot.articulation.actuators)
    cfg.scene.entities = {**cfg.scene.entities, "robot": replace(robot, articulation=replace(robot.articulation, actuators=acts))}
    return cfg


# Gentle: peak floor force per control step, over all physics substeps, beyond a free amount (N). The Strict policies land
# with 130-240 N on the head and ~145 N on the arms (the robot weighs 9 N). Reward per step = weight x excess N x 0.02 s.
# Arms at -0.35 moved the load from the head (170 -> 50 N) to the arms (150 -> 200 N); a plain fall gives ~180 / 200 N.
# Sized against ~6 points per second of standing: a 60 N head hit costs about what 0.1 s of hurry earns, 100+ N hits more.
IMPACTS = {"head": (("head_pitch",), 15.0, -0.6), "arms": ((".*_shoulder_roll",), 30.0, -0.8),
           "trunk": (("trunk_base",), 40.0, -0.35)}


def impact_excess(env, sensor_name: str, free: float):
    f = env.scene[sensor_name].data.force_history            # [B, bodies, substeps, 3]
    peak = torch.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0).norm(dim=-1).amax(dim=2)
    return (peak - free).clamp(min=0.0, max=300.0).sum(dim=1)


def make_soccat_rise_env_cfg(play: bool = False, assist: bool = True, firm: bool = False,
                             strict: bool = False, gentle: bool = False):
    cfg = make_soccat_standup_env_cfg(play=play)
    cfg.curriculum.pop("ground_state_mix", None)
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 100)   # pooled per env; ~65 contacts lying, and most envs start low
    cfg.events["set_ground_state"] = EventTermCfg(
        func=reset_rise_state, mode="reset", params={"assist_max": ASSIST_MAX if assist and not play else 0.0})
    cfg.curriculum["rise"] = CurriculumTermCfg(func=rise_assist, params={})
    cfg.terminations["blown_up"] = TerminationTermCfg(func=blown_up, time_out=False, params={})
    cfg.rewards.pop("com_upward_velocity")
    cfg.rewards["rise_potential"] = RewardTermCfg(func=rise_potential, weight=5.0, params={})
    cfg.rewards["body_ang_vel"].weight = -0.002
    cfg.rewards["angular_momentum"].weight = -0.001
    cfg.rewards["self_collisions"].weight = -0.1
    cfg.rewards["gentle_rise"].weight = 0.001            # self-negating: positive weight = penalty
    cfg.rewards["action_rate_l2"].weight = -0.02
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": s * 24, "weight": w} for s, w in ((0, -0.02), (2000, -0.05), (3000, -0.1), (4000, -0.2), (5000, -0.4))]
    for st, it in zip(cfg.curriculum["push_magnitude"].params["push_stages"], (0, 3500, 4500)):
        st["step"] = it * 24
    add_power_costs(cfg, start=3000, play=play)              # the rise needs a burst: learn it first, then make it cheaper
    if strict:                                               # thighs, brackets and tail plug cannot pass through the body
        cfg.scene.entities = {**cfg.scene.entities, "robot": replace(
            cfg.scene.entities["robot"], collisions=(SOCCAT_V15_STRICT_COLLISION,))}
    cfg = firm_contacts(cfg) if firm else cfg
    if gentle:
        sensors = []
        for name, (bodies, free, w) in IMPACTS.items():
            sensors.append(ContactSensorCfg(
                name=f"{name}_floor", primary=ContactMatch(mode="body", pattern=bodies, entity="robot"),
                secondary=ContactMatch(mode="body", pattern="terrain"), fields=("force",), reduce="netforce",
                num_slots=1, history_length=cfg.decimation))
            cfg.rewards[f"impact_{name}"] = RewardTermCfg(
                func=impact_excess, weight=w, params={"sensor_name": f"{name}_floor", "free": free})
        cfg.scene.sensors = (*cfg.scene.sensors, *sensors)
        if not play:
            cfg.curriculum["gentle"] = CurriculumTermCfg(func=ramp_weights, params={
                "terms": {f"impact_{n}": w for n, (_, _, w) in IMPACTS.items()}, "start": 50 * 24, "steps": 400 * 24})
    return cfg
