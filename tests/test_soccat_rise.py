"""CPU checks of the SoCCat Rise task: spawns, assist force, potential, reward signs (run directly or with pytest)."""
import math

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks import soccat_rise_env_cfg as R

N = 64
PENALTIES = ("action_rate_l2", "body_ang_vel", "angular_momentum", "self_collisions", "gentle_rise", "dof_pos_limits",
             "height_stand_l1", "pose_stand_l1", "arrival_damping", "joint_torque_rate_l2")


def make(task="Mjlab-Rise-Flat-SoCCat-V15", seconds=0.5):
    cfg = load_env_cfg(task); cfg.scene.num_envs = N; cfg.seed = 0; cfg.episode_length_s = seconds
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 128)
    return ManagerBasedRlEnv(cfg=cfg, device="cpu")


def test_rise():
    env = make(); robot = env.scene["robot"]; d = env.sim.data
    obs, _ = env.reset()
    assert obs["actor"].shape == (N, 67)
    s = env._rise; b = s["bucket"]; ids = torch.arange(N)
    assert set(b.tolist()) == set(range(6)), b.bincount()
    # spawn heights and the forward sense of the spin: body-y rate > 0 raises a tipped-back trunk
    z = d.qpos[:, 2] - env.scene.terrain.env_origins[:, 2]
    assert (z > 0.05).all() and (z < 0.145).all(), z
    assert (d.qvel[b == 2, 4] >= 0).all() and d.qvel[b == 2, 4].max() > 2 and (d.qvel[b != 2, :6].abs() < 1e-6).all()
    up = lambda: R._cos_tilt(env)  # noqa: E731
    th0 = torch.asin((2 * (d.qpos[:, 3] * d.qpos[:, 5] - d.qpos[:, 6] * d.qpos[:, 4])).clamp(-1, 1))
    assert th0[b == 2].max() < 0.6 and th0[b == 4].min() > 1.0 and (up()[b == 1] > 0.9).all() and (up()[b >= 4].abs() < 0.5).all()
    # assist: 60% of the weight on unprobed hard starts, nothing elsewhere
    f = d.xfrc_applied[:, robot.indexing.body_ids][:, robot.body_names.index("trunk_base"), 2]
    want = 0.6 * R.WEIGHT_N * ((b >= R.HARD) & ~s["probe"])
    assert torch.allclose(f, want.to(f), atol=1e-4), (f, want)
    fast = (b == 2) & (d.qvel[:, 4] > 2.5); b0, up0 = b.clone(), up().clone()
    act = torch.zeros(N, env.action_manager.total_action_dim); sums = {}; bad = 0
    T = env.max_episode_length
    for t in range(2 * T + 2):
        obs, rew, *_ = env.step(act + 0.3 * torch.randn_like(act))
        assert torch.isfinite(rew).all() and torch.isfinite(obs["actor"]).all(), t
        bad = max(bad, float(d.qvel[:, :3].abs().max()))
        if t == 2: rose = (up() - up0)[fast & (th0 < -0.4)]; assert (rose > 0).all(), rose
        if t == 0: assert float(R._state(env)["phi"].abs().max()) <= 1.0001
        for k, v in zip(env.reward_manager.active_terms, env.reward_manager._step_reward.mean(0).tolist()):
            sums[k] = sums.get(k, 0.0) + v
    log = {k: v for k, v in env.extras["log"].items() if "rise" in k}
    for k in PENALTIES:
        if k in sums: assert sums[k] <= 1e-6, (k, sums[k])
    assert 0.0 < float(s["level"].mean()) <= 1.0 and float(s["level"].min()) < 1.0   # it adapts
    print("buckets", b0.bincount().tolist(), "| max root speed", round(bad, 2), "|", log)
    print({k: round(v / (2 * T + 2), 3) for k, v in sums.items()})
    env.close()


def test_noassist():
    env = make("Mjlab-Rise-Flat-SoCCat-V15-NoAssist"); env.reset()
    assert float(env.sim.data.xfrc_applied.abs().max()) == 0.0
    env.close()


def test_ppo_guards():
    """Two real learning iterations with a forced blow-up: the episode ends, rewards are clipped, the noise is capped."""
    from dataclasses import asdict

    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
    task = "Mjlab-Rise-Flat-SoCCat-V15"
    env = make(task, 5.0); rl = load_rl_cfg(task); assert rl.algorithm.entropy_coef == 0.002
    run = load_runner_cls(task)(RslRlVecEnvWrapper(env), asdict(rl), None, "cpu")
    seen = []; inner = run.alg.storage.add_transition
    run.alg.storage.add_transition = lambda t: (seen.append(t.rewards.abs().max().item()), inner(t))[1]
    with torch.no_grad():
        run.alg.actor.distribution.std_param.fill_(3.0)
    run.learn(1)
    assert run.alg.actor.distribution.std_param.max() <= 1.0
    env.sim.data.qvel[0, 4] = 5000.0
    assert R.blown_up(env)[0] and not R.blown_up(env)[1:].all()
    run.learn(1)
    assert all(math.isfinite(v) for v in seen) and max(seen) < 50, max(seen)   # the bound includes the time-out bootstrap
    env.close()


def test_firm():
    soft, firm = (load_env_cfg("Mjlab-Rise-Flat-SoCCat-V15" + x) for x in ("", "-Firm"))
    lag = lambda c: [(a.delay_min_lag * c.sim.mujoco.timestep, a.delay_max_lag * c.sim.mujoco.timestep)  # noqa: E731
                     for a in c.scene.entities["robot"].articulation.actuators]
    assert lag(soft) == lag(firm) and lag(firm)[0] == (0.015, 0.03)
    assert soft.sim.mujoco.timestep * soft.decimation == firm.sim.mujoco.timestep * firm.decimation == 0.02
    for c in (soft, firm):
        print({k: getattr(x, "history_length", None) for k, x in ((x.name, x) for x in c.scene.sensors)})
    env = make("Mjlab-Rise-Flat-SoCCat-V15-Firm", 2.0); env.reset(); m = env.sim.mj_model
    assert (abs(m.geom_solref[:, 0] - 0.006) < 1e-9).all() and abs(env.step_dt - 0.02) < 1e-9
    act = torch.zeros(N, env.action_manager.total_action_dim); worst = 0.0
    for _ in range(80):
        _, rew, *_ = env.step(act + 0.5 * torch.randn_like(act)); assert torch.isfinite(rew).all()
        n = int(env.sim.data.nacon[0]); worst = min(worst, float(env.sim.data.contact.dist[:n].min()) if n else 0.0)
    print("deepest contact mm", round(worst * 1000, 2), "| solref warp", float(env.sim.model.geom_solref.reshape(-1, 2)[0, 0]))
    env.close()


def test_strict():
    """No false self-contacts in the standing / sitting poses; the thigh-through-belly-plate pose does collide."""
    import mujoco

    from mjlab_microduck.robot.soccat_v15_constants import SOCCAT_V15_POSES
    env = make("Mjlab-Rise-Flat-SoCCat-V15-Strict"); m = env.sim.mj_model; d = mujoco.MjData(m)
    name = lambda g: m.geom(g).name.split("/")[-1]  # noqa: E731

    def self_contacts(legs):
        mujoco.mj_resetData(m, d); d.qpos[2] = 1.0; d.qpos[3:7] = (1, 0, 0, 0); d.qpos[7:17] = legs; mujoco.mj_forward(m, d)
        return {tuple(sorted((name(c.geom1), name(c.geom2)))) for c in d.contact[:d.ncon] if c.dist < -0.0005}
    stand = [0, 0, -.4579, -.0049, .453, 0, 0, .4579, .0049, -.453]
    for legs in (stand, SOCCAT_V15_POSES["crouch_sit"], SOCCAT_V15_POSES["rump_sit"]):
        assert not self_contacts(legs), self_contacts(legs)
    assert ("BPLATE", "leg_L_HAUNCH") in self_contacts([-.5, .39, -.96] + [0] * 7)
    env.close()


def test_gentle():
    """Impact sensors: lying still is free, a 0.25 m head-first drop is not; weights are penalties."""
    from mjlab_microduck.tasks.soccat_rise_env_cfg import IMPACTS, impact_excess
    env = make("Mjlab-Rise-Flat-SoCCat-V15-Gentle", seconds=5.0); robot = env.scene["robot"]
    assert all(w < 0 for _, _, w in IMPACTS.values())
    env.reset(); med = []
    for z, hit in ((0.07, False), (0.45, True)):
        st = robot.data.default_root_state.clone(); st[:, :2] = env.scene.env_origins[:, :2]; st[:, 2] = z
        st[:, 3:7] = torch.tensor([0.7071, 0, 0.7071, 0]); st[:, 7:] = 0
        if hit: st[:, 3:7] = torch.tensor([0.26, 0, 0.9656, 0])     # 150 deg nose-down: lands on the head
        robot.write_root_state_to_sim(st); robot.write_joint_state_to_sim(robot.data.default_joint_pos, 0 * robot.data.joint_vel)
        env.sim.data.xfrc_applied[:] = 0.0                          # no training lift
        pk = torch.zeros(env.num_envs)
        for _ in range(25):
            env.step(torch.zeros(env.num_envs, 16)); pk = torch.maximum(pk, impact_excess(env, "head_floor", 15.0).cpu())
        print("drop from", z, "head excess N", pk.round().int().tolist())
        med.append(pk.median().item()); assert not hit or (pk > 0).float().mean() > 0.9, pk
    assert med[1] > 2 * med[0] + 20, med
    env.close()


if __name__ == "__main__":
    import sys
    {"a": test_rise, "b": test_noassist, "c": test_ppo_guards, "d": test_firm, "e": test_strict, "f": test_gentle}[sys.argv[1]](); print("PASS", sys.argv[1])
