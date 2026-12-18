"""The shared starting point for a skill (issue #7). docs/adding_a_skill.md walks through using it.

A skill is one policy: one ONNX file the robot's runtime swaps in and out. Every skill for a robot
must read the same observation and write the same actions, and should be trained against the same
simulated robot (domain randomisation, sensor noise and delays, actuator model). This module gives a
skill all of that and nothing skill-specific:

    cfg = make_skill_env_cfg("microduck")       # or "soccat"
    cfg.rewards["my_goal"] = RewardTermCfg(...)  # what the skill is for (mdp.py's helpers)
    rl = make_skill_rl_cfg("microduck", "my_skill", symmetric=True)

What `make_skill_env_cfg` keeps, from the velocity recipe (`make_microduck_velocity_env_cfg`, or the
SoCCat version on top of it), so every skill stays in sync with the walking policy for free:
- the robot model, BAM actuators and the per-joint servo models (metal / plastic gears);
- domain randomisation (mass, CoM, friction, armature, encoder bias, IMU misalignment, pushes) and
  its CoM ramp curricula;
- observation noise and delays, the critic's privileged terms, the NaN guards;
- the observation layout: proprioception + the robot's command blocks (`robot/specs.py`);
- terminations: time out, fell over (tilt > 70 deg), NaN state;
- generic regularisers (BASE_REGULARIZERS): action rate, joint limits, self collisions, trunk
  angular velocity, angular momentum.

What it removes: every walking reward (velocity tracking, air time, feet terms, the walking pose
term, head / body pose tracking, upright) and every walking curriculum. A skill adds what it needs.

Commands: all blocks stay in the observation (the contract: slots are padded, never removed) and are
sampled in tiny ranges around zero, so their inputs stay alive and deployment can feed zeros
(`pad_commands`). A skill that USES a block widens its ranges again.
"""

from __future__ import annotations

from dataclasses import replace

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.velocity import mdp as velocity_mdp

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    VELOCITY_PUSH_INTERVAL_S,
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)
from mjlab_microduck.tasks.symmetry import SYMMETRY_CFG, with_symmetry

ROBOTS = ("microduck", "soccat")

# Rewards a skill starts with. Their weights are the walking policy's; slow, careful skills can weigh
# smoothness more, dynamic ones (rolls, jumps) should lower the motion-blockers (body_ang_vel,
# angular_momentum): see AGENTS.md "Regularizers come in two kinds".
BASE_REGULARIZERS = ("action_rate_l2", "dof_pos_limits", "self_collisions", "body_ang_vel", "angular_momentum")

# Curricula that only shape DR, kept for every skill.
BASE_CURRICULA = ("com_range", "head_com_range")

# Tiny sampling ranges for a command a skill doesn't use (the standup env's, proven on hardware).
PAD_TWIST = {"lin_vel_x": (-0.01, 0.01), "lin_vel_y": (-0.01, 0.01), "ang_vel_z": (-0.05, 0.05)}
PAD_POSE = 0.01  # rad / m, every head_pose and body_pose slot

# The mirror function of each robot's observation layout (tasks/symmetry.py).
MIRROR_FUNCS = {
    "microduck": SYMMETRY_CFG.data_augmentation_func,
    "soccat": "mjlab_microduck.tasks.symmetry.soccat_symmetry",
}


def make_skill_env_cfg(
    robot: str = "microduck",
    play: bool = False,
    robot_cfg=None,
    episode_length_s: float | None = None,
) -> ManagerBasedRlEnvCfg:
    """A skill's env cfg with the shared robot setup and no task rewards.

    robot: "microduck" or "soccat" (the SoCCat v1.4 model; for v1.5 or a variant pass `robot_cfg`).
    robot_cfg: replace the robot entity, e.g. a model with more collision geoms for a skill that
      touches the floor with more than its feet (MICRODUCK_STANDUP_ROBOT_CFG). Keep the joint names.
    episode_length_s: default 20 s (the velocity recipe's).
    """
    if robot == "microduck":
        cfg = make_microduck_velocity_env_cfg(play=play)
    elif robot == "soccat":
        from mjlab_microduck.tasks.soccat_velocity_env_cfg import make_soccat_velocity_env_cfg

        cfg = make_soccat_velocity_env_cfg(play=play)
    else:
        raise ValueError(f"robot must be one of {ROBOTS}, not {robot!r}")

    if robot_cfg is not None:
        cfg.scene.entities = {"robot": robot_cfg}
    if episode_length_s is not None:
        cfg.episode_length_s = episode_length_s

    for name in list(cfg.rewards):
        if name not in BASE_REGULARIZERS:
            del cfg.rewards[name]
    for name in list(cfg.curriculum):
        if name not in BASE_CURRICULA:
            del cfg.curriculum[name]

    # Play keeps the training push rate (the velocity recipe's play mode pushes every 0.5-1 s to
    # show off walking recovery).
    if "push_robot" in cfg.events:
        cfg.events["push_robot"].interval_range_s = VELOCITY_PUSH_INTERVAL_S

    pad_commands(cfg)
    return cfg


def pad_commands(cfg: ManagerBasedRlEnvCfg, blocks=("twist", "head_pose", "body_pose")) -> None:
    """Sample the given command blocks in tiny ranges around zero: kept in the observation, never
    exactly zero during training, ignored by the skill. Deployment feeds zeros."""
    if "twist" in blocks:
        twist = cfg.commands["twist"]
        twist.rel_standing_envs = 0.0
        twist.rel_heading_envs = 0.0
        twist.rel_turn_in_place_envs = 0.0
        twist.heading_command = False
        twist.ranges.heading = None
        twist.debug_vis = False
        for k, v in PAD_TWIST.items():
            setattr(twist.ranges, k, v)
    for name in ("head_pose", "body_pose"):
        if name in blocks:
            command = cfg.commands[name]
            command.ranges = tuple((-PAD_POSE, PAD_POSE) for _ in command.ranges)
            command.zero_command_prob = 0.0
    if "twist" in blocks and not isinstance(cfg.commands["twist"], microduck_mdp.VelocityCommandCommandOnlyCfg):
        cfg.commands["twist"] = microduck_mdp.VelocityCommandCommandOnlyCfg(**vars(cfg.commands["twist"]))


def upright_reward(weight: float = 2.0, std: float = math.sqrt(0.05)) -> RewardTermCfg:
    """Keep the trunk level: exp(-tilt^2 / std^2)-style, in [0, 1], positive weight. The walking
    policy's setting (2.0, std^2 = 0.05: a 4 deg lean costs ~0.19 per step). Both robots' trunk body
    is `trunk_base`. Leave it out for skills that rotate the trunk on purpose (rolls, getting up)."""
    return RewardTermCfg(func=velocity_mdp.upright, weight=weight,
                         params={"std": std, "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))})


def make_skill_rl_cfg(
    robot: str,
    experiment_name: str,
    symmetric: bool = False,
    max_iterations: int = 1000,
    **overrides,
) -> RslRlOnPolicyRunnerCfg:
    """The PPO runner cfg every skill starts from (the walking policy's network and PPO settings).

    experiment_name: the log folder and W&B run name; make it distinct per skill.
    symmetric: turn on the left-right mirror loss with this robot's mirror table. Only for skills
      with no preferred side (a crouch yes, a right-foot kick no).
    max_iterations: AGENTS.md budgets: simple episodic tricks ~1000 at 4096 envs, gaits 4000-6000.
    overrides: any other RslRlOnPolicyRunnerCfg field (e.g. save_interval).
    """
    if robot not in ROBOTS:
        raise ValueError(f"robot must be one of {ROBOTS}, not {robot!r}")
    rl = replace(MicroduckRlCfg, experiment_name=experiment_name, run_name=experiment_name,
                 max_iterations=max_iterations, **overrides)
    return with_symmetry(rl, MIRROR_FUNCS[robot]) if symmetric else rl
