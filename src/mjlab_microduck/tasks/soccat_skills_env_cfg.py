"""SoCCat v1.5 skills beyond walking: sit <-> stand (two sit poses) and getting up from lying.

Both are microduck's tasks, adapted rather than rewritten: what microduck learnt about these skills lives
in its reward stacks, spawn mixes and curricula (microduck_sitstand_env_cfg.py, microduck_standup_env_cfg.py,
and their module docstrings for the lessons). The builders below call microduck's and change only what the
robot forces:

- Robot: SOCCAT_V15_GROUND_ROBOT_CFG (floor-contact hull per outer part + a small self-collision layer,
  modelled on microduck's robot_groundcontact.xml). BAM XL330 at P gain 400, plastic gears.
- Joint layout: SoCCat's policy order is legs 0-9 (left 0-4, right 5-9), neck_yaw 10, head_pitch 11,
  arms 12-15; microduck's legs are 0-4 and 9-13 with a 4-joint neck at 5-8. Every leg-index parameter is
  re-pointed; the 4-joint head-pose tracking is dropped (as in soccat_velocity_env_cfg). The head and the
  arms are held at their rest pose (0) by the goal score, and are otherwise free: the arms may push off the
  floor while getting up.
- Poses and heights: SoCCat's own, measured (soccat_v15_constants.SOCCAT_V15_POSES / _POSE_Z / _POSE_PITCH).
- Sitting is not always upright: robot.yaml's rump sit tips the body back ~24 deg onto the back shell and
  heels, and the crouch sit settles ~13 deg nose-down. The sit task's uprightness terms (goal score,
  stillness gate, linear upright floor) are therefore measured against a target trunk pitch that slews with
  the posture command, instead of against vertical.

Tasks (registered in tasks/__init__.py):
- Mjlab-SitStand-Flat-SoCCat-V15-Crouch: sit flag 0 = stand, 1 = crouch sit (paws flat).
- Mjlab-SitStand-Flat-SoCCat-V15-Rump: sit flag 0 = stand, 1 = rump sit (on the back shell and heels).
- Mjlab-StandUp-Flat-SoCCat-V15: get up from face-down, face-up, the side or the crouch sit; hold the stand.

Actor observation: SoCCat's 68 inputs (soccat_commands.py). Sit/stand reads its flag from the `posture`
block (microduck's reads it from the twist's vx); the get-up uses no command block.
"""

from __future__ import annotations

import math

import torch
from mjlab.managers import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.robot.soccat_v15_constants import (
    SOCCAT_V15_GROUND_ROBOT_CFG,
    SOCCAT_V15_POSE_PITCH,
    SOCCAT_V15_POSE_Z,
    SOCCAT_V15_POSES,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import microduck_sitstand_env_cfg as md_sit
from mjlab_microduck.tasks import microduck_standup_env_cfg as md_up
from mjlab_microduck.tasks.soccat_commands import apply_soccat_commands, use_posture_command
from mjlab_microduck.tasks.soccat_power import add_power_costs

SC_LEGS = list(range(10))
SC_REST = list(range(10, 16))  # neck_yaw, head_pitch, 4 arm joints: rest pose 0
SC_ALL = list(range(16))
SOCCAT_HEAD_BODY_NAMES = ("neck_yaw", "head_pitch")
_MD_LEGS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]

# Terms tied to microduck's 4-joint neck (head-pose tracking and its bias, neck strain, head-command jerks).
_DROP_REWARDS = ("head_pose_tracking", "head_pose_bias", "neck_strain_leaned", "upright_while_tall")
_DROP_EVENTS = ("seated_head_jerk",)
_DROP_CURRICULA = ("head_pose_range", "head_pose_bias_weight", "seated_head_jerk_prob")

STAND_Z = SOCCAT_V15_POSE_Z["stand"]


def _leg_overrides(pose: str) -> dict[int, float]:
    return {i: float(v) for i, v in enumerate(SOCCAT_V15_POSES[pose])}


# ---------------------------------------------------------------------------------------------------------
# Reward terms: uprightness against a target trunk pitch that follows the posture blend.
# ---------------------------------------------------------------------------------------------------------
def _target_cos(env, command_name: str, stand_pitch: float, sit_pitch: float, asset) -> torch.Tensor:
    """cos(angle between the trunk's up axis and the target up axis) for the slewed posture target.
    Target trunk: pitched by p about its own y axis, so gravity in the body frame is (sin p, 0, -cos p)."""
    blend = microduck_mdp._posture_blend(env, command_name)
    p = stand_pitch + blend * (sit_pitch - stand_pitch)
    g = torch.nan_to_num(asset.data.projected_gravity_b, nan=0.0)
    return g[:, 0] * torch.sin(p) - g[:, 2] * torch.cos(p)


def posture_upright_linear(env, command_name: str, stand_pitch: float, sit_pitch: float,
                           asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """body_upright_linear against the commanded posture's trunk pitch: +1 at the target, 0 at 90 deg off."""
    return _target_cos(env, command_name, stand_pitch, sit_pitch, env.scene[asset_cfg.name])


def posture_composite_pitched(env, command_name: str, sit_overrides: dict, joint_indices: list, rest_indices: list,
                              sit_z: float, stand_z: float, stand_pitch: float, sit_pitch: float,
                              height_std: float = 0.03, upright_std: float = 0.40, pose_std: float = 0.40,
                              rest_std: float = 0.40,
                              asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """microduck_mdp.posture_composite with the upright factor measured against the target pitch, and the head
    factor replaced by a rest factor on SoCCat's head and arm joints (target: their default, 0)."""
    asset = env.scene[asset_cfg.name]
    _, target = microduck_mdp._posture_targets(env, asset, command_name, sit_overrides)
    target_z, z = microduck_mdp._posture_height(env, command_name, sit_z, stand_z)
    height = torch.exp(-((z - target_z) / height_std) ** 2)
    tilt_sq = 1.0 - _target_cos(env, command_name, stand_pitch, sit_pitch, asset)  # = 2(qx^2+qy^2) when target is vertical
    upright = torch.exp(-tilt_sq / upright_std**2)
    q = microduck_mdp._servo_joint_pos(env, asset)
    pose = torch.exp(-((q[:, joint_indices] - target[:, joint_indices]) ** 2).mean(-1) / pose_std**2)
    rest = torch.exp(-((q[:, rest_indices] - target[:, rest_indices]) ** 2).mean(-1) / rest_std**2)
    return height * upright * pose * rest


def posture_stillness_pitched(env, command_name: str, sit_z: float, stand_z: float, stand_pitch: float,
                              sit_pitch: float, band_full: float = 0.012, band_zero: float = 0.03,
                              vel_std: float = 0.05, tilt_full_deg: float = 25.0, tilt_zero_deg: float = 60.0,
                              asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """microduck_mdp.posture_stillness with the tilt gate measured against the target pitch."""
    asset = env.scene[asset_cfg.name]
    target_z, z = microduck_mdp._posture_height(env, command_name, sit_z, stand_z)
    v = torch.nan_to_num(asset.data.root_link_lin_vel_w, nan=0.0).norm(dim=-1)
    flag = env.command_manager.get_command(command_name)[:, 0]
    ramp_done = ((flag - microduck_mdp._posture_blend(env, command_name)).abs() < 0.02).float()
    t = torch.clamp((band_zero - torch.abs(z - target_z)) / max(band_zero - band_full, 1e-6), 0.0, 1.0)
    z_gate = t * t * (3.0 - 2.0 * t)
    cos_full, cos_zero = math.cos(math.radians(tilt_full_deg)), math.cos(math.radians(tilt_zero_deg))
    u = torch.clamp((_target_cos(env, command_name, stand_pitch, sit_pitch, asset) - cos_zero)
                    / max(cos_full - cos_zero, 1e-6), 0.0, 1.0)
    return torch.exp(-((v / vel_std) ** 2)) * z_gate * (u * u * (3.0 - 2.0 * u)) * ramp_done


# ---------------------------------------------------------------------------------------------------------
# Shared SoCCat adaptation of a microduck ground-contact cfg.
# ---------------------------------------------------------------------------------------------------------
def _soccatify(cfg) -> None:
    cfg.scene.entities = {"robot": SOCCAT_V15_GROUND_ROBOT_CFG}
    apply_soccat_commands(cfg)
    for name in _DROP_REWARDS:
        cfg.rewards.pop(name, None)
    for name in _DROP_EVENTS:
        cfg.events.pop(name, None)
    for name in list(cfg.curriculum):
        p = cfg.curriculum[name].params
        if name in _DROP_CURRICULA or p.get("reward_name") in _DROP_REWARDS or p.get("event_name") in _DROP_EVENTS:
            del cfg.curriculum[name]
    for term in list(cfg.rewards.values()) + list(cfg.events.values()):
        p = term.params
        if p.get("joint_indices") == _MD_LEGS:
            p["joint_indices"] = SC_LEGS
        if "head_std" in p:
            p["head_std"] = None
    if "randomize_head_com" in cfg.events:
        cfg.events["randomize_head_com"].params["asset_cfg"] = SceneEntityCfg("robot", body_names=SOCCAT_HEAD_BODY_NAMES)
    cfg.events["reset_base"].params["pose_range"]["z"] = (STAND_Z, STAND_Z + 0.008)
    # Every reward term must be a cost (<= 0 weight) or a bounded positive score; nothing else changes here.


# ---------------------------------------------------------------------------------------------------------
# Sit <-> stand
# ---------------------------------------------------------------------------------------------------------
def make_soccat_sitstand_env_cfg(sit_pose: str = "crouch_sit", play: bool = False):
    """microduck's SitStand task on SoCCat, with SIT = robot.yaml's crouch_sit or rump_sit."""
    cfg = md_sit.make_microduck_sitstand_env_cfg(play=play)
    _soccatify(cfg)
    sit = _leg_overrides(sit_pose)
    sit_z, stand_z = SOCCAT_V15_POSE_Z[sit_pose], STAND_Z
    sit_p, stand_p = SOCCAT_V15_POSE_PITCH[sit_pose], SOCCAT_V15_POSE_PITCH["stand"]

    for term in cfg.rewards.values():
        p = term.params
        if "sit_overrides" in p:
            p["sit_overrides"] = sit
        if "sit_z" in p:
            p["sit_z"], p["stand_z"] = sit_z, stand_z
    use_posture_command(cfg)
    cmd = cfg.commands["posture"]
    cmd.sit_z, cmd.stand_z = sit_z, stand_z

    # Uprightness against the slewed target pitch (see module docstring).
    old = cfg.rewards["posture_composite"]
    cfg.rewards["posture_composite"] = RewardTermCfg(
        func=posture_composite_pitched, weight=old.weight,
        params={"command_name": "posture", "sit_overrides": sit, "joint_indices": SC_LEGS, "rest_indices": SC_REST,
                "sit_z": sit_z, "stand_z": stand_z, "stand_pitch": stand_p, "sit_pitch": sit_p,
                "height_std": old.params["height_std"], "upright_std": old.params["upright_std"],
                "pose_std": old.params["pose_std"], "rest_std": 0.40})
    old = cfg.rewards["posture_stillness"]
    cfg.rewards["posture_stillness"] = RewardTermCfg(
        func=posture_stillness_pitched, weight=old.weight,
        params={**{k: v for k, v in old.params.items() if k != "command_name"}, "command_name": "posture",
                "stand_pitch": stand_p, "sit_pitch": sit_p})
    old = cfg.rewards["upright_linear"]
    cfg.rewards["upright_linear"] = RewardTermCfg(
        func=posture_upright_linear, weight=old.weight,
        params={"command_name": "posture", "stand_pitch": stand_p, "sit_pitch": sit_p})

    # Seated spawns: the sit pose's legs, upright trunk a little above the rest height (the rump sit tips
    # back onto the shell within ~0.5 s of the reset).
    gs = cfg.events["set_ground_state"].params
    gs["sitting_joint_overrides"] = sit
    gs["sitting_z_min"], gs["sitting_z_max"] = sit_z + 0.003, sit_z + 0.015
    gs["standing_z_min"], gs["standing_z_max"] = stand_z, stand_z + 0.008
    add_power_costs(cfg, start=1500, play=play)
    return cfg


# ---------------------------------------------------------------------------------------------------------
# Get up
# ---------------------------------------------------------------------------------------------------------
def make_soccat_standup_env_cfg(play: bool = False):
    """microduck's StandUp task on SoCCat: get up from face-down / face-up / side / crouch sit, hold the stand.
    microduck's spawn-mix curriculum (stand and sit first, face-down from iteration 600, face-up last) is the
    built-in reverse curriculum; body-pose control is off (obs slot padded)."""
    saved = md_up.ENABLE_BODY_CONTROL
    md_up.ENABLE_BODY_CONTROL = False
    try:
        cfg = md_up.make_microduck_standup_env_cfg(play=play)
    finally:
        md_up.ENABLE_BODY_CONTROL = saved
    _soccatify(cfg)
    crouch = _leg_overrides("crouch_sit")
    sit_z = SOCCAT_V15_POSE_Z["crouch_sit"]
    assert md_up.STAND_Z == 0.115
    for term in cfg.rewards.values():
        p = term.params
        for k in ("target_height", "nominal_height"):
            if p.get(k) == md_up.STAND_Z:
                p[k] = STAND_Z
        # Height bands defined relative to microduck's stand (0.115 m): same offsets below SoCCat's stand.
        for k in ("height_low", "height_high"):
            if k in p:
                p[k] = round(p[k] + (STAND_Z - md_up.STAND_Z), 4)
        if "max_height" in p:
            p["max_height"] = STAND_Z + 0.008
    # The goal score also wants the head and arms back at rest (the arms may push off the floor on the way).
    cfg.rewards["standing_composite"].params["joint_indices"] = SC_ALL
    gs = cfg.events["set_ground_state"].params
    gs["sitting_joint_overrides"] = crouch
    gs["sitting_z_min"], gs["sitting_z_max"] = sit_z, sit_z + 0.02
    gs["standing_z_min"], gs["standing_z_max"] = STAND_Z, STAND_Z + 0.008
    gs["prone_z_min"], gs["prone_z_max"] = 0.07, 0.11  # SoCCat lies with its trunk ~60-70 mm up
    add_power_costs(cfg, start=2500, play=play)    # after face-up, the last spawn, has come in
    return cfg
