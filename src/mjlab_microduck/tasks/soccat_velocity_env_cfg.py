"""SoCCat velocity (walking) environment (PROTOTYPE).

The microduck velocity recipe (rewards, DR, curricula, observation noise and delays, PPO settings)
applied to the SoCCat v1.4 model, changing only what the robot forces:

- Robot: SOCCAT_WALK_ROBOT_CFG (16 joints, feet-only floor contact, BAM XL330 actuators).
  Foot geoms/sites, trunk and IMU names already match microduck's, so the feet sensors,
  foot-friction DR and foot rewards carry over as is.
- Head: microduck tracks a 4-D head-pose command on 4 head joints; SoCCat has 2 (neck_yaw,
  head_pitch). head_pose_tracking, head_pose_bias and their curricula are removed. The head_pose
  command and its observation stay (4 tiny-range values), so the command block keeps microduck's
  13-D shape [twist 3, head 4, body 6] until #7 fixes SoCCat's layout.
- Pose reward: covers every servo joint, so head and arms are held near STAND (the arms swing a
  little while walking), where microduck left the head to the head-pose reward.
- Head CoM DR: applied to SoCCat's neck_yaw and head_pitch bodies.

Actor observation: 6 (IMU) + 3 x 16 (joint pos, vel, last action) + 13 (commands) = 67.
"""

from dataclasses import replace

from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.robot.soccat_constants import SOCCAT_WALK_ROBOT_CFG
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)

SOCCAT_HEAD_BODY_NAMES = ("neck_yaw", "head_pitch")


def make_soccat_velocity_env_cfg(play: bool = False, rough: bool = False):
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)

    cfg.scene.entities = {"robot": SOCCAT_WALK_ROBOT_CFG}

    # Head: no 4-joint head-pose tracking on a 2-joint neck.
    for name in ("head_pose_tracking", "head_pose_bias"):
        cfg.rewards.pop(name, None)
    for name in ("head_pose_range", "head_pose_bias_weight"):
        cfg.curriculum.pop(name, None)

    # Pose reward over all servo joints: legs as microduck, plus head and arms held near STAND.
    pose = cfg.rewards["pose"]
    pose.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    upper_standing = {r"neck_yaw|head_pitch": 0.2, r".*shoulder.*": 0.2}
    upper_walking = {r"neck_yaw|head_pitch": 0.3, r".*shoulder.*": 0.4}
    pose.params["std_standing"] = {**pose.params["std_standing"], **upper_standing}
    pose.params["std_walking"] = {**pose.params["std_walking"], **upper_walking}
    pose.params["std_running"] = {**pose.params["std_running"], **upper_walking}

    if "randomize_head_com" in cfg.events:
        cfg.events["randomize_head_com"].params["asset_cfg"] = SceneEntityCfg(
            "robot", body_names=SOCCAT_HEAD_BODY_NAMES
        )

    return cfg


# Same PPO settings as microduck. Logs to its own experiment folder and W&B project, so prototype
# runs never mix with the team's `soccat` project.
SoccatRlCfg = replace(
    MicroduckRlCfg,
    wandb_project="soccat-prototype",
    experiment_name="soccat_velocity",
    run_name="soccat_velocity",
)
