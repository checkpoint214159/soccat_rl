"""SoCCat velocity (walking) environment.

The microduck velocity recipe (rewards, DR, curricula, observation noise and delays, PPO settings)
applied to the SoCCat v1.4 model, changing only what the robot forces:

- Robot: SOCCAT_WALK_ROBOT_CFG (16 joints, feet-only floor contact, BAM XL330 actuators).
  Foot geoms/sites, trunk and IMU names already match microduck's, so the feet sensors,
  foot-friction DR and foot rewards carry over as is.
- Commands: SoCCat's own blocks (soccat_commands.py, docs/obs_contract.md). Only the twist is used here;
  the gait clock runs but no reward refers to it (soccat_mimic.py's do).
- Head: microduck tracks a 4-D head-pose command on 4 head joints; SoCCat has 2 (neck_yaw,
  head_pitch). head_pose_tracking, head_pose_bias and their curricula are removed.
- Pose reward: legs and head held near the default pose; the arms are left free (no pose term).
- Head CoM DR: applied to SoCCat's neck_yaw and head_pitch bodies.

Actor observation: 6 (IMU) + 3 x 16 (joint pos, vel, last action) + 14 (commands) = 68.
"""

from dataclasses import replace

from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.robot.soccat_constants import SOCCAT_VARIANT_ROBOTS
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)
from mjlab_microduck.tasks.soccat_commands import apply_soccat_commands
from mjlab_microduck.tasks.soccat_power import add_power_costs

SOCCAT_HEAD_BODY_NAMES = ("neck_yaw", "head_pitch")


def make_soccat_velocity_env_cfg(play: bool = False, rough: bool = False, variant: str = "base"):
    """variant: base | metal_legs | light | crouch (soccat_constants.SOCCAT_VARIANT_ROBOTS)."""
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)

    cfg.scene.entities = {"robot": SOCCAT_VARIANT_ROBOTS[variant]}
    apply_soccat_commands(cfg)
    if variant == "crouch":  # trunk 99 mm at CROUCH vs 119 mm at STAND: spawn ~1-6 mm above the floor
        cfg.events["reset_base"].params["pose_range"]["z"] = (0.10, 0.105)

    # Head: no 4-joint head-pose tracking on a 2-joint neck.
    for name in ("head_pose_tracking", "head_pose_bias"):
        cfg.rewards.pop(name, None)
    for name in ("head_pose_range", "head_pose_bias_weight"):
        cfg.curriculum.pop(name, None)

    # Pose reward: legs as microduck, head held near STAND. Arms are NOT taught: no pose term, free to
    # swing (only action_rate / joint limits act on them). Feet-only collision, so arms can clip the body.
    pose = cfg.rewards["pose"]
    pose.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(r"^(?!passive_|.*shoulder).*",))
    pose.params["std_standing"] = {**pose.params["std_standing"], r"neck_yaw|head_pitch": 0.2}
    pose.params["std_walking"] = {**pose.params["std_walking"], r"neck_yaw|head_pitch": 0.3}
    pose.params["std_running"] = {**pose.params["std_running"], r"neck_yaw|head_pitch": 0.3}

    if "randomize_head_com" in cfg.events:
        cfg.events["randomize_head_com"].params["asset_cfg"] = SceneEntityCfg(
            "robot", body_names=SOCCAT_HEAD_BODY_NAMES
        )

    if variant.startswith("v15"):   # 5 V supply; fine-tunes of a finished walker (quiet arms, stairs) start with the costs in full
        add_power_costs(cfg, start=1000, play=play)
    return cfg


# Same PPO settings as microduck. Logs to its own experiment folder and to the team's W&B project `soccat`.
SoccatRlCfg = replace(
    MicroduckRlCfg,
    wandb_project="soccat",
    experiment_name="soccat_velocity",
    run_name="soccat_velocity",
)


# ---------------------------------------------------------------------------------------------
# Mass curriculum: learn to step at microduck's 737 g, then carry more weight.
# The 995 g model never discovered stepping from scratch; scaled to 737 g it did. Here the robot
# starts light and a per-env whole-body mass factor (one draw per env per reset, mass and inertia
# scaled together, CoM unchanged) widens to cover the real 995 g and beyond (a "hat").
# ---------------------------------------------------------------------------------------------
import torch
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg, RecomputeLevel, requires_model_fields

from mjlab_microduck.robot.soccat_constants import MICRODUCK_MASS_KG

SOCCAT_V14_MASS_KG = 0.9954
_S = SOCCAT_V14_MASS_KG / MICRODUCK_MASS_KG  # 1.3506: scale of the 737 g model that gives the real robot

MASS_SCALE_STAGES = [  # step = iteration * 24; "max" = upper bound of U(1.0, max)
    {"step": 0 * 24, "max": 1.00},     # 737 g: learn to step first
    {"step": 400 * 24, "max": 1.05},
    {"step": 600 * 24, "max": 1.10},
    {"step": 800 * 24, "max": 1.15},
    {"step": 1000 * 24, "max": 1.20},
    {"step": 1150 * 24, "max": 1.25},
    {"step": 1300 * 24, "max": 1.30},
    {"step": 1450 * 24, "max": 1.35},  # 995 g: the real robot
    {"step": 1600 * 24, "max": 1.40},
    {"step": 1750 * 24, "max": 1.45},  # 1069 g: real robot + ~75 g hat
]


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def scale_robot_mass(env, env_ids, scale_range: tuple[float, float], asset_cfg: SceneEntityCfg):
    """One uniform factor per env, applied to every body's mass and inertia (from compile-time defaults,
    so it never accumulates). Replaces the trunk-only ±5% mass DR for this task."""
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    body_ids = torch.as_tensor(asset.indexing.body_ids, device=env.device, dtype=torch.long)
    lo, hi = scale_range
    s = torch.empty(len(env_ids), device=env.device).uniform_(lo, hi)
    def_mass = env.sim.get_default_field("body_mass")[body_ids]
    def_inertia = env.sim.get_default_field("body_inertia")[body_ids]
    e, b = torch.meshgrid(env_ids, body_ids, indexing="ij")
    env.sim.model.body_mass[e, b] = def_mass.unsqueeze(0) * s[:, None]
    env.sim.model.body_inertia[e, b] = def_inertia.unsqueeze(0) * s[:, None, None]


def mass_scale_curriculum(env, env_ids, event_name: str, stages: list[dict]):
    """Raise the mass factor's upper bound by stage (live EventManager cfg, as com_range_curriculum)."""
    del env_ids
    cur = stages[0]["max"]
    for st in stages:
        if env.common_step_counter >= st["step"]:
            cur = st["max"]
    env.event_manager.get_term_cfg(event_name).params["scale_range"] = (1.0, cur)
    return torch.tensor(cur * MICRODUCK_MASS_KG)  # logged as kg (Curriculum/mass_scale)


def make_soccat_mass_curriculum_env_cfg(play: bool = False, fixed_mass_kg: float | None = None):
    """Light (737 g) SoCCat + whole-body mass curriculum. fixed_mass_kg: evaluation at one fixed weight."""
    cfg = make_soccat_velocity_env_cfg(play=play, variant="light")
    cfg.events.pop("randomize_mass_inertia", None)  # trunk-only ±5%, would be overwritten anyway
    if fixed_mass_kg is not None:
        s = fixed_mass_kg / MICRODUCK_MASS_KG
        rng, stages = (s, s), None
    else:
        rng, stages = (1.0, 1.0), MASS_SCALE_STAGES
    cfg.events["mass_scale"] = EventTermCfg(
        func=scale_robot_mass, mode="reset",
        params={"scale_range": rng, "asset_cfg": SceneEntityCfg("robot", body_names=(".*",))},
    )
    if stages:
        cfg.curriculum["mass_scale"] = CurriculumTermCfg(
            func=mass_scale_curriculum, params={"event_name": "mass_scale", "stages": stages})
    return cfg
