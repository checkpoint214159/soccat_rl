"""SoCCat v1.5: kick a ball with the right foot, then stand (the left kick is the mirrored policy).

microduck's BallKick task (blind to the ball, capped speed reward, support foot planted) with what SoCCat forces:
- robot, leg indices, stand height, firm contacts (see soccat_rise_env_cfg.firm_contacts);
- the playground's ball (6 cm, 30 g), placed ahead of SoCCat's toe: toe tip at x = 0.026, foot centre at |y| = 0.042;
- gear_overload: motor torque above 0.40 N.m, the gear-wear threshold we tolerate, costs on every joint.
"""
from __future__ import annotations

import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.managers import CurriculumTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import microduck_ball_kick_env_cfg as md_kick
from mjlab_microduck.tasks.soccat_power import add_power_costs
from mjlab_microduck.tasks.soccat_rise_env_cfg import blown_up, firm_contacts
from mjlab_microduck.tasks.soccat_skills_env_cfg import SC_REST, STAND_Z, _soccatify

GEAR_LIMIT_NM = 0.40
BALL_R, BALL_KG = 0.03, 0.03
BALL_OFFSET, BALL_NOISE = (0.090, -0.042), 0.012    # nearest case: 22 mm of air; at 10 mm a tilted spawn nudged the ball
KICK_SPEED = 1.0                                    # m/s


def ball_spec() -> mujoco.MjSpec:
    s = mujoco.MjSpec()
    b = s.worldbody.add_body(name="ball", pos=[0.3, 0, BALL_R])
    b.add_freejoint(name="ball_free")
    b.add_geom(name="ball_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_R, 0, 0], mass=BALL_KG,
               condim=4, friction=[0.35, 0.02, 0.002], priority=1, rgba=[1, 0.55, 0, 1])
    return s


def gear_overload(env, limit: float = GEAR_LIMIT_NM, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Motor torque above the gear-wear threshold, summed over the joints (N.m)."""
    t = torch.nan_to_num(env.scene[asset_cfg.name].data.actuator_force, nan=0.0).abs()
    return (t - limit).clamp(min=0.0).sum(dim=1)


def make_soccat_kick_env_cfg(play: bool = False):
    cfg = md_kick.make_microduck_ball_kick_env_cfg(play=play, kick_foot="right")
    _soccatify(cfg)
    cfg.scene.entities = {"robot": cfg.scene.entities["robot"], "ball": EntityCfg(spec_fn=ball_spec)}
    cfg.sim.nconmax = 100
    r = cfg.rewards
    r["pose_stand_neck"].params["joint_indices"] = SC_REST      # head and arms at rest
    r["height_stand"].params["target_height"] = STAND_Z
    r["ball_forward_velocity"].params["max_speed"] = KICK_SPEED
    r["ball_forward_velocity"].weight = 6.0                     # 30 g against microduck's 15 g, and it stops sooner
    r["ball_speed_overshoot"].params["target_speed"] = KICK_SPEED
    # Faded in: at full weight from the start it was the largest term (-0.6 against +0.5 in total), so falling early paid.
    r["gear_overload"] = RewardTermCfg(func=gear_overload, weight=-4.0 if play else -0.2, params={})
    if not play:
        cfg.curriculum["gear_weight"] = CurriculumTermCfg(func=microduck_mdp.reward_weight, params={
            "reward_name": "gear_overload", "weight_stages": [
                {"step": s * 24, "weight": w} for s, w in ((0, -0.2), (300, -0.5), (600, -1.0), (900, -2.0), (1200, -4.0))]})
    gs = cfg.events["set_ground_state"].params
    gs["standing_z_min"], gs["standing_z_max"] = STAND_Z, STAND_Z + 0.006
    p = cfg.events["reset_ball"].params
    p["offset"], p["noise_xy"], p["ball_radius"] = BALL_OFFSET, BALL_NOISE, BALL_R
    cfg.terminations["blown_up"] = TerminationTermCfg(func=blown_up, time_out=False, params={})
    add_power_costs(cfg, start=1200, play=play)
    return firm_contacts(cfg)
