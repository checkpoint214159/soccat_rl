"""Microduck crouch: the worked example of the skill framework (issue #7, docs/adding_a_skill.md).

Episodic skill: the robot starts standing in HOME, lowers its trunk 20 mm into a crouch, and holds it,
balancing, until the episode ends. Deployed as an `episodic` policy (manifest duration_s = 3 s).

Built on `skill_base.make_skill_env_cfg`, which brings the robot, domain randomisation, sensor noise
and delays, padded commands and the generic regularisers. This file adds only what makes it a crouch,
following AGENTS.md's recipe for pose-landing tasks (one fixed target from t = 0, Gaussian + L1 on the
joints and the height, an impact penalty, upright):

- crouch_pose / crouch_pose_l1: the joint target (CROUCH_POSE; every other joint: HOME).
- crouch_height: trunk height at CROUCH_Z.
- lowering: pays for the trunk COMING DOWN to CROUCH_Z, only while both feet are on the floor
  (ProgressReward inside ContactGated). Holding pays 0, so it can't be farmed; a hop pays nothing.
- upright: keep the trunk level (no bowing forward to lower it).
- impact: |vertical trunk acceleration|, so it lowers smoothly rather than dropping.

Physics checked before training (AGENTS.md "verify physics assumptions"): CROUCH_POSE was solved so
that, with both soles flat, the trunk drops 20 mm and the centre of mass stays over the feet as in
HOME (tests/test_crouch_cfg.py recomputes CROUCH_Z from the model). Holding the pose with fixed servo
targets is NOT stable on its own: at firmware P gain 200 the joints sag 0.1-0.2 rad and the robot
tips over within a second, and so does HOME. The policy has to balance, as the standing policy does.
"""

import math

from mjlab.managers import RewardTermCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.skill_base import make_skill_env_cfg, make_skill_rl_cfg, upright_reward

EPISODE_LENGTH_S = 4.0  # 1 s or so to lower, then hold; the deployed policy runs 3 s
DEPLOY_DURATION_S = 3.0

# Leg joint targets (rad). Microduck's left and right leg joints have opposite sign conventions, so
# the right side is the negated left (the same mirror rule tasks/symmetry.py derives from the axes).
_LEFT = {"hip_pitch": -0.0462, "knee": 0.7422, "ankle": 0.7885}
CROUCH_POSE = {**{f"left_{k}": v for k, v in _LEFT.items()}, **{f"right_{k}": -v for k, v in _LEFT.items()}}

STAND_Z = 0.1193  # trunk height at HOME with both soles flat (model forward kinematics)
CROUCH_Z = 0.0993  # trunk height at CROUCH_POSE with both soles flat: 20 mm lower

FEET_SENSOR = "feet_ground_contact"  # from the velocity recipe: left and right sole


def make_microduck_crouch_env_cfg(play: bool = False):
    cfg = make_skill_env_cfg("microduck", play=play, episode_length_s=EPISODE_LENGTH_S)
    r = cfg.rewards

    r["crouch_pose"] = RewardTermCfg(
        func=microduck_mdp.joint_pose_gaussian, weight=2.0,
        params={"target": CROUCH_POSE, "std": 0.4},
    )
    r["crouch_pose_l1"] = RewardTermCfg(  # self-negating: positive weight
        func=microduck_mdp.joint_pose_l1, weight=1.0,
        params={"target": CROUCH_POSE},
    )
    r["crouch_height"] = RewardTermCfg(
        func=microduck_mdp.height_target_gaussian, weight=1.0,
        params={"target_height": CROUCH_Z, "std": 0.01},
    )
    # 20 mm of lowering x 50 = 1.0 over the episode, against ~5 per second from the terms above:
    # a nudge to start moving, not the goal. Paid at most 0.1 m/s (a 20 mm drop in >= 0.2 s).
    r["lowering"] = RewardTermCfg(
        func=microduck_mdp.ContactGated, weight=50.0,
        params={
            "func": microduck_mdp.ProgressReward,
            "params": {
                "potential": microduck_mdp.lowering_potential,
                "potential_params": {"target": CROUCH_Z},
                "max_rate": 0.1,
            },
            "require_all": [FEET_SENSOR],
        },
    )
    r["upright"] = upright_reward()
    r["impact"] = RewardTermCfg(  # -|a_z| (m/s^2), self-negating: positive weight
        func=microduck_mdp.trunk_vertical_accel_penalty, weight=0.02,
    )
    return cfg


MicroduckCrouchRlCfg = make_skill_rl_cfg("microduck", "microduck_crouch", symmetric=True)
