"""SoCCat v1.4 robot config (PROTOTYPE).

Mirrors microduck_constants.MICRODUCK_WALK_ROBOT_CFG so the microduck velocity recipe can run on
SoCCat unchanged apart from the robot:

- Model: robot/soccat/robot_soccat.xml (v1.4, 16 joints, 995 g). Actuators are in servo-ID order, which
  differs from the policy (MuJoCo joint) order at the arms; mjlab handles that by name, and code outside
  mjlab goes through the joint lookup table robot/soccat/joint_map.yaml (robot/specs.py).
- Collision: microduck's FULL_COLLISION (`.*_collision`) matches only SoCCat's
  left/right_foot_collision sole boxes and disables every other geom (the col_* body hulls), which
  gives a feet-only walking model like microduck's robot_walk.xml.
- Actuators: microduck's BAM XL330 model. Its metal-gear regex matches SoCCat's hip pitches and
  knees; SoCCat has no neck_pitch. Which SoCCat servos are really metal-gear is open (#2, #9).
- Initial state: the v1.4 STAND keyframe (= microduck HOME legs, arms hanging with 10 deg roll out).
"""

import os
from pathlib import Path

import mujoco
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from mjlab_microduck.robot.microduck_constants import FULL_COLLISION, actuators

SOCCAT_DIR: Path = Path(os.path.dirname(__file__)) / "soccat"
SOCCAT_XML: Path = SOCCAT_DIR / "robot_soccat.xml"


def get_soccat_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(SOCCAT_XML))


# STAND keyframe from scene_soccat.xml (trunk 118.9 mm above the floor). Shoulder roll is
# + = arm out on both sides.
SOCCAT_STAND_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={
        r".*hip_yaw.*": 0.0,
        r".*hip_roll.*": 0.0,
        r"left_hip_pitch": -0.45797,
        r"right_hip_pitch": 0.45797,
        r"left_knee": -0.00489,
        r"right_knee": 0.00489,
        r"left_ankle": 0.45291,
        r"right_ankle": -0.45291,
        r"neck_yaw": 0.0,
        r"head_pitch": 0.0,
        r".*shoulder_pitch": 0.0,
        r".*shoulder_roll": 0.17453,
    },
    joint_vel={".*": 0.0},
)

SOCCAT_WALK_ROBOT_CFG = EntityCfg(
    spec_fn=get_soccat_spec,
    init_state=SOCCAT_STAND_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)


# ---------------------------------------------------------------------------------------------
# Experiment variants (PROTOTYPE): why does the v1.4 policy stand still instead of walking?
# ---------------------------------------------------------------------------------------------
import math
from dataclasses import replace as _replace

from mjlab_microduck.robot.microduck_constants import _BAM_ACTUATOR_KWARGS
from mjlab_microduck.actuator import FrictionDRBamActuatorCfg

# CROUCH keyframe (scene_soccat.xml, settles to 5.7 deg tilt): knees bent 0.69 rad, hips 20 mm lower.
SOCCAT_CROUCH_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={
        r".*hip_yaw.*": 0.0,
        r"left_hip_roll": 0.01257,
        r"right_hip_roll": -0.01005,
        r"left_hip_pitch": -0.42509,
        r"right_hip_pitch": 0.42531,
        r"left_knee": 0.68801,
        r"right_knee": -0.68678,
        r"left_ankle": 1.08845,
        r"right_ankle": -1.08744,
        r"neck_yaw": 0.0,
        r"head_pitch": 0.0,
        r".*shoulder_pitch": 0.0,
        r".*shoulder_roll": 0.17453,
    },
    joint_vel={".*": 0.0},
)

MICRODUCK_MASS_KG = 0.737  # robot_walk.xml subtree mass


def get_soccat_spec_scaled(target_mass_kg: float = MICRODUCK_MASS_KG) -> mujoco.MjSpec:
    """v1.4 with every geom's mass and density scaled so the robot weighs target_mass_kg (diagnostic)."""
    spec = get_soccat_spec()
    total = mujoco.MjModel.from_xml_path(str(SOCCAT_XML)).body_subtreemass[1]
    f = target_mass_kg / total
    for g in spec.geoms:
        if not math.isnan(g.mass) and g.mass > 0:
            g.mass *= f
        g.density *= f
    return spec


# All 10 leg servos metal-gear (microduck default: hip pitches + knees only).
_METAL_LEGS_ACTUATORS = FrictionDRBamActuatorCfg(
    **{**_BAM_ACTUATOR_KWARGS, "per_joint_motors": ((r"(left|right)_(hip_yaw|hip_roll|hip_pitch|knee|ankle)", "xl330m288t-MG"),)}
)

SOCCAT_VARIANT_ROBOTS = {
    "base": SOCCAT_WALK_ROBOT_CFG,
    "metal_legs": _replace(SOCCAT_WALK_ROBOT_CFG,
                           articulation=_replace(SOCCAT_WALK_ROBOT_CFG.articulation, actuators=(_METAL_LEGS_ACTUATORS,))),
    "light": _replace(SOCCAT_WALK_ROBOT_CFG, spec_fn=get_soccat_spec_scaled),
    "crouch": _replace(SOCCAT_WALK_ROBOT_CFG, init_state=SOCCAT_CROUCH_FRAME),
}

# SoCCat v1.5 (soccat_v15_constants): flexible tail, infill masses, BAM P gain 400.
from mjlab_microduck.robot.soccat_v15_constants import (  # noqa: E402
    SOCCAT_V15_KP200_ROBOT_CFG,
    SOCCAT_V15_MASS_KG,
    SOCCAT_V15_WALK_ROBOT_CFG,
)

SOCCAT_VARIANT_ROBOTS["v15"] = SOCCAT_V15_WALK_ROBOT_CFG
SOCCAT_VARIANT_ROBOTS["v15_kp200"] = SOCCAT_V15_KP200_ROBOT_CFG
# Each variant's own model mass: the reference for whole-body mass_kg ranges (scale = kg / model mass).
SOCCAT_VARIANT_MASS_KG = {"v15": SOCCAT_V15_MASS_KG, "v15_kp200": SOCCAT_V15_MASS_KG}
