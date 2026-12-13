"""SoCCat v1.4 robot config (PROTOTYPE).

Mirrors microduck_constants.MICRODUCK_WALK_ROBOT_CFG so the microduck velocity recipe can run on
SoCCat unchanged apart from the robot:

- Model: robot/soccat/robot_soccat.xml (v1.4, 16 joints, 995 g), with the arm actuators reordered
  to body-tree order so actuator i drives joint i.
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
