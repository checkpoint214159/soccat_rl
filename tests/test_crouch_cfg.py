"""Microduck crouch, the skill framework's worked example: the target is physically right and the
reward signs are what the docstring says. CPU only."""

import itertools

import mujoco
import numpy as np
import pytest

from mjlab_microduck.robot.specs import MICRODUCK
from mjlab_microduck.tasks import microduck_crouch_env_cfg as crouch
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.skill_base import BASE_REGULARIZERS
from mjlab_microduck.tasks.symmetry import joint_mirror


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(MICRODUCK.scene_xml.parent / "scene_walk.xml"))


def pose_vector(overrides):
    names = list(MICRODUCK.joint_names)
    q = np.array(MICRODUCK.default_pose)
    for name, v in overrides.items():
        q[names.index(name)] = v
    return q


def trunk_height_with_soles_flat(model, q):
    """Trunk z when the lowest sole corner touches z = 0 (trunk level)."""
    data = mujoco.MjData(model)
    data.qpos[2] = 1.0
    for name, v in zip(MICRODUCK.joint_names, q):
        data.qpos[model.joint(name).qposadr[0]] = v
    mujoco.mj_kinematics(model, data)
    low = np.inf
    for g in ("left_foot_collision", "right_foot_collision"):
        gid = model.geom(g).id
        rot, half = data.geom_xmat[gid].reshape(3, 3), model.geom_size[gid]
        for s in itertools.product((-1, 1), repeat=3):
            low = min(low, (data.geom_xpos[gid] + rot @ (np.array(s) * half))[2])
    return 1.0 - low


def test_heights_match_the_model(model):
    """AGENTS.md: measure target heights off the model, never carry them over."""
    assert trunk_height_with_soles_flat(model, pose_vector({})) == pytest.approx(crouch.STAND_Z, abs=5e-4)
    assert trunk_height_with_soles_flat(model, pose_vector(crouch.CROUCH_POSE)) == pytest.approx(crouch.CROUCH_Z, abs=5e-4)


def test_crouch_pose_is_inside_the_joint_ranges(model):
    for name, v in crouch.CROUCH_POSE.items():
        lo, hi = model.jnt_range[model.joint(name).id]
        assert lo + 0.1 < v < hi - 0.1, name


def test_crouch_pose_is_its_own_mirror_image(model):
    """The mirror loss is on: the target must be left-right symmetric under the mirror table."""
    perm, sign = joint_mirror(model, MICRODUCK.joint_names)
    q = pose_vector(crouch.CROUCH_POSE)
    np.testing.assert_allclose(q[perm] * sign, q, atol=1e-6)


def test_crouch_is_centred_over_the_feet(model):
    """Solved so the whole-body CoM stays where HOME has it, relative to the feet (fore-aft)."""
    data = mujoco.MjData(model)

    def com_minus_feet(q):
        data.qpos[:] = model.qpos0
        for name, v in zip(MICRODUCK.joint_names, q):
            data.qpos[model.joint(name).qposadr[0]] = v
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        feet = np.mean([data.site_xpos[model.site(s).id] for s in ("left_foot", "right_foot")], axis=0)
        return data.subtree_com[model.body("trunk_base").id][0] - feet[0]

    assert com_minus_feet(pose_vector(crouch.CROUCH_POSE)) == pytest.approx(
        com_minus_feet(pose_vector({})), abs=1e-3)


@pytest.fixture(scope="module")
def cfg():
    return crouch.make_microduck_crouch_env_cfg()


def test_rewards_and_signs(cfg):
    task = {"crouch_pose", "crouch_pose_l1", "crouch_height", "lowering", "upright", "impact"}
    assert set(cfg.rewards) == task | set(BASE_REGULARIZERS)
    # Rewards in [0, 1] and self-negating penalties (<= 0) both take positive weights.
    assert all(cfg.rewards[name].weight > 0 for name in task)
    assert cfg.rewards["impact"].func is mdp.trunk_vertical_accel_penalty
    lowering = cfg.rewards["lowering"].params
    assert lowering["func"] is mdp.ProgressReward and lowering["require_all"] == [crouch.FEET_SENSOR]
    assert crouch.FEET_SENSOR in [s.name for s in cfg.scene.sensors]


def test_episode_and_registration(cfg):
    from mjlab.tasks.registry import load_rl_cfg

    import mjlab_microduck.tasks  # noqa: F401

    assert cfg.episode_length_s == crouch.EPISODE_LENGTH_S > crouch.DEPLOY_DURATION_S
    rl = load_rl_cfg("Mjlab-Crouch-Flat-MicroDuck")
    assert rl.experiment_name == "microduck_crouch"
    assert rl.algorithm.symmetry_cfg.data_augmentation_func.endswith("microduck_vel_symmetry")
