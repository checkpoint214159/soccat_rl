"""Mirror (left-right symmetry) tables: tasks/symmetry.py.

A wrong sign does not crash anything: it quietly trains the policy towards a lopsided gait. These
tests lock the tables to the robots' joint axes and to the observation layout.
"""

from dataclasses import asdict
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from tensordict import TensorDict

from mjlab_microduck.robot.specs import MICRODUCK, SOCCAT_MODELS, get_spec
from mjlab_microduck.tasks import symmetry as sym

SOCCAT_VERSIONS = sorted(SOCCAT_MODELS)

# Hand-verified SoCCat joint table (the one the Sym tasks trained with before issue #7), policy order:
# 0-4 L hip_yaw, hip_roll, hip_pitch, knee, ankle; 5-9 the same R; 10 neck_yaw; 11 head_pitch;
# 12 L shoulder_pitch, 13 L shoulder_roll, 14 R shoulder_pitch, 15 R shoulder_roll.
SOCCAT_JOINT_PERM = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 10, 11, 14, 15, 12, 13]
SOCCAT_JOINT_SIGN = [-1.0] * 10 + [-1.0, 1.0, 1.0, 1.0, 1.0, 1.0]


def model_of(spec):
    return mujoco.MjModel.from_xml_path(str(spec.scene_xml))


def old_soccat_obs_tables(extra: int, phase_shift: bool):
    """The pre-#7 SoCCat observation table (soccat_experiments._obs_tables), for comparison."""
    perm, sign = [0, 1, 2, 3, 4, 5], [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]
    for base in (6, 22, 38):
        perm += [base + j for j in SOCCAT_JOINT_PERM]
        sign += SOCCAT_JOINT_SIGN
    perm += list(range(54, 67))
    sign += [1.0, -1.0, -1.0] + [1.0, 1.0, -1.0, -1.0] + [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
    perm += list(range(67, 67 + extra))
    sign += [-1.0 if phase_shift else 1.0] * extra
    return perm, sign


# -- joint tables from the model --------------------------------------------------------------------

@pytest.mark.parametrize("version", SOCCAT_VERSIONS)
def test_soccat_joint_mirror_matches_hand_verified_table(version):
    spec = get_spec("soccat", version)
    perm, sign = sym.joint_mirror(model_of(spec), spec.joint_names)
    assert perm == SOCCAT_JOINT_PERM
    assert sign == SOCCAT_JOINT_SIGN


def test_microduck_joint_mirror_matches_its_hand_written_table():
    """The same computation reproduces Microduck's table, which the roulade trained with."""
    perm, sign = sym.joint_mirror(model_of(MICRODUCK), MICRODUCK.joint_names)
    assert perm == sym._JOINT_PERM
    assert sign == sym._JOINT_SIGN


@pytest.mark.parametrize("robot", ["microduck"] + [f"soccat@{v}" for v in SOCCAT_VERSIONS])
def test_default_pose_is_mirror_consistent(robot):
    """Joint observations are relative to the default pose, so they only mirror like the angles do if
    the default pose is its own mirror image."""
    spec = get_spec(robot)
    perm, sign = sym.joint_mirror(model_of(spec), spec.joint_names)
    q = np.array(spec.default_pose)
    np.testing.assert_allclose(q[perm] * sign, q, atol=1e-3)


def test_joint_mirror_rejects_a_non_mirrored_pair():
    xml = """<mujoco><worldbody><body><freejoint/><geom size=".01"/>
      <body name="l" pos="0 .05 0"><joint name="left_a" axis="0 1 0"/><geom size=".01"/></body>
      <body name="r" pos="0 -.05 0"><joint name="right_a" axis="1 0 0"/><geom size=".01"/></body>
    </body></worldbody></mujoco>"""
    with pytest.raises(ValueError, match="not mirror images"):
        sym.joint_mirror(mujoco.MjModel.from_xml_string(xml), ["left_a", "right_a"])


# -- whole observation ------------------------------------------------------------------------------

@pytest.mark.parametrize("extra, phase_shift", [((), False), ((sym.GAIT_CLOCK,), True)])
def test_soccat_obs_table_matches_pre_issue7_table(extra, phase_shift):
    spec = get_spec("soccat")
    jp, js = sym.joint_mirror(model_of(spec), spec.joint_names)
    assert sym.obs_mirror(len(jp), jp, js, spec.command + extra) == old_soccat_obs_tables(len(extra) * 2, phase_shift)


def test_microduck_obs_table_from_blocks_matches_hand_written():
    perm, sign = sym.obs_mirror(14, sym._JOINT_PERM, sym._JOINT_SIGN, MICRODUCK.command)
    assert (perm, sign) == (sym._OBS_PERM, sym._OBS_SIGN)


def fake_env(spec):
    """What the mirror function reads: the env's model and the robot's joint names."""
    robot = SimpleNamespace(joint_names=spec.joint_names)
    unwrapped = SimpleNamespace(scene={"robot": robot}, sim=SimpleNamespace(mj_model=model_of(spec)))
    return SimpleNamespace(unwrapped=unwrapped)


@pytest.mark.parametrize("fn, extra", [(sym.soccat_symmetry, 0), (sym.soccat_clock_symmetry, 2)])
def test_mirror_twice_is_identity(fn, extra):
    spec = get_spec("soccat")
    env = fake_env(spec)
    obs = TensorDict({"actor": torch.randn(5, spec.obs_len + extra), "critic": torch.randn(5, 7)}, batch_size=[5])
    act = torch.randn(5, spec.action_len)
    aug_obs, aug_act = fn(env, obs, act)
    assert aug_obs["actor"].shape == (10, spec.obs_len + extra)
    assert torch.equal(aug_obs["actor"][:5], obs["actor"])
    again, again_act = fn(env, TensorDict({"actor": aug_obs["actor"][5:], "critic": obs["critic"]}, batch_size=[5]),
                          aug_act[5:])
    assert torch.equal(again["actor"][5:], obs["actor"])
    assert torch.equal(again_act[5:], act)


def test_mirror_refuses_wrong_observation_width():
    spec = get_spec("soccat")
    obs = TensorDict({"actor": torch.randn(2, spec.obs_len + 2), "critic": torch.randn(2, 7)}, batch_size=[2])
    with pytest.raises(ValueError, match="mirror table"):
        sym.soccat_symmetry(fake_env(spec), obs, None)


def test_mirror_maps_a_left_turn_to_a_right_turn():
    spec = get_spec("soccat")
    obs = torch.zeros(1, spec.obs_len)
    tw = spec.obs_slice("twist")
    obs[0, tw] = torch.tensor([0.2, 0.1, 0.5])
    aug, _ = sym.soccat_symmetry(fake_env(spec), TensorDict({"actor": obs, "critic": obs}, batch_size=[1]), None)
    assert aug["actor"][1, tw].tolist() == pytest.approx([0.2, -0.1, -0.5])


# -- the switch -------------------------------------------------------------------------------------

def test_symmetry_cfg_reaches_rsl_rl_as_a_dict():
    """mjlab's train script passes `asdict(agent_cfg)` to rsl_rl, which indexes symmetry_cfg as a dict."""
    from mjlab_microduck.tasks.soccat_velocity_env_cfg import SoccatRlCfg

    cfg = sym.with_symmetry(SoccatRlCfg, "mjlab_microduck.tasks.symmetry.soccat_symmetry")
    d = asdict(cfg)["algorithm"]["symmetry_cfg"]
    assert d == {"data_augmentation_func": "mjlab_microduck.tasks.symmetry.soccat_symmetry",
                 "use_data_augmentation": False, "use_mirror_loss": True, "mirror_loss_coeff": 0.5}
    assert SoccatRlCfg.algorithm.symmetry_cfg is None  # with_symmetry copies


@pytest.mark.parametrize("task", ["Mjlab-Velocity-Flat-SoCCat-Sym", "Mjlab-Roulade-Flat-MicroDuck"])
def test_train_cli_accepts_a_symmetry_cfg(task):
    """Parsed as `uv run train <task>` does. A dict-typed symmetry_cfg made tyro crash here (the roulade)."""
    import mjlab
    import tyro
    from mjlab.scripts.train import TrainConfig

    import mjlab_microduck.tasks  # noqa: F401

    args = tyro.cli(TrainConfig, args=["--agent.algorithm.symmetry-cfg.mirror-loss-coeff", "0.2"],
                    default=TrainConfig.from_task(task), config=mjlab.TYRO_FLAGS)
    assert args.agent.algorithm.symmetry_cfg.mirror_loss_coeff == 0.2


def test_soccat_sym_tasks_have_the_mirror_loss_on():
    from mjlab.tasks.registry import load_rl_cfg

    import mjlab_microduck.tasks  # noqa: F401  (registers the tasks)

    expect = {
        "Mjlab-Velocity-Flat-SoCCat-Sym": "soccat_symmetry",
        "Mjlab-Velocity-Flat-SoCCat-MimicSym": "soccat_clock_symmetry",
        "Mjlab-Velocity-Flat-SoCCat-MimicSymHat": "soccat_clock_symmetry",
        "Mjlab-Velocity-Flat-SoCCat-MimicV2SymHat": "soccat_clock_symmetry",
        "Mjlab-Velocity-Flat-SoCCat-V15-MimicV2SymHat": "soccat_clock_symmetry",
        "Mjlab-Velocity-Flat-SoCCat-V15-QuietArms": "soccat_clock_symmetry",
        "Mjlab-Velocity-Flat-SoCCat-Mimic": None,
        "Mjlab-Velocity-Flat-SoCCat": None,
    }
    for task, fn in expect.items():
        s = load_rl_cfg(task).algorithm.symmetry_cfg
        assert (s.data_augmentation_func.rsplit(".", 1)[-1] if s else None) == fn, task
