"""Skill-framework reward helpers (issue #7, mdp.py "Skill framework" section).

CPU, no simulator: a fake env carries just the fields the helpers read.
"""

from types import SimpleNamespace

import pytest
import torch

from mjlab.managers import RewardTermCfg

from mjlab_microduck.robot.specs import get_spec
from mjlab_microduck.tasks import mdp

DT = 0.02
SOCCAT = list(get_spec("soccat").joint_names)


class Scene(dict):
    """env.scene: entities by name, plus .terrain and .sensors."""


def make_env(joint_names=SOCCAT, num_envs=2, sensors=None):
    n = len(joint_names)
    data = SimpleNamespace(
        joint_pos=torch.zeros(num_envs, n),
        default_joint_pos=torch.zeros(num_envs, n),
        root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * num_envs),
        root_link_pos_w=torch.zeros(num_envs, 3),
    )
    scene = Scene(robot=SimpleNamespace(joint_names=tuple(joint_names), data=data))
    scene.terrain = SimpleNamespace(env_origins=torch.zeros(num_envs, 3))
    scene.sensors = {k: SimpleNamespace(data=SimpleNamespace(found=torch.tensor(v)))
                     for k, v in (sensors or {}).items()}
    return SimpleNamespace(scene=scene, num_envs=num_envs, device="cpu", step_dt=DT)


def robot(env):
    return env.scene["robot"].data


def term(cls, env, **params):
    """Instantiate a class term the way mjlab's RewardManager does; returns (instance, call)."""
    cfg = RewardTermCfg(func=cls, weight=1.0, params=params)
    inst = cls(cfg=cfg, env=env)
    return inst, (lambda: inst(env, **params))


# -- joint pose ------------------------------------------------------------------------------------

def test_pose_by_name_scores_only_the_named_joints():
    env = make_env()
    target = {"left_knee": 0.5, "right_knee": -0.5}
    assert mdp.joint_pose_gaussian(env, target, joints=r".*knee").tolist() == pytest.approx([0.0625, 0.0625], abs=0.01)
    i, j = SOCCAT.index("left_knee"), SOCCAT.index("right_knee")
    robot(env).joint_pos[:, i], robot(env).joint_pos[:, j] = 0.5, -0.5
    assert mdp.joint_pose_gaussian(env, target, joints=r".*knee").tolist() == pytest.approx([1.0, 1.0])
    assert mdp.joint_pose_l1(env, target, joints=r".*knee").tolist() == pytest.approx([0.0, 0.0])
    # The other 14 joints are scored too when `joints` is left out, and they sit at their default (0).
    assert mdp.joint_pose_gaussian(env, target).tolist() == pytest.approx([1.0, 1.0])


def test_unlisted_joints_aim_for_the_current_default_pose():
    env = make_env()
    robot(env).default_joint_pos[:, SOCCAT.index("neck_yaw")] = 0.3
    assert mdp.joint_pose_l1(env, {}, joints="neck_yaw").tolist() == pytest.approx([-0.3, -0.3])
    robot(env).default_joint_pos[:, SOCCAT.index("neck_yaw")] = 0.1  # e.g. re-randomised at reset
    assert mdp.joint_pose_l1(env, {}, joints="neck_yaw").tolist() == pytest.approx([-0.1, -0.1])


def test_regex_targets_and_passive_joints():
    names = ["left_knee", "passive_tail1_yaw", "right_knee"]
    env = make_env(names)
    robot(env).joint_pos[:, 1] = 9.0  # a passive joint far off: never scored
    assert mdp.joint_pose_l1(env, {".*_knee": 0.2}).tolist() == pytest.approx([-0.2, -0.2])


def test_pose_typos_are_errors():
    env = make_env()
    with pytest.raises(KeyError, match="matches no joint"):
        mdp.joint_pose_gaussian(env, {"left_knees": 0.5}, joints="left_knees")
    with pytest.raises(KeyError, match="not among the scored joints"):
        mdp.joint_pose_gaussian(env, {"left_knee": 0.5}, joints=r".*hip.*")


def test_pose_signs():
    """Gaussian in [0, 1], L1 <= 0: both take a POSITIVE weight."""
    env = make_env()
    robot(env).joint_pos.uniform_(-1, 1)
    g, l1 = mdp.joint_pose_gaussian(env, {}), mdp.joint_pose_l1(env, {})
    assert ((g >= 0) & (g <= 1)).all() and (l1 <= 0).all()


# -- progress --------------------------------------------------------------------------------------

def test_progress_pays_for_change_only():
    env = make_env()
    _, call = term(mdp.ProgressReward, env, potential=mdp.height_potential)
    robot(env).root_link_pos_w[:, 2] = 0.10
    assert call().tolist() == [0.0, 0.0]  # fresh env: no jump from nothing
    assert call().tolist() == [0.0, 0.0]  # holding pays nothing
    robot(env).root_link_pos_w[:, 2] = 0.11
    assert call().tolist() == pytest.approx([0.01 / DT] * 2)  # rising pays (per second)
    robot(env).root_link_pos_w[:, 2] = 0.10
    assert call().tolist() == pytest.approx([-0.01 / DT] * 2)  # going back is charged the same


def test_progress_sums_to_the_potential_change():
    """RewardManager multiplies by dt: the episode total is weight x (end - start), however reached."""
    env = make_env(num_envs=1)
    _, call = term(mdp.ProgressReward, env, potential=mdp.upright_potential)
    total = 0.0
    robot(env).root_link_quat_w[:] = torch.tensor([0.0, 1.0, 0.0, 0.0])  # upside down: potential -1
    total += call().item() * DT
    for w, y in ((0.5, 0.866), (0.9, 0.436), (0.7, 0.714), (1.0, 0.0)):  # wobbles on the way up
        robot(env).root_link_quat_w[:] = torch.tensor([w, y, 0.0, 0.0])
        total += call().item() * DT
    assert total == pytest.approx(2.0, abs=1e-3)


def test_progress_restarts_after_reset():
    env = make_env()
    inst, call = term(mdp.ProgressReward, env, potential=mdp.height_potential)
    call()
    robot(env).root_link_pos_w[:, 2] = 0.10
    inst.reset(env_ids=torch.tensor([1]))  # env 1 starts a new episode at the new height
    assert call().tolist() == pytest.approx([0.10 / DT, 0.0])


def test_progress_rate_cap_limits_pay_not_charge():
    env = make_env()
    _, call = term(mdp.ProgressReward, env, potential=mdp.height_potential, max_rate=0.1)
    call()
    robot(env).root_link_pos_w[:, 2] = 0.05  # 2.5 m/s: paid 0.1
    assert call().tolist() == pytest.approx([0.1, 0.1])
    robot(env).root_link_pos_w[:, 2] = 0.0  # charged in full
    assert call().tolist() == pytest.approx([-0.05 / DT] * 2)


def test_lowering_potential_is_flat_below_its_target():
    env = make_env()
    robot(env).root_link_pos_w[:, 2] = torch.tensor([0.12, 0.05])
    assert mdp.lowering_potential(env, target=0.08).tolist() == pytest.approx([-0.04, 0.0])


def test_pose_potential_with_named_target():
    env = make_env()
    _, call = term(mdp.ProgressReward, env, potential=mdp.joint_pose_potential,
                   potential_params={"target": {".*_knee": 0.4}, "joints": r".*_knee"})
    call()
    robot(env).joint_pos[:, [SOCCAT.index("left_knee"), SOCCAT.index("right_knee")]] = 0.2
    assert call().tolist() == pytest.approx([0.2 / DT] * 2)


# -- contact gating --------------------------------------------------------------------------------

def test_contact_gate_require_and_forbid():
    # env 0: both feet down; env 1: left foot only. Head touching in neither.
    env = make_env(sensors={"left_foot": [[1], [1]], "right_foot": [[1], [0]], "head": [[0], [0]]})
    _, call = term(mdp.ContactGated, env, func=mdp.joint_pose_gaussian, params={},
                   require=["left_foot", "right_foot"], forbid=["head"])
    assert call().tolist() == [1.0, 0.0]
    env.scene.sensors["head"].data.found = torch.tensor([[2], [0]])
    assert call().tolist() == [0.0, 0.0]


def test_contact_gate_require_all_needs_every_geom():
    # One sensor for both feet (Microduck's feet_ground_contact): env 0 both down, env 1 one foot.
    env = make_env(sensors={"feet": [[1, 1], [1, 0]]})
    _, any_foot = term(mdp.ContactGated, env, func=mdp.joint_pose_gaussian, params={}, require=["feet"])
    _, both = term(mdp.ContactGated, env, func=mdp.joint_pose_gaussian, params={}, require_all=["feet"])
    assert any_foot().tolist() == [1.0, 1.0]
    assert both().tolist() == [1.0, 0.0]


def test_contact_gated_progress_is_not_banked_off_gate():
    env = make_env(num_envs=1, sensors={"feet": [[0]]})
    inst, call = term(mdp.ContactGated, env, func=mdp.ProgressReward,
                      params={"potential": mdp.height_potential}, require=["feet"])
    call()
    robot(env).root_link_pos_w[:, 2] = 0.05  # rises while airborne: unpaid
    assert call().item() == 0.0
    env.scene.sensors["feet"].data.found = torch.tensor([[1]])
    assert call().item() == 0.0  # landing: the airborne rise is not paid now
    robot(env).root_link_pos_w[:, 2] = 0.06
    assert call().item() == pytest.approx(0.01 / DT)
    inst.reset(env_ids=None)  # forwarded to the wrapped term
    assert call().item() == 0.0


def test_contact_gate_unknown_sensor_is_an_error():
    env = make_env(sensors={"feet": [[0]]})
    with pytest.raises(KeyError, match="no contact sensor"):
        term(mdp.ContactGated, env, func=mdp.joint_pose_gaussian, params={}, require=["foot"])
