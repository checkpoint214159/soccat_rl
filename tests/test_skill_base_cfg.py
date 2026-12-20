"""skill_base.py: what every skill starts with (issue #7). CPU, cfg-level only."""

import pytest

from mjlab_microduck.robot.specs import get_spec
from mjlab_microduck.tasks import skill_base as sb

ROBOTS = sb.ROBOTS


@pytest.fixture(scope="module", params=ROBOTS)
def robot_cfg(request):
    return request.param, sb.make_skill_env_cfg(request.param)


def test_only_the_generic_regularisers_remain(robot_cfg):
    _, cfg = robot_cfg
    assert set(cfg.rewards) == set(sb.BASE_REGULARIZERS)
    # Cost functions (>= 0) with negative weights: the sign convention of AGENTS.md.
    assert all(t.weight < 0 for t in cfg.rewards.values())


def test_walking_curricula_are_gone_dr_ramps_stay(robot_cfg):
    _, cfg = robot_cfg
    assert set(cfg.curriculum) <= set(sb.BASE_CURRICULA)
    assert "com_range" in cfg.curriculum


def test_sim2real_stack_is_kept(robot_cfg):
    _, cfg = robot_cfg
    assert "expand_bam_friction_fields" in cfg.events  # BAM actuators need it
    assert "encoder_bias" in cfg.events
    assert {"time_out", "fell_over", "nan_state"} <= set(cfg.terminations)
    assert cfg.observations["actor"].terms["base_ang_vel"].noise is not None


def test_observation_is_the_contract(robot_cfg):
    """Proprioception, then the spec's command blocks in order: every slot present (padded)."""
    robot, cfg = robot_cfg
    terms = list(cfg.observations["actor"].terms.values())
    assert [t.params["command_name"] for t in terms[5:]] == [b.name for b in get_spec(robot).command]


def test_commands_are_padded_tiny_and_never_zero(robot_cfg):
    _, cfg = robot_cfg
    twist = cfg.commands["twist"]
    assert (twist.ranges.lin_vel_x, twist.ranges.lin_vel_y, twist.ranges.ang_vel_z) == tuple(sb.PAD_TWIST.values())
    assert twist.rel_standing_envs == 0.0 and twist.rel_turn_in_place_envs == 0.0
    for name in {"head_pose", "posture", "body_pose"} & set(cfg.commands):
        c = cfg.commands[name]
        assert all(r == (-sb.PAD_POSE, sb.PAD_POSE) for r in c.ranges)
        assert c.zero_command_prob == 0.0


def test_play_keeps_the_training_push_rate():
    cfg = sb.make_skill_env_cfg("microduck", play=True)
    assert cfg.events["push_robot"].interval_range_s == sb.VELOCITY_PUSH_INTERVAL_S


def test_overrides():
    from mjlab_microduck.robot.microduck_constants import MICRODUCK_STANDUP_ROBOT_CFG

    cfg = sb.make_skill_env_cfg("microduck", robot_cfg=MICRODUCK_STANDUP_ROBOT_CFG, episode_length_s=3.0)
    assert cfg.scene.entities["robot"] is MICRODUCK_STANDUP_ROBOT_CFG
    assert cfg.episode_length_s == 3.0
    with pytest.raises(ValueError):
        sb.make_skill_env_cfg("duck")


@pytest.mark.parametrize("robot", ROBOTS)
def test_rl_cfg_and_the_symmetry_switch(robot):
    off = sb.make_skill_rl_cfg(robot, "my_skill")
    on = sb.make_skill_rl_cfg(robot, "my_skill", symmetric=True, max_iterations=7)
    assert (off.experiment_name, off.run_name) == ("my_skill", "my_skill")
    assert off.algorithm.symmetry_cfg is None
    assert on.algorithm.symmetry_cfg.data_augmentation_func == sb.MIRROR_FUNCS[robot]
    assert on.max_iterations == 7
    with pytest.raises(ValueError):
        sb.make_skill_rl_cfg("duck", "x")


def test_mirror_funcs_resolve():
    from rsl_rl.utils import resolve_callable

    for path in sb.MIRROR_FUNCS.values():
        assert callable(resolve_callable(path))


def test_upright_reward_targets_the_trunk():
    term = sb.upright_reward()
    assert term.weight > 0 and term.params["asset_cfg"].body_names == ("trunk_base",)
