"""SoCCat exploration experiments (PROTOTYPE, local only).

All train the real 995 g v1.4 model from scratch (variant "base", free arms), the setup that froze
with the stock microduck recipe. Each changes one thing:

- Explore:    PPO entropy_coef 0.01 -> 0.03 and desired_kl 0.01 -> 0.02 (keeps the action noise up
              longer; the adaptive LR no longer clamps bigger updates as hard).
- Sym:        left-right mirror loss (rsl_rl symmetry_cfg) with SoCCat's own permutation/sign table.
- AntiFreeze: tighter linear-velocity tracking early. With the stock std 0.316, standing still under
              a 0.2 m/s command keeps exp(-0.04/0.1) = 67 % of the tracking reward, so freezing is a
              cheap, safe optimum. std 0.15 drops that to 17 %; it relaxes back to stock by iter 700.
"""

from dataclasses import replace

import torch
from tensordict import TensorDict

from mjlab.managers.curriculum_manager import CurriculumTermCfg

from mjlab_microduck.tasks.soccat_velocity_env_cfg import SoccatRlCfg, make_soccat_velocity_env_cfg

# ---------------------------------------------------------------------------------------------
# Mirror (left-right) table for the 67-D SoCCat actor observation and 16-D action.
# Joint order (= actuator order): 0-4 L hip_yaw, hip_roll, hip_pitch, knee, ankle; 5-9 the same R;
# 10 neck_yaw; 11 head_pitch; 12 L sh pitch; 13 L sh roll; 14 R sh pitch; 15 R sh roll.
# Signs computed from the world-frame joint axes at STAND (mirror of a rotation about a is a rotation
# about -M a, M = diag(1,-1,1)): every leg joint -1, neck_yaw -1, head_pitch +1, all shoulders +1.
# The STAND defaults are mirror-consistent under these signs (L/R hip_pitch, knee, ankle opposite;
# shoulder_roll equal), so relative joint positions mirror the same way.
# ---------------------------------------------------------------------------------------------
JOINT_PERM = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 10, 11, 14, 15, 12, 13]
JOINT_SIGN = [-1.0] * 10 + [-1.0, 1.0, 1.0, 1.0, 1.0, 1.0]


def _obs_tables(extra: int = 0):
    """extra: trailing dims appended after the 67 stock ones that mirror unchanged (e.g. a gait clock
    whose phase is swapped L/R by the caller)."""
    perm = [0, 1, 2, 3, 4, 5]
    sign = [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]  # ang vel: roll, yaw flip; gravity: y flips
    for base in (6, 22, 38):  # joint_pos, joint_vel, last_action
        perm += [base + j for j in JOINT_PERM]
        sign += JOINT_SIGN
    perm += list(range(54, 67))
    sign += [1.0, -1.0, -1.0]                  # twist: vy, wz flip
    sign += [1.0, 1.0, -1.0, -1.0]             # head command (microduck layout): yaw, roll flip
    sign += [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]  # body command: y, roll, yaw flip
    perm += list(range(67, 67 + extra))
    sign += [1.0] * extra
    return perm, sign


_cache: dict = {}


def _mirror_fn(extra: int, phase_shift: bool):
    def fn(env, obs: TensorDict | None, actions: torch.Tensor | None):
        aug_obs = aug_act = None
        if obs is not None:
            a = obs["actor"]
            key = (a.device, extra)
            if key not in _cache:
                p, s = _obs_tables(extra)
                _cache[key] = (torch.tensor(p, device=a.device), torch.tensor(s, device=a.device))
            p, s = _cache[key]
            m = a[:, p] * s
            if phase_shift:  # gait clock [sin, cos] of phase: mirrored gait is half a cycle ahead
                m[:, 67:69] = -m[:, 67:69]
            c = obs["critic"]
            aug_obs = TensorDict({"actor": torch.cat([a, m]), "critic": torch.cat([c, c])},
                                 batch_size=[a.shape[0] * 2], device=a.device)
        if actions is not None:
            key = (actions.device, "act")
            if key not in _cache:
                _cache[key] = (torch.tensor(JOINT_PERM, device=actions.device),
                               torch.tensor(JOINT_SIGN, device=actions.device))
            p, s = _cache[key]
            aug_act = torch.cat([actions, actions[:, p] * s])
        return aug_obs, aug_act
    return fn


soccat_vel_symmetry = _mirror_fn(0, False)
soccat_clock_symmetry = _mirror_fn(2, True)


def _sym_cfg(func: str) -> dict:
    return {"use_data_augmentation": False, "use_mirror_loss": True, "mirror_loss_coeff": 0.5,
            "data_augmentation_func": func}


SoccatExploreRlCfg = replace(SoccatRlCfg, algorithm=replace(SoccatRlCfg.algorithm, entropy_coef=0.03, desired_kl=0.02))
# tyro cannot carry a mixed-type dict default through the CLI, so the symmetry cfg is injected by the
# runner (train_cfg is a plain dict there) rather than set on the RL cfg dataclass.
def make_sym_runner(base_runner, func: str):
    class _SymRunner(base_runner):
        def __init__(self, env, train_cfg: dict, *args, **kwargs):
            train_cfg["algorithm"]["symmetry_cfg"] = _sym_cfg(func)
            super().__init__(env, train_cfg, *args, **kwargs)
    return _SymRunner


# ---------------------------------------------------------------------------------------------
# AntiFreeze: staged std of the linear-velocity tracking reward.
# ---------------------------------------------------------------------------------------------
TRACK_STD_STAGES = [
    {"step": 0, "std": 0.15},
    {"step": 400 * 24, "std": 0.22},
    {"step": 700 * 24, "std": 0.316},
]


def reward_param_stages(env, env_ids, reward_name: str, param: str, stages: list[dict]):
    del env_ids
    cur = stages[0][param]
    for st in stages:
        if env.common_step_counter >= st["step"]:
            cur = st[param]
    env.reward_manager.get_term_cfg(reward_name).params[param] = cur
    return torch.tensor(cur)


def add_track_std_curriculum(cfg, stages=TRACK_STD_STAGES):
    cfg.rewards["track_linear_velocity"].params["std"] = stages[0]["std"]
    cfg.curriculum["track_lin_std"] = CurriculumTermCfg(
        func=reward_param_stages,
        params={"reward_name": "track_linear_velocity", "param": "std", "stages": stages})
    return cfg


def make_soccat_antifreeze_env_cfg(play: bool = False):
    cfg = make_soccat_velocity_env_cfg(play=play)
    if not play:
        add_track_std_curriculum(cfg)
    return cfg
