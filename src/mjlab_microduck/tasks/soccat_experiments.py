"""SoCCat exploration experiments.

All train the real 995 g v1.4 model from scratch (variant "base", free arms), the setup that froze
with the stock microduck recipe. Each changes one thing:

- Explore:    PPO entropy_coef 0.01 -> 0.03 and desired_kl 0.01 -> 0.02 (keeps the action noise up
              longer; the adaptive LR no longer clamps bigger updates as hard).
- Sym:        left-right mirror loss (rsl_rl symmetry_cfg) with SoCCat's mirror table (tasks/symmetry.py).
- AntiFreeze: tighter linear-velocity tracking early. With the stock std 0.316, standing still under
              a 0.2 m/s command keeps exp(-0.04/0.1) = 67 % of the tracking reward, so freezing is a
              cheap, safe optimum. std 0.15 drops that to 17 %; it relaxes back to stock by iter 700.
"""

from dataclasses import replace

import torch

from mjlab.managers.curriculum_manager import CurriculumTermCfg

from mjlab_microduck.tasks.soccat_velocity_env_cfg import SoccatRlCfg, make_soccat_velocity_env_cfg
from mjlab_microduck.tasks.symmetry import soccat_clock_symmetry, soccat_symmetry  # noqa: F401

# Mirror (left-right) loss: the tables live in tasks/symmetry.py (built from the model's joint axes and
# the spec's command blocks). These names are kept because past runs' configs record them.
soccat_vel_symmetry = soccat_symmetry
SoccatExploreRlCfg = replace(SoccatRlCfg, algorithm=replace(SoccatRlCfg.algorithm, entropy_coef=0.03, desired_kl=0.02))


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
