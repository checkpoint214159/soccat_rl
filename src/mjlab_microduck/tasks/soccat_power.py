"""Costs that keep SoCCat's servo current down (v1.5: 16 XL330 on one regulated 5 V supply).

The supply is shared, so what trips it is many servos pushing at the same moment, which per-joint terms do not see.
Three costs (>= 0, negative weights):

- joint_torques_l2: sum of squared joint torques.
- joint_torque_rate_l2: how fast they change. Tasks that already have this term keep theirs.
- supply_current: the highest current of all servos together within the control step, above SUPPLY_FREE_A.

They fade in, so that they do not tax a skill that is still being discovered. Sized on rollouts of the 2026-12 main policy,
not by a training run: see WEIGHTS.

The current is the servo model's (FrictionDRBamActuator.supply_current). It has not been compared with a measurement.
"""
from __future__ import annotations

import torch
from mjlab.managers import CurriculumTermCfg, RewardTermCfg

from mjlab_microduck.tasks import mdp as microduck_mdp

SUPPLY_FREE_A = 4.0   # walking stays below it but for spikes (median peak 1.9 A); the converter in use is rated 6 A at most
WEIGHTS = {"joint_torques_l2": -0.5, "joint_torque_rate_l2": -1.0, "supply_current": -0.2}
# What they cost the 2026-12 policies (5 V, P gain 590, 48 robots): walking 0.28 per s of 9.1 in total (0.15, 0.12 and 0.01:
# only spikes pass 4 A); getting up 1.2 in the first second and 0.7 in the next from supply_current, standing pays ~9 per s.


def supply_peak(env) -> torch.Tensor:
    """Highest supply current of each env within this env step, A. Any number of readers per step."""
    step, peak = getattr(env, "_supply_peak", (None, None))
    if step != env.common_step_counter:
        peak = sum(a.pop_supply_current_peak() for a in env.scene["robot"].actuators
                   if hasattr(a, "pop_supply_current_peak"))
        peak = torch.nan_to_num(peak, nan=0.0, posinf=0.0)
        env._supply_peak = (env.common_step_counter, peak)
    return peak


def supply_current_excess(env, free: float = SUPPLY_FREE_A) -> torch.Tensor:
    """Cost: A above `free` drawn by all servos together, at the worst moment of the step."""
    return (supply_peak(env) - free).clamp(min=0.0)


def add_power_costs(cfg, start: int, iters: int = 1000, play: bool = False):
    """Add the costs, fading in between iterations `start` and `start + iters` (play: in full). Calling it again on the
    same cfg moves the fade."""
    from mjlab_microduck.tasks.soccat_mimic import ramp_weights

    old = cfg.curriculum.get("power_costs")
    mine = set(old.params["terms"]) if old else set()
    funcs = {"joint_torques_l2": microduck_mdp.joint_torques_l2, "joint_torque_rate_l2": microduck_mdp.joint_torque_rate_l2,
             "supply_current": supply_current_excess}
    terms = {k: w for k, w in WEIGHTS.items() if k in mine or k not in cfg.rewards}
    for k, w in terms.items():
        cfg.rewards[k] = RewardTermCfg(func=funcs[k], weight=w if play else 0.0, params={})
    if not play:
        cfg.curriculum["power_costs"] = CurriculumTermCfg(
            func=ramp_weights, params={"terms": terms, "start": start * 24, "steps": iters * 24})
    return cfg
