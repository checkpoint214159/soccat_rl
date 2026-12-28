"""The 5 V supply: per-servo current cap, supply current measurement, and the costs that price it (tasks/soccat_power.py)."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from bam.model import load_model

import mjlab.tasks  # noqa: F401  (first: it loads our task package; circular import otherwise)
from mjlab_microduck.bam_servos import limit_supply_current
from mjlab_microduck.robot.soccat_v15_constants import SOCCAT_V15_WALK_ROBOT_CFG
from mjlab_microduck.tasks import soccat_power as sp


def _xl330(volts=5.0, kp=590.0):
    m = load_model(motor_name="xl330", model="m6")
    m.actuator.vin, m.actuator.kp = volts, kp
    return m


def _supply_amps(m, error, speed):
    a = m.actuator
    v = a.compute_control(error, np.zeros_like(speed), speed, 0.005)
    return v * a.compute_torque(v, True, 0.0, speed) / m.kt.value / a.vin


def test_cap_holds_each_servos_supply_current_and_changes_nothing_below_it():
    speed = np.array([0.0, 0.0, 2.0, -3.0])
    big, small = np.full(4, 3.0), np.full(4, 0.02)
    free, capped = _xl330(), limit_supply_current(_xl330(), 0.6)
    for k, p in free.get_parameters().items():
        assert capped.get_parameters()[k].value == p.value           # the fitted servo, not another one
    assert _supply_amps(free, big, speed).max() > 1.0
    assert _supply_amps(capped, big, speed).max() == pytest.approx(0.6)
    np.testing.assert_allclose(_supply_amps(capped, small, speed), _supply_amps(free, small, speed))


@pytest.mark.parametrize("amps", [0.0, -1.0])
def test_cap_must_be_positive(amps):
    with pytest.raises(ValueError):
        limit_supply_current(_xl330(), amps)


def test_peak_is_read_once_per_step_and_shared_between_readers():
    peaks = iter([torch.tensor([1.0, 9.0]), torch.tensor([5.0, float("nan")])])
    act = SimpleNamespace(pop_supply_current_peak=lambda: next(peaks))
    env = SimpleNamespace(common_step_counter=1, scene={"robot": SimpleNamespace(actuators=[act])})
    assert sp.supply_current_excess(env, free=4.0).tolist() == [0.0, 5.0]
    assert sp.supply_peak(env).tolist() == [1.0, 9.0]
    env.common_step_counter = 2
    assert sp.supply_current_excess(env, free=4.0).tolist() == [1.0, 0.0]


def _tasks():
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks
    return list_tasks()


def test_v15_tasks_have_the_costs_and_no_other_robot_does():
    from mjlab.tasks.registry import load_env_cfg
    seen = 0
    for name in _tasks():
        cfg = load_env_cfg(name)
        assert ("supply_current" in cfg.rewards) == ("SoCCat-V15" in name), name
        if "SoCCat-V15" not in name:
            continue
        seen += 1
        assert {"joint_torques_l2", "joint_torque_rate_l2", "supply_current"} <= set(cfg.rewards), name
        terms = cfg.curriculum["power_costs"].params["terms"]
        assert all(w < 0 for w in terms.values()) and all(cfg.rewards[k].weight == 0.0 for k in terms), name
        assert load_env_cfg(name, play=True).rewards["supply_current"].weight < 0, name
        # One owner per weight: two curricula on one term would overwrite each other.
        others = {c.params.get("reward_name") for k, c in cfg.curriculum.items() if k != "power_costs"}
        assert not others & set(terms), name
    assert seen >= 15


def test_env_measures_the_current_and_the_cap_lowers_it():
    """Two robots thrown at far targets, with and without a cap: the peak falls below 16 caps and above no robot at all."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg
    _tasks()
    peaks = {}
    for cap in (None, 0.5):
        cfg = load_env_cfg("Mjlab-Velocity-Flat-SoCCat-V15")
        cfg.scene.num_envs = 2
        robot = cfg.scene.entities["robot"]
        acts = tuple(replace(a, supply_current_limit=cap) for a in robot.articulation.actuators)
        cfg.scene.entities = {"robot": replace(robot, articulation=replace(robot.articulation, actuators=acts))}
        env = ManagerBasedRlEnv(cfg, device="cpu")
        try:
            env.reset()
            top = torch.zeros(2)
            for k in range(10):
                env.step(torch.full((2, 16), 1.0 if k % 2 else -1.0))
                top = torch.maximum(top, sp.supply_peak(env))
            peaks[cap] = top
            volts = env.scene["robot"].actuators[0].vin_tensor
            assert (volts >= 4.5).all() and (volts <= 5.0).all()
        finally:
            env.close()
    assert (peaks[None] > 8.0).all() and (peaks[0.5] <= 16 * 0.5 + 1e-3).all() and (peaks[0.5] > 1.0).all()


def test_v15_trains_with_the_agreed_cap():
    assert SOCCAT_V15_WALK_ROBOT_CFG.articulation.actuators[0].supply_current_limit == 0.6
