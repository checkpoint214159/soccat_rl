"""Quiet-arm walking terms. Plain script: python tests/test_soccat_quiet_arms.py"""
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck.tasks import soccat_mimic as M

cfg = load_env_cfg("Mjlab-Velocity-Flat-SoCCat-V15-QuietArms")
cfg.scene.num_envs = 2
env = ManagerBasedRlEnv(cfg, device="cpu")
env.reset()
robot = env.scene["robot"]
rm = env.reward_manager
t = rm.get_term_cfg("arm_off_rest")
ids = t.params["asset_cfg"].joint_ids
names = [robot.joint_names[i] for i in (range(len(robot.joint_names))[ids] if isinstance(ids, slice) else ids)]
assert len(names) == 4 and all("shoulder" in n for n in names), names
q = robot.data.default_joint_pos.clone()
q[0, ids] += 0.05
q[1, ids] += 0.5
robot.write_joint_state_to_sim(q, torch.zeros_like(robot.data.joint_vel))
env.sim.forward(); env.scene.update(0.0)
v = t.func(env, **t.params)
assert abs(v[0]) < 1e-5 and abs(v[1] - 1.6) < 1e-3, v          # 5 cdeg is free; 4 x (0.5 - 0.1)
p = cfg.curriculum["quiet_arms"].params
for it, want in ((0, 0.0), (3000, 0.0), (3150, 0.5), (3300, 1.0), (9000, 1.0)):
    env.common_step_counter = it * 24
    M.ramp_weights(env, None, **p)
    assert abs(rm.get_term_cfg("arm_off_rest").weight - want * M.ARM_OFF_REST) < 1e-6
assert M.ARM_OFF_REST < 0 and M.ARM_SPEED < 0
for _ in range(5):
    env.step(torch.zeros(2, 16))
print("PASS", names)
