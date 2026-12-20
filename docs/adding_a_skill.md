# Adding a skill

**Status: DRAFT (issue #7).** The steps are complete; the worked example has passed its smoke test
but has not finished a full training run yet. Sections marked *after training* get filled in then.

This guide takes you from "I want the robot to do X" to a trained, exported policy, using the
**Microduck crouch** as the running example
([`tasks/microduck_crouch_env_cfg.py`](../src/mjlab_microduck/tasks/microduck_crouch_env_cfg.py),
task `Mjlab-Crouch-Flat-MicroDuck`). Read that file alongside this guide: it is short on purpose.

Before you start, skim `AGENTS.md`, mainly "Reward design" and "Sim2real footguns". Every rule there
was learned the hard way, and this guide points to them rather than repeating them.

## 1. What a skill is

In this guide, a skill is **one policy**: one network, trained here, exported to one ONNX file, and
published with a small `manifest.json`. The robot's runtime swaps between policies (walk, stand,
crouch, kick...); a policy never knows the others exist.

Several skills can also be combined into one network afterwards, as SoCCat v1.5's all-in-one policy does
(`scripts/soccat_combine_skills.py`: walk, sit and get up, distilled from separately trained policies).
The runtime then picks the movement with a command flag instead of a swap. You still train each skill on
its own first, as described here, and the observation contract is the same for both.

What a skill must respect:

- **The observation contract** ([`docs/obs_contract.md`](obs_contract.md)). Every skill for a robot reads
  the same inputs in the same order: body sensing, then the command blocks. A skill that doesn't use a
  command block still has it. You never add, remove or reorder inputs in a skill. On SoCCat, the last
  block is a gait clock that always runs; a skill that doesn't need it can ignore it.
- **The same simulated robot.** Domain randomisation, sensor noise and delays and the actuator model
  must match the other skills, or the policy works in the viewer and fails on the robot. You get this
  for free by starting from the base config (step 3).
- **How it ends.** Decide now whether it is `episodic` (does something, then ends: a crouch, a roll,
  getting up; it has a fixed duration) or `perpetual` (runs until switched away: walking, standing).
  The crouch is episodic, 3 s on the robot.

## 2. Check the physics before training

The biggest time-saver (AGENTS.md "Verify physics assumptions in sim BEFORE training"). For the crouch:

- **Measure targets off the model, never guess them.** `CROUCH_Z` (trunk height in the crouch) was
  computed from the model with both soles flat, not estimated, and
  [`tests/test_crouch_cfg.py`](../tests/test_crouch_cfg.py) recomputes it so it can't drift when the model
  changes. A 5 mm-wrong target height once cost days.
- **Check the target is reachable and sensible**: inside the joint limits, centre of mass over the feet,
  left-right symmetric if the skill is.
- **Find out whether the pose holds by itself.** It doesn't, for the crouch: with the servos holding fixed
  targets, the joints sag 0.1-0.2 rad and the robot tips over within a second (so does plain standing).
  That is fine, but it means the policy must learn to balance, so expect it to need real training, not
  just to "go to the pose".

A short script with `mujoco` (forward kinematics, or a fixed-target hold for a few seconds from noisy
starts, checking the **tilt**, not just the height) is usually enough.

## 3. Start from the base config

Make a file `tasks/<robot>_<skill>_env_cfg.py` and start from `skill_base`
([`tasks/skill_base.py`](../src/mjlab_microduck/tasks/skill_base.py)):

```python
from mjlab_microduck.tasks.skill_base import make_skill_env_cfg, make_skill_rl_cfg, upright_reward

def make_microduck_crouch_env_cfg(play: bool = False):
    cfg = make_skill_env_cfg("microduck", play=play, episode_length_s=4.0)
    ...  # your rewards (step 4)
    return cfg

MicroduckCrouchRlCfg = make_skill_rl_cfg("microduck", "microduck_crouch", symmetric=True)
```

`make_skill_env_cfg(robot)` (`"microduck"` or `"soccat"`) gives you:

| You get | You don't get |
|---|---|
| The robot, its actuators and servo models | Any task reward |
| Domain randomisation and its ramps | Walking rewards (velocity tracking, feet terms, the walking pose term) |
| Sensor noise, delays, the critic's extra inputs, NaN guards | Walking curricula |
| The full observation contract, with every command block padded | `upright` (add `upright_reward()` if your skill stays on its feet) |
| Endings: time out, fell over (tilt > 70°), NaN | |
| Generic penalties: action rate, joint limits, self collision, trunk spin, angular momentum | |

Options:

- `robot_cfg=`: a different robot model, e.g. one where more than the feet can touch the floor
  (`MICRODUCK_STANDUP_ROBOT_CFG`), for skills that kneel, sit or roll. The default model only gives the
  feet collision geometry: the rest of the robot passes through the floor.
- `episode_length_s=`: a bit longer than the skill takes on the robot, so it learns to finish and stay.
- **Using a command block**: the base samples every block in tiny ranges. If your skill reads one
  (say, a kick direction in `twist`), widen that block's ranges in `cfg.commands[...]` yourself.
- **Changing the start state, pushes or endings**: edit `cfg.events` / `cfg.terminations` as usual.
  A skill that starts lying down must drop the `fell_over` ending.

`make_skill_rl_cfg(robot, experiment_name, symmetric=..., max_iterations=1000)` gives the PPO settings
every skill uses. Give each skill its own `experiment_name` (its log folder and W&B run name).

## 4. Write the rewards

The reward is what the robot is paid for at every step. RL optimises exactly what you write, including
every loophole, so the main job is saying precisely what counts as doing the skill.

### The helpers

All in [`tasks/mdp.py`](../src/mjlab_microduck/tasks/mdp.py) ("Skill framework" section). They pick joints
**by name** (exact or regex), so they work on both robots:

| Helper | Pays | Weight |
|---|---|---|
| `joint_pose_gaussian(target, std, joints)` | Closeness to a joint pose, 0 to 1. Unlisted joints aim for the default pose | positive |
| `joint_pose_l1(target, joints)` | Minus the mean joint error (rad): a steady pull from anywhere | positive (it's already negative) |
| `ProgressReward(potential, max_rate)` | Only **improvement** of a quantity per second: holding pays 0, going back is charged | positive |
| `ContactGated(func, params, require, require_all, forbid)` | Another term, only while contact conditions hold | the wrapped term's |

Potentials for `ProgressReward`: `upright_potential`, `height_potential`, `lowering_potential(target)`,
`joint_pose_potential(target)`, or any function of the env you write.

### The crouch, term by term

```python
r["crouch_pose"]    = joint_pose_gaussian, target=CROUCH_POSE, std=0.4, weight 2.0
r["crouch_pose_l1"] = joint_pose_l1,       target=CROUCH_POSE,          weight 1.0
r["crouch_height"]  = height_target_gaussian, target=CROUCH_Z, std=0.01, weight 1.0
r["lowering"]       = ContactGated(ProgressReward(lowering_potential to CROUCH_Z, max_rate=0.1 m/s),
                                   require_all=["feet_ground_contact"]),  weight 50
r["upright"]        = upright_reward()                                    weight 2.0
r["impact"]         = trunk_vertical_accel_penalty                        weight 0.02
```

Why each is there:

- **Pose: a Gaussian plus an L1.** The Gaussian is precise near the target but flat far away; the L1
  pulls from anywhere. One fixed target from the first step (AGENTS.md: no waypoints, the policy camps
  at them).
- **Height**, so it doesn't reach the joint angles by leaning or lifting a foot.
- **Lowering progress, only with both feet on the floor.** A small push to start moving. Because it pays
  for *change*, holding still earns nothing, so it can't be farmed; because it's gated on both feet, a
  hop or a stagger earns nothing. Its total over an episode is just 50 × 0.02 m = 1, small next to the
  pose terms (~5 per second): a nudge, not the goal. The rate cap stops a fast drop from paying more.
- **Upright**, so it doesn't bow forward to lower the trunk.
- **Impact** (|vertical acceleration|), so it lowers smoothly instead of dropping.

### Rules that save weeks (details in AGENTS.md)

- **Check the sign.** Two kinds of penalty: functions that return a cost (≥ 0) take a **negative**
  weight; ones that already return a negative value (`*_l1`, `*_penalty`) take a **positive** weight.
  Getting it backwards rewards the fault, and the policy will farm it. Check on every run: every
  penalty's `Episode_Reward/...` must be ≤ 0.
- **Never pay for being in a bad state** (fallen, low, lying down): the policy parks there. Pay for
  progress out of it instead (`ProgressReward`).
- **No jackpots**: a "reach X" reward that pays every step once there invites violent shortcuts. Cap the
  rate, gate it, or pay progress.
- **Say what counts in hard conditions** (contacts, orientation), not in small penalties. If a roll only
  counts while touching the ground, gate it with `ContactGated`.
- **Gaussian std** ≈ the error you still care about, not the largest error.
- **Penalties that block motion** (`body_ang_vel`, `angular_momentum`): turn them down for dynamic skills,
  and introduce smoothness penalties only after the skill is discovered.

## 5. Symmetry: on or off

`make_skill_rl_cfg(..., symmetric=True)` adds the mirror loss: the policy is penalised when the mirrored
situation doesn't get the mirrored response, which discourages limping, drifting and favouring one side.

- **On** for skills with no preferred side: the crouch, standing, walking, a forward roll.
- **Off** for one-sided skills: a right-foot kick, a wave with the left arm.
- If you turn it on, make sure the skill's targets are symmetric too (the crouch test checks
  `CROUCH_POSE` is its own mirror image).

The mirror tables are built from the robot model and the contract ([`tasks/symmetry.py`](../src/mjlab_microduck/tasks/symmetry.py));
you never edit them for a new skill.

## 6. Register and test

**Register** the task in [`tasks/__init__.py`](../src/mjlab_microduck/tasks/__init__.py):

```python
from .microduck_crouch_env_cfg import make_microduck_crouch_env_cfg, MicroduckCrouchRlCfg

register_mjlab_task(
    task_id="Mjlab-Crouch-Flat-MicroDuck",
    env_cfg=make_microduck_crouch_env_cfg(),
    play_env_cfg=make_microduck_crouch_env_cfg(play=True),
    rl_cfg=MicroduckCrouchRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
```

`uv run list-envs` should now show it.

**Write config tests** (`tests/test_<skill>_cfg.py`, CPU only; see `tests/test_crouch_cfg.py`): targets
recomputed from the model, joints inside their limits, reward weights with the intended signs, sensors
the rewards use exist. Run them with `uv run --with pytest pytest tests/`.

**Smoke test** before any real run (~2 min on CPU, catches most config errors):

```bash
WANDB_MODE=disabled uv run train Mjlab-Crouch-Flat-MicroDuck --gpu-ids None \
    --env.scene.num-envs 64 --agent.max-iterations 5 --agent.logger tensorboard
```

Look for: no errors or NaN, every reward term listed under `Episode_Reward/`, every penalty ≤ 0, and
`Mean symmetry loss` if symmetry is on. (`--gpu-ids None` runs on the CPU; drop it on a GPU machine.)

## 7. Train

```bash
uv run train Mjlab-Crouch-Flat-MicroDuck --env.scene.num-envs 4096
```

Add `--hf-jobs` to run on Hugging Face Jobs instead of a local GPU. Budgets (AGENTS.md): simple episodic
skills about 1000 iterations at 4096 envs; gaits and recovery 4000-6000.

What to watch in W&B (project `soccat`):

- `Mean reward` rising **and** the main task terms (`crouch_pose`, `crouch_height`) growing. Total reward
  can rise on penalties alone while the skill never happens.
- `Mean episode length`: for the crouch it should climb to the full episode (falls end episodes early).
- `Episode_Termination/fell_over` falling.
- Every penalty ≤ 0.
- A metric that steps down exactly at a curriculum stage means the stage came too early.

Then watch the policy, because numbers can pass while the motion looks wrong:

```bash
uv run play Mjlab-Crouch-Flat-MicroDuck --wandb-run-path <entity/project/run_id>
```

Expect a few rounds of reward fixes: the policy finds a loophole, you close it, you retrain. That is
normal (AGENTS.md "expect 2-5 iterations of reward-hacking whack-a-mole").

*After training: the crouch run's curves, how many iterations it took, and what had to change.*

## 8. Export and publish

**Always export with the script**: it bakes the observation normaliser into the ONNX, and a hand
conversion silently produces a policy that works in `play` and fails on the robot.

```bash
uv run scripts/export.py Mjlab-Crouch-Flat-MicroDuck --wandb-run-path <...> --checkpoint 1000
```

Rehearse it on the CPU simulator with the robot's real actuator model and delays before touching the
robot (`scripts/infer_policy.py`; see AGENTS.md "Commands"). Then publish:

```bash
uv run publish --task Mjlab-Crouch-Flat-MicroDuck --wandb-run-path <...> --checkpoint 1000 \
    --repo <user>/microduck-crouch --kind episodic --duration-s 3.0
```

`publish` checks the input and output widths against the robot's contract, runs the policy for a few
steps, and refuses a policy that doesn't fit. It shares nothing else unless you ask (training
checkpoints: `docs/training_checkpoints.md`).

*After training: the exported crouch's rehearsal results.*

## Checklist

- [ ] Episodic or perpetual decided; duration known
- [ ] Targets measured off the model; pose checked (limits, balance, symmetry)
- [ ] `make_skill_env_cfg(robot)`; command blocks you use widened, the rest left padded
- [ ] Rewards from the helpers; every weight's sign checked
- [ ] Symmetry on only if the skill has no preferred side
- [ ] Registered; `list-envs` shows it; config tests pass
- [ ] Smoke test clean (no NaN, penalties ≤ 0)
- [ ] Trained; curves and video both look right
- [ ] Exported with `scripts/export.py`; rehearsed; published with the right `--kind`
