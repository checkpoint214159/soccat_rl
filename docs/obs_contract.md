# SoCCat observation and command contract

**68 inputs, 16 outputs, 50 Hz.** This is the layout in the code since issue #7: every SoCCat task trains
with it. Policies from before it have 67 or 69 inputs and have to be converted
(see [Older policies](#older-policies)).

## Why there is a contract

SoCCat's movements (walk, sit, get up, kick and so on) come from trained networks. Some networks do one
thing; others combine several, like v1.5's main policy, which walks, sits and gets up. The runtime
can swap networks while the robot runs, and it builds **one** observation vector for whichever is
active. So every SoCCat policy, single or combined, must read the same inputs in the same order and
write the same outputs. A policy with a different layout cannot be swapped in.

Rules that follow from this:

- **Same slots for every policy.** A policy that doesn't use a command slot still has it. Training
  fills it with tiny random values (never exactly zero, so the network's inputs stay alive for later
  use) and deployment feeds zeros. The gait clock is the exception: it always runs (see below).
- **Slots are never removed or reordered**. Adding slots changes the input width, so every
  policy already trained has to be retrained or converted.
- **Microduck is not affected.** Its 61-input / 14-output layout is fixed by Pollen's daemon.

## The vector at a glance

Actor observation = **54 proprioception values + the command block**, at 50 Hz.
Actions = **16 joint targets**.

| Indices | Block | Size | Values |
|---|---|---|---|
| 0–2 | `base_ang_vel` | 3 | body angular velocity (IMU: roll, pitch, yaw rates, rad/s) |
| 3–5 | `projected_gravity` | 3 | gravity direction in the body frame (x, y, z) |
| 6–21 | `joint_pos` | 16 | joint positions relative to the default (STAND) pose (rad) |
| 22–37 | `joint_vel` | 16 | joint velocities (rad/s) |
| 38–53 | `actions` | 16 | the policy's last action |
| 54–56 | `twist` | 3 | forward speed, sideways speed (m/s), turn rate (rad/s) |
| 57–58 | `head_pose` | 2 | neck_yaw, head_pitch offsets (rad). No policy uses them yet |
| 59 | `posture` | 1 | sit flag: 1 = sit and stay seated, 0 = stand up / walk |
| 60–65 | `body_pose` | 6 | trunk offset x, y, z (m), roll, pitch, yaw (rad). No policy uses them yet |
| 66–67 | `gait_clock` | 2 | sin, cos of the step phase |

### Joint order (positions, velocities, last action and actions)

This is the policy order: the order of the joints in the model's body tree, the same on v1.4 and v1.5.

| # | Joint | # | Joint |
|---|---|---|---|
| 0 | left_hip_yaw | 8 | right_knee |
| 1 | left_hip_roll | 9 | right_ankle |
| 2 | left_hip_pitch | 10 | neck_yaw |
| 3 | left_knee | 11 | head_pitch |
| 4 | left_ankle | 12 | left_shoulder_pitch |
| 5 | right_hip_yaw | 13 | left_shoulder_roll |
| 6 | right_hip_roll | 14 | right_shoulder_pitch |
| 7 | right_hip_pitch | 15 | right_shoulder_roll |

Actions are joint targets as offsets from the default pose, in this order. **The servo IDs and the
actuator (ctrl) order are different**: on v1.4 they differ at indices 13 and 14. Map by joint name, using
`RobotSpec.to_ctrl` / `from_ctrl` in `robot/specs.py`.

## Notes on the command blocks

**Sit flag.** The runtime sets it, and only offers sitting on a policy trained on it. `export` marks such
a policy with `sit_flag_obs` (the input's index) in the ONNX metadata.

**No get-up flag.** A policy that can get up does so by itself when it is lying down: it feels that from
gravity and its joints. So nothing has to decide for it when a fall is over.

**No arm slots.** The policy already controls the arms: they are 4 of its 16 outputs, and it senses their
angles. A command slot is only needed to *ask the policy* for an arm position. Nothing does so today:
gestures such as the playground's wave overwrite the policy's arm targets instead.

**The gait clock always runs**, in every task and every runtime: `phase += 0.02 / period` each step, wrapped
to [0, 1), with the period of `robot/soccat/ref_gait.npz`. Walkers trained on a reference gait step in time
with it; other policies learn to ignore it. It is not padded, because a policy trained on near-zero clock values
would be thrown far off by a running clock, and a runtime can't tell which kind it has.

## Older policies

Before issue #7, SoCCat used Microduck's command block: `twist` 3 (54–56), `head_pose` 4 (57–60),
`body_pose` 6 (61–66), which is 67 inputs; the Mimic walkers added the gait clock (67–68), which is 69. No
old policy has 68, so the width tells old from new.

- **They still run** in the playground and `scripts/soccat_rehearsal.py`, as they are. `publish`
  refuses them.
- **Converting** needs no retraining. `scripts/soccat_convert_layout.py old.onnx new.onnx` moves the
  first layer's columns and checks that the actions stay the same. Add `--sit-from-vx` for the separate
  sit/stand policies, whose sit flag was the forward speed. It also converts `.pt` checkpoints, to
  continue training from them or to use them as teachers.
- **Policies that need a get-up flag** (`v15-all-in-one`) can't be converted: there is no slot for it.

## Mirror (left-right symmetry) rules

The mirror loss (`tasks/symmetry.py`) needs to know how each value changes when the robot and its
world are mirrored left to right. Values either keep their sign (+), flip it (−), or swap with
their partner on the other side.

| Block | Rule |
|---|---|
| Angular velocity | roll −, pitch +, yaw − |
| Gravity | x +, y −, z + |
| Joints (×3 blocks and actions) | left and right swap. Every leg joint flips; neck_yaw flips; head_pitch and the shoulders keep their sign. These signs are computed from the model's joint axes, not written by hand |
| `twist` | forward +, sideways −, turn − |
| `head_pose` | neck_yaw −, head_pitch + |
| `posture` | sit flag + (it has no left or right) |
| `body_pose` | x +, y −, z +, roll −, pitch +, yaw − |
| `gait_clock` | both − (the other foot leads: the phase moves half a cycle) |

## Where this lives in the code

- `robot/specs.py`: `SOCCAT_COMMAND` lists the command blocks, each with its name and mirror rule. Sizes,
  the manifest's layout block, `obs_slice()` lookups and the mirror table all derive from it.
- `tasks/soccat_commands.py`: gives a task these blocks (`apply_soccat_commands`). Every SoCCat task goes
  through it.
- `tasks/symmetry.py`: the mirror table, built from the model's joint axes and `SOCCAT_COMMAND`.
- `tests/test_soccat_specs.py`, `tests/test_symmetry.py`: check the numbers above, and that the spec, every
  SoCCat task and the mirror table agree.
