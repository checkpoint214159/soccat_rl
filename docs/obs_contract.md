# SoCCat observation and command contract

**Status: DRAFT (issue #7).** The proprioception and actions below are settled. The command
block is still a placeholder: the team needs to agree it, and four decisions are open (see
[Decisions needed](#decisions-needed)). Until then, treat any SoCCat policy as an experiment.

## Why there is a contract

SoCCat runs one skill at a time (walk, kick, get up and so on), each a separate network, and the
robot switches between them while it runs. The runtime builds **one** observation vector and gives it to
whichever skill is active. So every SoCCat skill must read the same inputs in the same order, and
write the same outputs. A skill with a different layout cannot be swapped in.

Rules that follow from this:

- **Same slots for every skill.** A skill that doesn't use a command slot still has it. Training
  fills it with tiny random values (never exactly zero, so the network's inputs stay alive for later
  use) and deployment feeds zeros.
- **Slots are never removed or reordered** once agreed. Adding slots changes the input width, so every
  policy already trained has to be retrained or converted.
- **Microduck is not affected.** Its 61-input / 14-output layout is fixed by Pollen's daemon.

## The vector at a glance

Actor observation = **54 proprioception values + the command block**, at 50 Hz.
Actions = **16 joint targets**.

| Indices | Block | Size | Settled? |
|---|---|---|---|
| 0–2 | Body angular velocity (IMU: roll, pitch, yaw rates) | 3 | yes |
| 3–5 | Gravity direction in the body frame (x, y, z) | 3 | yes |
| 6–21 | Joint positions, relative to the default (STAND) pose | 16 | yes |
| 22–37 | Joint velocities | 16 | yes |
| 38–53 | Last action | 16 | yes |
| 54– | Command block | see below | **no** |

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

## Command block

### Today: the placeholder (13 values, 67 inputs)

SoCCat currently uses Microduck's command block as it is:

| Indices | Block | Values | Used by SoCCat? |
|---|---|---|---|
| 54–56 | `twist` | forward speed (m/s), sideways speed (m/s), turn rate (rad/s) | yes: walking |
| 57–60 | `head_pose` | 4 head joint offsets (Microduck's neck_pitch, head_pitch, head_yaw, head_roll) | no: SoCCat has 2 head joints |
| 61–66 | `body_pose` | trunk offset x, y, z (m), roll, pitch, yaw (rad) | not yet |

The Mimic walking tasks also add a 2-value **gait clock** (sin and cos of the step phase) at 67–68,
giving 69 inputs. The publish tool refuses those 69-input policies today.

### Proposed: 17 values, 71 inputs

| Indices | Block | Values | Why |
|---|---|---|---|
| 54–56 | `twist` | forward, sideways, turn | fixed by the issue |
| 57–58 | `head_pose` | neck_yaw, head_pitch offsets (rad) | fixed by the issue: SoCCat's 2 head joints |
| 59–62 | `arm_pose` | left shoulder pitch, left shoulder roll, right shoulder pitch, right shoulder roll offsets (rad) | arms need commands sooner or later, and adding slots later breaks every policy |
| 63–68 | `body_pose` | x, y, z, roll, pitch, yaw | keeps Microduck's body-pose skills portable |
| 69–70 | `gait_clock` | sin, cos of the step phase | the Mimic walking tasks need it; others pad it |

Unused slots cost one input each, while a missing slot costs a retrain of every skill. So the proposal
leans towards including slots.

## Decisions needed

1. **Arm command slots now or later?** Proposed: now (4 slots, the shoulder offsets). Alternative: a
   different meaning, such as hand position targets.
2. **Gait clock slots?** Proposed: yes, at the end. If no, the Mimic walking tasks need another way to
   know the step phase, or won't be deployable.
3. **Keep the 6 body-pose slots?** Proposed: yes. If no, the vector shrinks to 65 inputs.
4. **What happens to the policies trained on 67/69 inputs?** Proposed: they stay experiments.
   What they taught us (rewards, weight margins, mirror loss) carries over. The networks would need
   retraining, or converting by giving new inputs zero weights, which keeps their behaviour but can't
   make them respond to the new commands.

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
| `head_pose` (proposed, 2 values) | neck_yaw −, head_pitch + |
| `arm_pose` (proposed) | left and right swap; signs + (like the shoulder joints) |
| `body_pose` | x +, y −, z +, roll −, pitch +, yaw − |
| `gait_clock` | both − (the other foot leads: the phase moves half a cycle) |

## Where this lives in the code

- `robot/specs.py`: `SOCCAT_COMMAND` lists the command blocks, each with its name and mirror rule.
  **Changing the layout means editing this list.** Sizes, the manifest's layout block, `obs_slice()`
  lookups and the mirror table all derive from it.
- `tasks/symmetry.py`: the mirror table, built from the model's joint axes and `SOCCAT_COMMAND`.
- `tests/test_soccat_specs.py`, `tests/test_symmetry.py`: check that the spec, the env's observation
  terms and the mirror table agree.

After the layout is agreed, the SoCCat env (command terms), the rehearsal and playground scripts
(which still assume 67/69 inputs) and the publish checks get updated in one change.
