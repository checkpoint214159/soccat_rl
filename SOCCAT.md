# SoCCat sim and training

Fork of [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) (mjlab + PPO), adapted for SoCCat. Upstream is kept as the `upstream` remote so their fixes can be merged in. Read `AGENTS.md` before building any env; its reward and sim2real rules apply as is.

## Layout

| Path | What |
|---|---|
| `src/mjlab_microduck/robot/soccat/robot.yaml`, `assets/` | Synced copies of the umbrella repo's `robot.yaml` and `hardware/stl`. Edit the originals, then run `tools/sync_sim.py` there. |
| `src/mjlab_microduck/robot/soccat/build_mjcf.py` | MJCF generator, reads `robot.yaml` |
| `src/mjlab_microduck/robot/soccat/robot_soccat.xml`, `scene_soccat.xml` | Generated model (feet-only collision, like `robot_walk.xml`) |
| `src/mjlab_microduck/robot/soccat/assets/` | v0.8 printable STLs (mm, B frame, assembled position) |
| `scripts/soccat_check.py` | Pre-training physics checks: mass, CoM, joint signs, STAND proposal, microduck comparison |
| `docs/soccat_render_v08.png` | Zero pose and STAND proposal, rendered |

```bash
cd src/mjlab_microduck/robot/soccat && uv run --no-project --with mujoco --with numpy --with pyyaml python build_mjcf.py
uv run --no-project --with mujoco --with numpy python scripts/soccat_check.py
uv run --no-project --with mujoco python -m mujoco.viewer --mjcf src/mjlab_microduck/robot/soccat/scene_soccat.xml
```

## Joint order

Joint index = servo ID - 1.

| idx | joint | idx | joint |
|---|---|---|---|
| 0-4 | left hip_yaw, hip_roll, hip_pitch, knee, ankle | 10 | neck_yaw |
| 5-9 | right hip_yaw, hip_roll, hip_pitch, knee, ankle | 11 | head_pitch |
| 12-13 | left shoulder_pitch, shoulder_roll | 14-15 | right shoulder_pitch, shoulder_roll |

## Current numbers (model v0.8, first pass)

- Mass 754 g, CoM 142 mm above the sole. Microduck: 737 g, 139 mm.
- STAND proposal (crouch 0.4 rad, CoM over ankles): trunk 112.5 mm above floor.
  `0 0 -0.3931 -0.8000 -0.4069 | 0 0 0.3931 0.8000 0.4069 | 0 0 | 0 0 0 0`

## Sprint 1 (to 23 Dec)

1. Verify joint axes against the v0.8 STEP; weigh printed parts once printed.
2. `soccat_constants.py`: robot cfg, HOME frame, BAM actuators for 16 joints.
3. Obs layout: 16 joints gives 54D proprioception (microduck has 48 for 14). Decide the command block (twist, head 2D, arms) once and keep it fixed for every SoCCat policy.
4. `Mjlab-Velocity-Flat-SoCCat`: microduck walking recipe with arms held (small pose penalty), 5-iteration smoke test, then a full run.
5. Settle test of STAND under BAM in mjlab, then real-robot bring-up of the walk policy.

## Remarks

- Joint values tagged `inferred` in `robot.yaml` were read off the v0.8 STL geometry, not taken from CAD: hip pitch, knee and ankle axis positions (leg centreline y = ±27.5, axes at x = 4, z = -17.5 / -59.5 / -105.5) and the shoulder roll y (±62). Hip yaw/roll, neck and shoulder pitch are from the v0.1 motor layout. Servo case positions in the legs are inferred the same way.
- Mass uses PLA at 1240 kg/m³ over exact mesh volume (~330 g printed), 16 × 18 g servos and guessed electronics (battery 45 g, Pi + HAT 30 g in the head, wiring 40 g). Placeholder plates are plain boxes.
- Under plain XML position actuators neither microduck nor SoCCat holds a stand passively (m·g·h ≈ the two ankles' kp), so balance is the policy's job. The real settle check has to run under BAM.
- Package name is still `mjlab_microduck`; rename after the first SoCCat env trains.
- 3D model licence: microduck's STLs are CC BY-NC-SA 4.0 (see `LICENSE-MODELS.md`); SoCCat's own STLs are ours. Code is Apache 2.0.
