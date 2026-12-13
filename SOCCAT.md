# SoCCat sim and training

Fork of [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) (mjlab + PPO), adapted for SoCCat. Upstream is kept as the `upstream` remote so their fixes can be merged in. Read `AGENTS.md` before building any env; its reward and sim2real rules apply as is.

## Layout

| Path | What |
|---|---|
| `src/mjlab_microduck/robot/soccat/robot.yaml`, `assets/` | Synced copies of the umbrella repo's `robot.yaml` and `hardware/stl`. Edit the originals, then run `tools/sync_sim.py` there. |
| `src/mjlab_microduck/robot/soccat/build_mjcf.py` | MJCF generator, reads `robot.yaml` |
| `src/mjlab_microduck/robot/soccat/robot_soccat.xml`, `scene_soccat.xml` | Generated model, v1.4. Body collision from `robot.yaml`'s `collision:` (bits: 1 floor, 2 trunk, 4 paws, 8 hip roll servos/yaw brackets); the scene carries the STAND, CROUCH, SIT and KNEEL keyframes |
| `src/mjlab_microduck/robot/soccat/assets/` | v1.4 per-link meshes (mm, trunk frame, zero pose) and `col_*.stl` convex collision hulls |
| `docs/soccat_v1.4/` | The v1.4 drop's README, integration notes and `soccat_v14_joints.json` (joint ranges and keyframes for the controller) |
| `scripts/soccat_check.py` | Pre-training physics checks: mass, CoM, joint signs, STAND proposal, microduck comparison |
| `docs/soccat_render_v08.png` | Zero pose and STAND proposal, rendered |

```bash
cd src/mjlab_microduck/robot/soccat && uv run --no-project --with mujoco --with numpy --with pyyaml python build_mjcf.py
uv run --no-project --with mujoco --with numpy python scripts/soccat_check.py
uv run --no-project --with mujoco python -m mujoco.viewer --mjcf src/mjlab_microduck/robot/soccat/scene_soccat.xml
```

## Joint order

Actuator (ctrl) index = servo ID - 1.

| idx | joint | idx | joint |
|---|---|---|---|
| 0-4 | left hip_yaw, hip_roll, hip_pitch, knee, ankle | 10 | neck_yaw |
| 5-9 | right hip_yaw, hip_roll, hip_pitch, knee, ankle | 11 | head_pitch |
| 12-13 | left, right shoulder_pitch | 14-15 | left, right shoulder_roll |

Shoulder roll: + = arm out on both sides, 0 = hanging straight down.

v1.4 renumbered the arms: v0.8 had left pitch, left roll, right pitch, right roll at 12-15.
MuJoCo still orders *joints* (qpos/qvel) by the body tree, i.e. left pitch, left roll, right
pitch, right roll, so joint index ≠ actuator index for 12-15. Map joints by name or through
`actuator_trnid`, never by position (Microduck's "ctrl idx = joint idx" does not hold here).

## Current numbers (model v1.4)

- Mass 995 g, CoM 130 mm above the sole at zero pose. Microduck: 737 g, 139 mm.
- Joint ranges are the collision-free limits from STAND, measured on the meshes (`robot.yaml`).
- Keyframes, held 10 s under plain XML position actuators with the key's ctrl:
  STAND (trunk 118.9 mm, Microduck HOME) falls without a policy; CROUCH (98.9 mm) drifts ~6°;
  SIT (cat sit, 62 mm) and KNEEL (63 mm) hold. CROUCH, SIT and KNEEL are safe start/stop poses.

## Sprint 1 (to 23 Dec)

1. Verify joint axes against the v1.4 CAD; weigh printed parts once printed.
2. `soccat_constants.py`: robot cfg, HOME frame, BAM actuators for 16 joints.
3. Obs layout: 16 joints gives 54D proprioception (microduck has 48 for 14). Decide the command block (twist, head 2D, arms) once and keep it fixed for every SoCCat policy.
4. `Mjlab-Velocity-Flat-SoCCat`: microduck walking recipe with arms held (small pose penalty), 5-iteration smoke test, then a full run.
5. Settle test of STAND under BAM in mjlab, then real-robot bring-up of the walk policy.

## Remarks

- Model v1.4 is Siyu's v1.3 merged with the v1.1 build fixes. Every part has an explicit mass in `robot.yaml` (`mass.mesh_mass`, shells with thin-shell inertia); boards, battery and cables are point masses (`mass.extra`).
- `scripts/soccat_check.py`'s STAND proposals predate the v1.4 STAND keyframe; use the keyframe.
- Under plain XML position actuators neither microduck nor SoCCat holds a stand passively (m·g·h ≈ the two ankles' kp), so balance is the policy's job. The real settle check has to run under BAM.
- Package name is still `mjlab_microduck`; rename after the first SoCCat env trains.
- 3D model licence: microduck's STLs are CC BY-NC-SA 4.0 (see `LICENSE-MODELS.md`); SoCCat's own STLs are ours. Code is Apache 2.0.
