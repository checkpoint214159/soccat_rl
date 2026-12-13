# v1.4 integration notes (for Archit)

1. Copy `soccat_v1.4_mjcf/` contents over the robot folder in the umbrella repo (`robot.yaml`, `hardware/stl/`, `sim/`). The schema is v1.0's plus two optional keys, `collision:` and `keyframes:`; `sim/build_mjcf.py` reads both and still builds an old yaml.
2. Joint order: ids 1-14 unchanged from v1.0 (left leg 1-5, right leg 6-10, neck 11-12, shoulder pitch 13-14). New: 15/16 shoulder roll, + = arm out on both sides, 0 = hanging straight down. Anything indexing a 14-long action/obs vector needs 16.
3. Use the ranges in `soccat_v14_joints.json` as soft limits in the controller. They are tighter than the servo limits on purpose (mesh contact).
4. STAND is Microduck HOME and needs the policy to hold. CROUCH, SIT (cat sit, butt and paws on the floor) and KNEEL (old SIT) hold on position control alone and are safe start/stop poses.
5. Actuators: XL330 class, kp 0.55, force ±0.96 N·m, same as v1.0.
6. Collision bits: 1 floor, 2 trunk, 4 paws, 8 hip roll servos/yaw brackets.
7. Siyu's `tests/` scripts assume 14 joints and her paths; not updated.

Rebuild after a geometry change (from `v14_generator/`):
```
ROLL_RNG=0,110 YAW_RNG=-28,20 OUTD=<out> python export_links5.py
python <mjcf>/tools/export_collision.py <out>
python <mjcf>/tools/free_ranges.py <out>/free_ranges.json   # then finalize.py
python print_export.py <out>/print
```
