# SoCCat v1.4 MJCF

Siyu's v1.3 merged with the v1.1 build fixes. Same schema, joint ids, axes and signs as v1.0/v1.1, so it drops into the umbrella repo the same way.

## Contents
- `sim/scene_soccat.xml`, `sim/robot_soccat.xml`: load the scene in MuJoCo. Meshes in `sim/assets/`.
- `sim/build_mjcf.py`: rebuilds the XML from `robot.yaml` + `hardware/stl/`.
- `robot.yaml`: joints, links, mass, collision, keyframes.
- `soccat_v14_joints.json`: joint points, axes, ranges and keyframes in one file for the controller.
- `hardware/stl/`: per-link meshes (real mm, trunk frame, zero pose) and `col_*.stl` collision hulls.
- `tools/`: collision export, range check, keyframe search, finalize, mesh audit.

## Joints (16)
| id | joint (left) | range, deg | v1.1 |
|---|---|---|---|
| 1 | hip_yaw | -28 to 20 | -24 to 16 |
| 2 | hip_roll | -14 to 22 | same |
| 3 | hip_pitch | -96 to 17 | -88 to 7 |
| 4 | knee | -122 to 43 | -88 to 43 |
| 5 | ankle | -36 to 92 | -36 to 90 |
| 11 | neck_yaw | -90 to 90 | same |
| 12 | head_pitch | -14 to 10 | same |
| 13 | shoulder_pitch | -140 to 150 | same |
| 15 | shoulder_roll | 0 to 110 | 2 to 110 |

Right side (6-10, 14, 16) mirrors the left with values negated. Ranges are where the meshes stop touching, one joint moved from STAND.

## Keyframes
| key | hip_pitch / knee / ankle (left) | trunk height | holds alone 10 s |
|---|---|---|---|
| STAND | -26.2 / -0.3 / 26.0 | 118.9 mm | no, needs the policy |
| CROUCH | -25 / 30 / 55 | 98.9 mm | yes (5.7° drift) |
| SIT | -94 / -28 / 91, body leaned back 28° | 62 mm | yes, survives 0.2 N·s pushes both ways |
| KNEEL | -11 / -76 / 76 | 63 mm | yes |

Shoulder roll 10 in all keys. Mass 995 g.

## Remarks
- SIT is a cat sit: butt and both paws flat on the floor, knees up. KNEEL is the old v1.1 SIT (belly-front down, soles up). Leaning back past about 40° tips it onto its back.
- v1.1 capped hip pitch, knee and ankle at ±90 because of the search window, not contact. v1.4 uses the measured contact limits; the cat sit needs the extra hip and ankle range.
- Passive standing is not expected: m·g·h is above the ankle servos' combined stiffness (2 × 0.55 N·m/rad). Same as v1.0/v1.1.
- Both hips yawed toward each other touch at 10° (roll servos). Turning in place yaws both hips the same way and is not limited by this.
- Random gait-box test around STAND (yaw ±7.5, roll ±6, pitch -30..10, knee -5..40, ankle ±20): 94/400 poses touch, v1.1 130/400 on the same test. Remaining hits are the inner shin plate against the back of the belly and the paw against the front on large swings. Body collision is in the model, so training sees them.
- `FRONT`/`BACK` sim meshes are open surfaces (display shells). The printable versions are closed; see the print folder in the full package.
