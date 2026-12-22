# SoCCat v1.5 → MJCF

Exported from the v1.5 model (the published "V2.0_SoCCat exploded model v1.5" page) by `sim/export_links12.py`.
Replaces the v1.0 package (903 g, 14 joints).

## Contents
- Source of truth: the MicroSocCat repo's root `robot.yaml` and `hardware/stl` (collision pieces in
  `hardware/stl/collision`). `tools/sync_sim.py` there copies them here, rebuilds and runs `scripts/soccat_check.py`;
  `robot.yaml` and `assets/` in this folder are generated copies.
- `robot.yaml`: the robot description `build_mjcf.py` reads: 16 joints, link→mesh lists, per-mesh mass and inertia mode,
  point masses, feet contact boxes, IMU site, poses, `stand_height_mm`.
- `hardware/stl/*.stl`: 117 per-link meshes, real mm, trunk frame, zero pose.
- `sim/robot_soccat.xml`, `sim/scene_soccat.xml`: the built MJCF (floor + STAND keyframe). Loads in MuJoCo as is
  (`meshdir` points at `../hardware/stl`).
- `sim/build_mjcf.py`: the builder (same as the v1.0 package: per-mesh mass and the stand height).
- `sim/export_links12.py`: the exporter. `soccat_v15_joints.json`: joint table, ranges, poses.
- `v15_generator/`: the scripts that build the model (needs the `v09f_arm` STLs alongside).

## Model
- Mass 1046.8 g as exported, 941.6 g after infill, tail and thinner shells (see below) (v1.0 was 903 g). CoM 137–138 mm above the ground at STAND, centred over the paws; balance margin 20.3 mm.
- 16 joints: legs 1–10 (Microduck order, axes and STAND), neck yaw 11, head pitch 12,
  left shoulder pitch 13, left shoulder roll 14, right shoulder pitch 15, right shoulder roll 16 (qpos order = id order).
- Arms are 2 DOF (v0.9f arm): shoulder pitch (+ = forward), then shoulder roll (+ = out), roll servo in the arm top.
- Leg structure: double thigh plates, shin plates on hubs at knee and ankle, rounded 9 mm heel rockers.
- Screws and nuts (89 + 14 nuts), boards, battery and cables are point masses on their links.
- Collision (2026-12-13): every part collides, as Microduck's robot_allcollisions.xml, with self-collision on.
  - Each mesh has a massless collision twin (group 3). MuJoCo collides a mesh as its convex hull.
  - The 21 concave meshes (open shells: BACK, FRONT, HEADSHELL, ARM*, HAUNCH*, FOOT*, LIP*; concave brackets: APOCK*,
    SCR*, SHBR*, YB*, HPOST*) use convex pieces from `sim/decompose_collision.py` (CoACD) in
    `hardware/stl/collision/`. A plain hull of the back shell swallows the hips.
  - The flat foot boxes are kept for the soles.
  - Head and trunk do not collide with each other (`<exclude>`). Across the whole head_pitch × neck_yaw range the head
    shell rides on the neck ring NBR (0.00–0.04 mm) and sits 0.3–1.5 mm above the back shell's rim, which convex
    pieces cannot resolve.
  - With that, the stand, crouch_sit and rump_sit_legs poses have zero self-contacts. A fall lands on the floor (any
    part at most 3.6 mm below it on impact).
  - Rebuild: `build_mjcf.py` (reads `../robot.yaml`, writes both XMLs). Re-run `decompose_collision.py` only if a
    concave mesh changes.
- Tail (2026-12-13): the USB A-to-A cable tail (6 g cable + 3 g USB-A plug) from the v1.5 generator.
  `export_links12.py` had turned it into two point masses.
  - Rebuilt from the exported socket/plug masses in `robot.yaml` (`tail:`). The curve's centre is within 0.1 mm of the
    exported tail point.
  - It is a flexible cable and lies on the floor at STAND, so `build_mjcf.py` makes it a chain of 4 segments with
    passive pitch/yaw spring hinges (`passive_tail{i}_{pitch,yaw}`, stiffness 0.008 N·m/rad, a USB cable's estimated
    bending stiffness), with capsules along the cable and two boxes for the plug.
  - It carries 0.8 % of the weight at STAND. The STAND keyframe has 8 extra zeros for the tail joints (qpos 24–31).
- Viewing: `python -m mujoco.viewer --mjcf=view_soccat.xml`, load keyframe STAND (`view_soccat.xml` = the scene with
  noslip, so the plain servos hold the pose). Geom groups: 2 = visual,
  3 = collision shapes and point masses (toggle in the Rendering panel or with keys 2 and 3).
- Infill (2026-12-13): `mass.print` in `robot.yaml` (0.8 mm walls, 15 % infill). The designer's own thigh and
  shoulder-ball weights match this setting.
  - The 61 parts weighed as solid plastic (kg = density × volume, closed mesh) are re-weighed at build time:
    74.0 g → 56.4 g.
  - The designer's other figures are unchanged.
- Thinner shells (2026-12-13): the 9 body shells (FRONT, BACK, HEADSHELL, ARM*, HAUNCH*, FOOT*) are drawn with
  1.6 mm walls and printed at 1.2 mm (`mass.print.shell_wall_mm`): 350.5 g → 262.9 g. The meshes keep their outer
  surface, so collision is unchanged.
  - Model mass: 1046.8 g → 941.6 g, tail included. CoM 136.7 mm above the floor at STAND, centred over the paws.
  - BAM at P gain 400 now stands with a 6.6–8.9° lean on all-plastic gears (4.7–5.9° with microduck's metal-gear
    hip pitches and knees).
- Training gain (2026-12-22): 590 at the 5 V supply (`SOCCAT_V15_KP_FW`), as stiff as 400 at 7.4 V. The XML and the tools that
  run the policies trained before that stay at 400. The real robot must run the gain its policy was trained with.
- Servos (2026-12-13): XML kp 1.1 = XL330-M288-T Position P Gain 400, the factory default (ROBOTIS e-manual:
  address 84, range 0–16383). The manual rates the servo at 3.7–6.0 V, 0.52 N·m stall at 5 V.
  - The plain MuJoCo position servo has none of the XL330 gearbox's load-dependent friction: with only the 0.0048 N·m
    base friction it sags to ~21 deg at STAND. The servo joints carry frictionloss 0.025 N·m with BAM's stiff friction
    constraint, and `view_soccat.xml` (scene + noslip, for viewing) stops it creeping: the plain viewer then holds
    STAND at 6.7 deg, as BAM at P gain 400 does (6.6-8.8 deg). Training is unaffected (BAM sets the same constraint
    and overwrites frictionloss every step); training and the CPU rehearsal do not use `view_soccat.xml`.
  - Without noslip, MuJoCo's soft friction constraint creeps under BAM too (CPU, 60 s: 7.0 → 10.4 deg at 7.4 V);
    training (MuJoCo Warp, no noslip) has the same creep, and the policy balances actively.
  - Gears: stock XL330-M288-T have engineering-plastic gears, so the V15 tasks train all 16 joints as plastic
    `xl330` (microduck's metal-gear servos are a modified part).
- Servo stiffness: XML kp 0.55 corresponds to XL330 firmware P gain 200 (Microduck's setting). With the BAM XL330 model
  (metal gears on hip pitch and knee; measured before thinning) holding STAND at 6.5–7.4 V:

  | P gain | Result |
  |---|---|
  | 200 | Falls over |
  | 400 | Stands, tilt 6–9° |
  | 800 | Stands, tilt 2–3° |

  Peak torque is only 0.08–0.3 N·m against a 0.9–1.0 N·m limit, so the problem is stiffness, not strength. Training and the
  real servos must use the same P gain.
- With the shipped servo values (kp 0.55) the robot cannot hold STAND: joints sag about 17° and it tips over within
  1 s (torque never saturates; it is the stiffness). With kp ×4 it stands, leaning about 4°.

## Poses (rad, joint id order)
- `stand`: Microduck STAND, hip roll 0 (add +0.0873 rad on hip roll for a Microduck policy).
- `crouch_sit`: paws flat, hip +23°, knee +43°, ankle +20° from stand.
- `rump_sit_legs`: leg angles of the rump sit (hip −60°, knee 0°, ankle +20°); the body also tips back 24° onto the back shell and heels.

## Notes for training
- Actuators still use Microduck's XL330 values (kp 0.55, forcerange ±0.96 N·m). SoCCat is 42% heavier than Microduck on
  the same servos: retune the gains, or use XC330-M288 limits if the leg servos are upgraded.
- To make the legs do the balancing, leave the four arm joints out of the action space (hold them at 0) or penalise their motion.
- Arm roll range −8..+100° is from rest; above ~100° the arm meets its own bracket.
