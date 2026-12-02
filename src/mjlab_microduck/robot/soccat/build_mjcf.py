"""Build the SoCCat MJCF from the joint/link table below.

Run:  uv run --no-project --with mujoco --with numpy python build_mjcf.py
Writes robot_soccat.xml (feet-only collision, like microduck's robot_walk.xml)
and scene_soccat.xml next to this file.

Conventions
- Everything is described in the base frame B at the zero pose (mm): x forward,
  y left, z up. Same as the v0.8 STL export and the v0.1 motor layout.
- Every body frame sits on its joint axis point with identity orientation, so a
  body's pos is just (its point - parent's point) and its meshes are offset by
  -point. All axes are parallel to B axes at zero pose (layout v0.1 guarantee).
- Joint index = servo ID - 1. Left leg 0-4, right leg 5-9, neck 10-11,
  left arm 12-13, right arm 14-15.
- Axis directions and ranges follow layout v0.1 (leg signs mirror microduck).

Status of the numbers: see JOINTS. Values tagged "v0.1" come from
soccat_motor_layout.pdf. Values tagged "inferred" were read off the v0.8 STL
geometry (plate arcs, bracket faces) and must be checked against the v0.8 STEP.
"""

from __future__ import annotations

import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Leg centreline in v0.8 (thigh/shin plates and foot are centred on y = 27.5,
# axis arcs of the thigh/shin plates are centred on x = 4).
LEG_Y = 27.5

# name, parent, axis (B frame), point on axis (mm, B frame), range (deg), source
JOINTS = [
    ("left_hip_yaw", "trunk_base", (0, 0, -1), (6.0, 17.5, -5.0), (-25, 30), "v0.1"),
    ("left_hip_roll", "left_hip_yaw", (1, 0, 0), (22.5, 17.5, -17.5), (-22, 22), "v0.1"),
    ("left_hip_pitch", "left_hip_roll", (0, 1, 0), (4.0, LEG_Y, -17.5), (-90, 90), "inferred"),
    ("left_knee", "left_hip_pitch", (0, -1, 0), (4.0, LEG_Y, -59.5), (-90, 90), "inferred"),
    ("left_ankle", "left_knee", (0, 1, 0), (4.0, LEG_Y, -105.5), (-90, 90), "inferred"),
    ("right_hip_yaw", "trunk_base", (0, 0, -1), (6.0, -17.5, -5.0), (-25, 30), "v0.1"),
    ("right_hip_roll", "right_hip_yaw", (1, 0, 0), (22.5, -17.5, -17.5), (-22, 22), "v0.1"),
    ("right_hip_pitch", "right_hip_roll", (0, -1, 0), (4.0, -LEG_Y, -17.5), (-90, 90), "inferred"),
    ("right_knee", "right_hip_pitch", (0, 1, 0), (4.0, -LEG_Y, -59.5), (-90, 90), "inferred"),
    ("right_ankle", "right_knee", (0, -1, 0), (4.0, -LEG_Y, -105.5), (-90, 90), "inferred"),
    ("neck_yaw", "trunk_base", (0, 0, 1), (-4.0, 0.0, 86.0), (-90, 90), "v0.1"),
    ("head_pitch", "neck_yaw", (0, 1, 0), (-4.0, 0.0, 104.0), (-25, 25), "v0.1"),
    ("left_shoulder_pitch", "trunk_base", (0, 1, 0), (0.0, 54.0, 58.0), (-180, 180), "v0.1"),
    ("left_shoulder_roll", "left_shoulder_pitch", (1, 0, 0), (0.0, 62.0, 58.0), (-80, 90), "inferred y"),
    ("right_shoulder_pitch", "trunk_base", (0, -1, 0), (0.0, -54.0, 58.0), (-180, 180), "v0.1"),
    ("right_shoulder_roll", "right_shoulder_pitch", (-1, 0, 0), (0.0, -62.0, 58.0), (-80, 90), "inferred y"),
]

# Printed parts carried by each body (body = name of the joint that drives it).
MESHES = {
    "trunk_base": ["FRONT", "BACK", "FLOOR", "MID", "TOP", "CRADLE", "POSTB",
                   "POSTFL", "POSTFR", "SPLL", "SPLR", "YOKEF", "YOKER"],
    "left_hip_roll": ["leg_RBA_L", "leg_RBB_L"],
    "left_hip_pitch": ["leg_THIGH_L", "leg_TPI_L", "leg_TPO_L", "leg_TPO2_L"],
    "left_knee": ["leg_SHIN_L", "leg_SPI_L", "leg_SPO_L", "leg_SPO2_L"],
    "left_ankle": ["leg_FOOT_L", "leg_SOLE_L"],
    "right_hip_roll": ["leg_RBA_R", "leg_RBB_R"],
    "right_hip_pitch": ["leg_THIGH_R", "leg_TPI_R", "leg_TPO_R", "leg_TPO2_R"],
    "right_knee": ["leg_SHIN_R", "leg_SPI_R", "leg_SPO_R", "leg_SPO2_R"],
    "right_ankle": ["leg_FOOT_R", "leg_SOLE_R"],
    "neck_yaw": ["NBR"],
    "head_pitch": ["HEADSHELL"],
    "left_shoulder_pitch": ["SHBRL"],
    "left_shoulder_roll": ["SHBALLL", "ARML"],
    "right_shoulder_pitch": ["SHBRR"],
    "right_shoulder_roll": ["SHBALLR", "ARMR"],
}

# Effective density of printed parts (kg/m^3). PLA is 1240 solid; shells and
# plates print near-solid. Mesh inertia is computed from the exact (watertight)
# volume, not the convex hull. Replace with weighed parts.
PRINT_DENSITY = 1240.0

# XL330-M288-T: 18 g, case 20 x 23 x 34 mm. (body, centre mm in B, half sizes mm)
SERVO_MASS = 0.018
SERVOS = [
    ("trunk_base", (6.0, 17.5, 11.5), (17, 10, 11.5)),        # 1 hip yaw L (v0.1)
    ("left_hip_yaw", (6.0, 17.5, -17.5), (11.5, 10, 17)),     # 2 hip roll L (v0.1)
    ("left_hip_pitch", (4.0, LEG_Y, -25.0), (10, 11.5, 17)),  # 3 hip pitch L, long end down
    ("left_knee", (4.0, LEG_Y, -67.0), (10, 11.5, 17)),       # 4 knee L, in shin casing
    ("left_ankle", (11.5, LEG_Y, -105.5), (17, 11.5, 10)),    # 5 ankle L, lying in foot
    ("trunk_base", (6.0, -17.5, 11.5), (17, 10, 11.5)),       # 6
    ("right_hip_yaw", (6.0, -17.5, -17.5), (11.5, 10, 17)),   # 7
    ("right_hip_pitch", (4.0, -LEG_Y, -25.0), (10, 11.5, 17)),  # 8
    ("right_knee", (4.0, -LEG_Y, -67.0), (10, 11.5, 17)),     # 9
    ("right_ankle", (11.5, -LEG_Y, -105.5), (17, 11.5, 10)),  # 10
    ("trunk_base", (-4.0, 0.0, 71.5), (17, 10, 11.5)),        # 11 neck yaw (v0.1)
    ("head_pitch", (-4.0, 0.0, 104.0), (10, 11.5, 17)),       # 12 head pitch (v0.1)
    ("trunk_base", (0.0, 39.5, 58.0), (17, 11.5, 10)),        # 13 shoulder pitch L (v0.1)
    ("left_shoulder_roll", (0.0, 62.0, 58.0), (11.5, 17, 10)),  # 14
    ("trunk_base", (0.0, -39.5, 58.0), (17, 11.5, 10)),       # 15
    ("right_shoulder_roll", (0.0, -62.0, 58.0), (11.5, 17, 10)),  # 16
]

# Non-printed, non-servo mass (body, name, centre mm, kg). Guesses; weigh and update.
EXTRA_MASSES = [
    ("trunk_base", "battery", (-5.0, 0.0, 25.0), 0.045),
    ("trunk_base", "imu_to_dxl_board", (-10.0, 0.0, 40.0), 0.008),
    ("trunk_base", "wiring_screws", (0.0, 0.0, 30.0), 0.040),
    ("head_pitch", "pi_zero_2w_hat", (-5.0, 0.0, 135.0), 0.030),
    ("head_pitch", "camera_tof_speaker", (20.0, 0.0, 135.0), 0.015),
]

IMU_SITE = (-10.0, 0.0, 40.0)  # on the imu_to_dxl board (guess)

# Foot contact boxes from the SOLE bounding box (mm): x, y, z ranges.
FEET = {
    "left_ankle": ("left_foot", (-12.0, 38.0), (11.0, 44.0), (-119.5, -117.5)),
    "right_ankle": ("right_foot", (-12.0, 38.0), (-44.0, -11.0), (-119.5, -117.5)),
}

SOLE_Z = -119.5  # sole below B at zero pose (mm)


def mm(v):
    return " ".join(f"{x / 1000.0:.6g}" for x in v)


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def build_robot_xml() -> str:
    point = {"trunk_base": (0.0, 0.0, 0.0)}
    children: dict[str, list] = {}
    for j in JOINTS:
        name, parent, *_ = j
        point[name] = j[3]
        children.setdefault(parent, []).append(j)

    out = []
    w = out.append
    w('<mujoco model="soccat">')
    w('  <!-- Generated by build_mjcf.py. Edit the table there, not this file. -->')
    w('  <compiler angle="radian" meshdir="assets" autolimits="true"/>')
    w('  <option timestep="0.002"/>')
    w('  <default>')
    w('    <default class="soccat">')
    w('      <geom contype="0" conaffinity="0" group="2" density="%g"/>' % PRINT_DENSITY)
    w('      <!-- XL330 values from microduck joints_properties.xml (chosen_actuator) -->')
    w('      <joint damping="0.053" frictionloss="0.0048" armature="0.0018"/>')
    w('      <position kp="0.55" kv="0.0" forcerange="-0.96 0.96" ctrlrange="-10.0 10.0"/>')
    w('      <default class="servo">')
    w('        <geom type="box" mass="%g" rgba="0.15 0.15 0.15 1"/>' % SERVO_MASS)
    w('      </default>')
    w('      <default class="extra">')
    w('        <geom type="sphere" size="0.004" rgba="1 0.4 0 1" group="3"/>')
    w('      </default>')
    w('      <default class="foot_collision">')
    w('        <geom type="box" contype="1" conaffinity="1" group="3" density="0" friction="0.8 0.02 0.01" condim="3"/>')
    w('      </default>')
    w('    </default>')
    w('  </default>')
    w('  <asset>')
    for meshes in MESHES.values():
        for m in meshes:
            w(f'    <mesh name="{m}" file="{m}.stl" scale="0.001 0.001 0.001" inertia="exact"/>')
    w('  </asset>')
    w('  <worldbody>')

    def emit_body(name, indent):
        pad = "  " * indent
        p = point[name]
        for m in MESHES.get(name, []):
            w(f'{pad}<geom name="{m}" type="mesh" mesh="{m}" pos="{mm(sub((0, 0, 0), p))}" rgba="0.95 0.9 0.8 1"/>')
        for i, (body, c, half) in enumerate(SERVOS):
            if body == name:
                w(f'{pad}<geom name="servo_{i + 1}" class="servo" pos="{mm(sub(c, p))}" size="{mm(half)}"/>')
        for body, ename, c, mass in EXTRA_MASSES:
            if body == name:
                w(f'{pad}<geom name="{ename}" class="extra" pos="{mm(sub(c, p))}" mass="{mass}"/>')
        if name in FEET:
            site, xr, yr, zr = FEET[name]
            c = ((xr[0] + xr[1]) / 2, (yr[0] + yr[1]) / 2, (zr[0] + zr[1]) / 2)
            h = ((xr[1] - xr[0]) / 2, (yr[1] - yr[0]) / 2, (zr[1] - zr[0]) / 2)
            w(f'{pad}<geom name="{site}_collision" class="foot_collision" pos="{mm(sub(c, p))}" size="{mm(h)}"/>')
            w(f'{pad}<site name="{site}" group="3" pos="{mm(sub((c[0], c[1], zr[0]), p))}"/>')
        for jname, _parent, axis, jp, rng, src in children.get(name, []):
            w(f'{pad}<body name="{jname}" pos="{mm(sub(jp, p))}">')
            lo, hi = (math.radians(r) for r in rng)
            w(f'{pad}  <joint name="{jname}" axis="{axis[0]} {axis[1]} {axis[2]}" range="{lo:.4f} {hi:.4f}"/>  <!-- {src} -->')
            emit_body(jname, indent + 1)
            w(f'{pad}</body>')

    w('    <body name="trunk_base" pos="0 0 %g" childclass="soccat">' % (-SOLE_Z / 1000.0 + 0.002))
    w('      <freejoint name="trunk_base_freejoint"/>')
    w(f'      <site name="imu" group="3" pos="{mm(IMU_SITE)}"/>')
    emit_body("trunk_base", 3)
    w('    </body>')
    w('  </worldbody>')
    w('  <actuator>')
    for jname, *_ in JOINTS:
        w(f'    <position name="{jname}" joint="{jname}" class="soccat"/>')
    w('  </actuator>')
    w('  <sensor>')
    w('    <framequat name="orientation" objtype="site" noise="0.001" objname="imu"/>')
    w('    <gyro name="angular-velocity" site="imu" noise="0.005"/>')
    w('    <gyro name="imu_ang_vel" site="imu"/>')
    w('    <velocimeter name="imu_lin_vel" site="imu"/>')
    w('    <accelerometer name="imu_accel" site="imu"/>')
    w('    <subtreeangmom name="root_angmom" body="trunk_base"/>')
    w('  </sensor>')
    w('</mujoco>')
    return "\n".join(out) + "\n"


SCENE = """<mujoco model="soccat_scene">
  <include file="robot_soccat.xml"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="160" elevation="-20"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>
  <worldbody>
    <light pos="0 0 3.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane" contype="1" conaffinity="1"/>
  </worldbody>
</mujoco>
"""

if __name__ == "__main__":
    (HERE / "robot_soccat.xml").write_text(build_robot_xml())
    (HERE / "scene_soccat.xml").write_text(SCENE)
    print("wrote robot_soccat.xml, scene_soccat.xml")
