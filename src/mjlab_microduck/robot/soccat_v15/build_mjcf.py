"""Build the SoCCat MJCF from robot.yaml.

  uv run --no-project --with mujoco --with numpy --with pyyaml python build_mjcf.py

robot.yaml and assets/ in this folder are copies made by the umbrella repo's
tools/sync_sim.py. Edit the root robot.yaml, not these copies.

Writes robot_soccat.xml (every mesh part collides, like microduck's robot_allcollisions.xml,
plus the flat foot boxes)
and scene_soccat.xml (floor + STAND keyframe).

Every body frame sits on its joint axis point with identity orientation, so a
body's pos is (its point - parent's point) and its meshes are offset by -point.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
# Package layout (mjcf_v15/): robot.yaml one level up, meshes in ../hardware/stl.
# Umbrella-repo layout: robot.yaml and assets/ copied next to this file.
YAML = HERE / "robot.yaml" if (HERE / "robot.yaml").exists() else HERE.parent / "robot.yaml"
MESHDIR = "assets" if (HERE / "assets").is_dir() else "../hardware/stl"
MESHPATH = HERE / MESHDIR
# Convex pieces from decompose_collision.py for concave meshes; others collide as their hull.
PIECES = {}
for _f in sorted((MESHPATH / "collision").glob("*_*.stl")) if (MESHPATH / "collision").is_dir() else []:
    _base, _i = _f.stem.rsplit("_", 1)
    PIECES.setdefault(_base, []).append(_f.stem)
R = yaml.safe_load(YAML.read_text())

JOINTS = sorted(R["joints"], key=lambda j: j["id"])
LINKS = R["links"]
MASS = R["mass"]
FEET = R["feet"]


# Body pairs whose real parts touch by design in every pose, so contact between them is switched off
# (as microduck's allcollisions_contacts.xml does for its jaw and neck bracket). Measured on v1.5 over
# the full head_pitch x neck_yaw range: the head shell rides on the trunk's neck ring NBR (gap
# 0.00-0.04 mm everywhere) and sits 0.3-1.5 mm above the back shell's neck rim, which no convex
# decomposition resolves (the pieces overlapped 6-8 mm at every angle).
EXCLUDE_BODIES = [("head_pitch", "trunk_base")]


def stl_volume_area(path: Path):
    """Volume (mm^3), area (mm^2) and watertightness of a binary STL."""
    raw = path.read_bytes()
    n = int(np.frombuffer(raw, np.uint32, 1, 80)[0])
    rec = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)
    v = rec["v"].astype(np.float64)
    vol = float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6.0)
    area = float(np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1).sum() / 2.0)
    _, ids = np.unique(np.round(v.reshape(-1, 3), 5), axis=0, return_inverse=True)
    f = ids.reshape(-1, 3)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return abs(vol), area, bool((counts == 2).all())


PRINT = MASS.get("print")
INFILLED = {}   # mesh -> (solid kg, printed kg)
THINNED = {}    # mesh -> (1.6 mm shell kg, thinned shell kg)


def mesh_kg(m: str):
    """The mesh's mass: robot.yaml's figure, or, for a part weighed as solid plastic, walls + infill (mass.print)."""
    e = MASS.get("mesh_mass", {}).get(m, {})
    kg = e.get("kg")
    if kg is not None and PRINT and m in PRINT.get("thin_shells", []):
        new = kg * PRINT["shell_wall_mm"] / PRINT["design_wall_mm"]
        THINNED[m] = (kg, new)
        return new
    if kg is None or PRINT is None or e.get("inertia", "exact") != "exact":
        return kg
    vol, area, closed = stl_volume_area(MESHPATH / f"{m}.stl")
    rho = MASS["print_density"] * 1e-9            # kg / mm^3
    if not closed or abs(kg - rho * vol) > 0.05 * kg:
        return kg                                  # not a solid-printed figure (horns, boards, designer estimates)
    wall = min(vol, area * PRINT["wall_mm"])
    new = rho * (wall + PRINT["infill"] * (vol - wall))
    INFILLED[m] = (kg, new)
    return new


TAIL = R.get("tail")


def tail_points():
    """Points along the tail cable (trunk frame, mm): shell exit T0, then the Bezier P0..P3."""
    T = {k: np.array(TAIL[k], float) for k in ("T0", "P0", "P1", "P2", "P3")}
    ts = np.linspace(0, 1, 40)
    bez = [((1 - t) ** 3) * T["P0"] + 3 * ((1 - t) ** 2) * t * T["P1"] + 3 * (1 - t) * t * t * T["P2"]
           + t ** 3 * T["P3"] for t in ts]
    return np.array([T["T0"]] + bez)


def tail_joint_names():
    return [f"passive_tail{i + 1}_{ax}" for i in range(TAIL["segments"]) for ax in ("pitch", "yaw")] if TAIL else []


def mm(v):
    return " ".join(f"{x / 1000.0:.6g}" for x in v)


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def build_robot_xml() -> str:
    point = {"trunk_base": (0.0, 0.0, 0.0)}
    children: dict[str, list] = {}
    for j in JOINTS:
        point[j["name"]] = tuple(j["point"])
        children.setdefault(j["parent"], []).append(j)
    sole_z = min(f["z"][0] for f in FEET.values())

    out = []
    w = out.append
    w('<mujoco model="soccat">')
    w(f'  <!-- Generated by build_mjcf.py from robot.yaml (model {R["model"]}). Do not edit. -->')
    w(f'  <compiler angle="radian" meshdir="{MESHDIR}" autolimits="true"/>')
    w('  <option timestep="0.002"/>')
    w('  <default>')
    w('    <default class="soccat">')
    w(f'      <geom contype="0" conaffinity="0" group="2" density="{MASS["print_density"]}"/>')
    w('      <!-- XL330 values from microduck joints_properties.xml (chosen_actuator); kp 1.1 = XL330 Position P Gain 400')
    w('           (factory default, e-manual; microduck runs 200 = kp 0.55). Training sets its own BAM gain (SOCCAT_V15_KP_FW). -->')
    # Plain MuJoCo position servos (viewer, --no-bam) have none of the XL330 gearbox's load-dependent friction, and
    # with only BAM's 0.0048 N·m base friction v1.5 sags ~21 deg at STAND. frictionloss 0.025 N·m with BAM's stiff
    # friction constraint (bam.mjlab _STIFF_SOLREF/SOLIMP_FRICTION) and noslip (view_soccat.xml) holds STAND at
    # 6.7 deg, as BAM at P gain 400 does (6.6 deg at 7.4 V, 8.8 deg at 6.5 V, with noslip). Training is unaffected:
    # the BAM actuator sets the same solref/solimp and overwrites frictionloss every step.
    w('      <joint damping="0.053" frictionloss="0.025" armature="0.0018" '
      'solreffriction="-50000 -200" solimpfriction="0.99 0.9999 0.001 0.5 2"/>')
    w('      <position kp="1.1" kv="0.0" forcerange="-0.96 0.96" ctrlrange="-10.0 10.0"/>')
    w('      <default class="servo">')
    w(f'        <geom type="box" mass="{MASS["servo_kg"]}" rgba="0.15 0.15 0.15 1"/>')
    w('      </default>')
    w('      <default class="extra">')
    w('        <geom type="sphere" size="0.004" rgba="1 0.4 0 1" group="3"/>')
    w('      </default>')
    w('      <!-- collision twin of every mesh part (MuJoCo collides a mesh as its convex hull); massless -->')
    w('      <default class="collision">')
    w('        <geom type="mesh" contype="1" conaffinity="1" group="3" density="0" friction="0.8 0.02 0.01" condim="3"/>')
    w('      </default>')
    w('      <default class="foot_collision">')
    w('        <geom type="box" contype="1" conaffinity="1" group="3" density="0" friction="0.8 0.02 0.01" condim="3"/>')
    w('      </default>')
    if TAIL:
        w('      <default class="tail">')
        w(f'        <joint stiffness="{TAIL["stiffness"]}" damping="{TAIL["damping"]}" armature="{TAIL["armature"]}" '
          f'frictionloss="0" range="{-math.radians(TAIL["range_deg"]):.4f} {math.radians(TAIL["range_deg"]):.4f}"/>')
        w('        <geom contype="1" conaffinity="1" group="2" friction="0.8 0.02 0.01" condim="3" rgba="0.97 0.97 0.97 1"/>')
        w('      </default>')
    w('    </default>')
    w('  </default>')
    w('  <asset>')
    MM = MASS.get("mesh_mass", {})          # optional: explicit mass and inertia mode per mesh (shells: "shell")
    for meshes in LINKS.values():
        for m in meshes:
            inertia = MM.get(m, {}).get("inertia", "exact")
            w(f'    <mesh name="{m}" file="{m}.stl" scale="0.001 0.001 0.001" inertia="{inertia}"/>')
            for pc in PIECES.get(m, []):
                w(f'    <mesh name="{pc}" file="collision/{pc}.stl" scale="0.001 0.001 0.001"/>')
    w('  </asset>')
    w('  <worldbody>')

    def emit_body(name, indent):
        pad = "  " * indent
        p = point[name]
        for m in LINKS.get(name, []):
            mass = mesh_kg(m)
            ms = f' mass="{mass:g}"' if mass is not None else ""
            w(f'{pad}<geom name="{m}" type="mesh" mesh="{m}" pos="{mm(sub((0, 0, 0), p))}"{ms} rgba="0.95 0.9 0.8 1"/>')
            for pc in PIECES.get(m, [m]):
                cname = f"{m}_collision" if pc == m else f"{pc}_collision"
                w(f'{pad}<geom name="{cname}" class="collision" mesh="{pc}" pos="{mm(sub((0, 0, 0), p))}"/>')
        for s in MASS["servo_cases"]:
            if s["body"] == name:
                w(f'{pad}<geom name="servo_{s["id"]}" class="servo" pos="{mm(sub(s["centre"], p))}" size="{mm(s["half"])}"/>')
        for e in MASS["extra"]:
            if e["body"] == name:
                w(f'{pad}<geom name="{e["name"]}" class="extra" pos="{mm(sub(e["centre"], p))}" mass="{e["kg"]}"/>')
        for site, f in FEET.items():
            if f["body"] != name:
                continue
            xr, yr, zr = f["x"], f["y"], f["z"]
            c = ((xr[0] + xr[1]) / 2, (yr[0] + yr[1]) / 2, (zr[0] + zr[1]) / 2)
            h = ((xr[1] - xr[0]) / 2, (yr[1] - yr[0]) / 2, (zr[1] - zr[0]) / 2)
            w(f'{pad}<geom name="{site}_collision" class="foot_collision" pos="{mm(sub(c, p))}" size="{mm(h)}"/>')
            w(f'{pad}<site name="{site}" group="3" pos="{mm(sub((c[0], c[1], zr[0]), p))}"/>')
        for j in children.get(name, []):
            w(f'{pad}<body name="{j["name"]}" pos="{mm(sub(j["point"], p))}">')
            lo, hi = (math.radians(r) for r in j["range"])
            ax = " ".join(str(a) for a in j["axis"])
            w(f'{pad}  <joint name="{j["name"]}" axis="{ax}" range="{lo:.4f} {hi:.4f}"/>  <!-- id {j["id"]}, {j["source"]} -->')
            emit_body(j["name"], indent + 1)
            w(f'{pad}</body>')
        if name == "trunk_base" and TAIL:
            emit_tail(indent)

    def emit_tail(indent):
        """Flexible USB tail: a chain of segments with passive pitch/yaw spring hinges, capsules along the cable."""
        pts = tail_points()
        seglen = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seglen)])
        nseg = TAIL["segments"]
        bounds = [int(np.argmin(np.abs(cum - cum[-1] * k / nseg))) for k in range(nseg)] + [len(pts) - 1]
        r = TAIL["radius_mm"] / 1000.0
        parent = np.zeros(3)
        opened = 0
        for i in range(nseg):
            a, b = bounds[i], bounds[i + 1]
            origin = pts[a]
            pad = "  " * (indent + i)
            w(f'{pad}<body name="tail{i + 1}" pos="{mm(origin - parent)}" childclass="tail">')
            opened += 1
            for ax, axis in (("pitch", "0 1 0"), ("yaw", "0 0 1")):
                w(f'{pad}  <joint name="passive_tail{i + 1}_{ax}" axis="{axis}"/>')
            for k in range(a, b):
                kg = TAIL["cable_kg"] * seglen[k] / cum[-1]
                w(f'{pad}  <geom name="tail{i + 1}_c{k - a}" type="capsule" size="{r:g}" '
                  f'fromto="{mm(pts[k] - origin)} {mm(pts[k + 1] - origin)}" mass="{kg:.6g}"/>')
            if i == nseg - 1:
                vols = [np.prod(bx["half"]) for bx in TAIL["plug_boxes"]]
                for j, bx in enumerate(TAIL["plug_boxes"]):
                    c = np.array(TAIL["P3"]) + np.array(bx["offset"]) - origin
                    w(f'{pad}  <geom name="tail_plug{j}" type="box" pos="{mm(c)}" size="{mm(bx["half"])}" '
                      f'mass="{TAIL["plug_kg"] * vols[j] / sum(vols):.6g}" rgba="0.72 0.71 0.76 1"/>')
            parent = origin
        for i in reversed(range(opened)):
            w("  " * (indent + i) + "</body>")

    w(f'    <body name="trunk_base" pos="0 0 {-sole_z / 1000.0 + 0.002:g}" childclass="soccat">')
    w('      <freejoint name="trunk_base_freejoint"/>')
    w(f'      <site name="imu" group="3" pos="{mm(R["imu_site"])}"/>')
    emit_body("trunk_base", 3)
    w('    </body>')
    w('  </worldbody>')
    # Model version as custom text: export reads it into the ONNX metadata (robot_model_version), since
    # SoCCat models share joint names (mjlab_microduck.robot.specs).
    w('  <custom>')
    w(f'    <text name="robot_model_version" data="{R["model"]}"/>')
    w('  </custom>')
    w('  <contact>')
    for b1, b2 in EXCLUDE_BODIES:
        w(f'    <exclude body1="{b1}" body2="{b2}"/>')
    w('  </contact>')
    w('  <actuator>')
    for j in JOINTS:
        w(f'    <position name="{j["name"]}" joint="{j["name"]}" class="soccat"/>')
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


def build_scene_xml() -> str:
    stand = R["poses"]["stand"]
    q = " ".join(f"{x:g}" for x in stand)
    qt = " ".join(f"{x:g}" for x in list(stand) + [0.0] * len(tail_joint_names()))
    # Trunk height for STAND is approximate; mjlab resets place the robot anyway.
    return f"""<mujoco model="soccat_scene">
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
  <keyframe>
    <key name="STAND" qpos="0 0 {R.get('stand_height_mm', 112.5) / 1000.0:g} 1 0 0 0 {qt}" ctrl="{q}"/>
  </keyframe>
</mujoco>
"""


def build_view_xml() -> str:
    """view_soccat.xml: scene_soccat.xml plus MuJoCo's noslip solver, for looking at the robot (MuJoCo viewer /
    simulate). Noslip stops the joint friction from creeping, which MuJoCo Warp (training) has no equivalent of,
    so training and the CPU rehearsal keep using scene_soccat.xml / robot_soccat.xml."""
    return ('<mujoco model="soccat_view">\n'
            '  <!-- GENERATED by build_mjcf.py. For viewing only: scene_soccat.xml + noslip (holds STAND without creep). -->\n'
            '  <include file="scene_soccat.xml"/>\n'
            '  <option noslip_iterations="10"/>\n'
            '</mujoco>\n')


def build_joint_map(robot_xml: str) -> str:
    """The joint lookup table (joint_map.yaml): policy index, ctrl index and servo ID of every servo joint.

    policy: index in the policy's actions and joint obs = MuJoCo joint order (the body tree), what mjlab trains with.
    ctrl:   index in MuJoCo ctrl and the STAND keyframe = actuator order (as written in <actuator>).
    servo:  Dynamixel ID on the robot's bus (robot.yaml `id`).
    Read by mjlab_microduck.robot.specs; everything that maps between the three goes through it."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(robot_xml)
    policy = [j.get("name") for j in root.find("worldbody").iter("joint")
              if not j.get("name", "").startswith("passive_")]
    ctrl = [a.get("joint") for a in root.find("actuator")]
    ids = {j["name"]: j["id"] for j in R["joints"]}
    assert sorted(policy) == sorted(ctrl) == sorted(ids), "joints, actuators and robot.yaml disagree"
    w = max(len(n) for n in policy)
    rows = [f"  - {{name: {n + ',':<{w + 1}} policy: {p:2d}, ctrl: {ctrl.index(n):2d}, servo: {ids[n]:2d}}}"
            for p, n in enumerate(policy)]
    return "\n".join([
        "# GENERATED by build_mjcf.py from robot.yaml: do not edit. Joint lookup table for this model.",
        "#   policy: index in the policy's actions and joint obs (MuJoCo joint order, as mjlab trains)",
        "#   ctrl:   index in MuJoCo ctrl and the STAND keyframe (actuator order)",
        "#   servo:  Dynamixel ID on the robot's bus",
        f"model: {R['model']}",
        "joints:",
        *rows, ""])


if __name__ == "__main__":
    robot_xml = build_robot_xml()
    (HERE / "robot_soccat.xml").write_text(robot_xml)
    (HERE / "scene_soccat.xml").write_text(build_scene_xml())
    (HERE / "joint_map.yaml").write_text(build_joint_map(robot_xml))
    (HERE / "view_soccat.xml").write_text(build_view_xml())
    print(f"wrote robot_soccat.xml, scene_soccat.xml (model {R['model']}, {len(JOINTS)} joints"
          f"{f', tail {len(tail_joint_names())} passive joints' if TAIL else ''})")
    if THINNED:
        print(f"shells {PRINT['design_wall_mm']} -> {PRINT['shell_wall_mm']} mm: {len(THINNED)} parts, "
              f"{sum(a for a, _ in THINNED.values()) * 1000:.1f} g -> {sum(b for _, b in THINNED.values()) * 1000:.1f} g")
    if INFILLED:
        print(f"infill ({PRINT['wall_mm']} mm walls, {PRINT['infill']:.0%}): {len(INFILLED)} solid parts, "
              f"{sum(a for a, _ in INFILLED.values()) * 1000:.1f} g -> {sum(b for _, b in INFILLED.values()) * 1000:.1f} g")
