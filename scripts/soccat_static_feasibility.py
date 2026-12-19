#!/usr/bin/env python3
# PROTOTYPE. Run: python scripts/soccat_static_feasibility.py src/mjlab_microduck/robot/soccat_v15/scene_soccat.xml [--n 41] [--arms] [--knee-max 2.2] [--save out.npy] [--no-self]
"""Static feasibility of low poses for SoCCat v1.5: can it hold any pose between rump sit and crouch?

For symmetric leg poses (hip pitch, knee, ankle; hip yaw/roll 0) with the trunk pitched so the soles are flat:
  - place the robot on the floor (lowest floor-colliding point at z = 0);
  - keep poses that rest only on the support set (feet, or feet + arms), every other floor-colliding part
    >= 4 mm clear (tail ignored: passive, may drag, carries no load here);
  - centre of mass inside the support polygon (margin reported);
  - joint torques to hold it: vertical contact forces f >= 0 at the support points chosen by an LP that
    minimises the largest actuated-joint torque, from qfrc_bias (gravity, qvel = 0) = Jc^T f + tau.
Reports the lowest trunk height holdable per torque budget. Static only: momentum can bridge gaps.
"""
import math
import re
import sys
import time

import mujoco
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError

SCENE = sys.argv[1]
ARMS = "--arms" in sys.argv
CHECK_SELF = "--no-self" not in sys.argv
N_LEG = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 41

m = mujoco.MjModel.from_xml_path(SCENE)
d = mujoco.MjData(m)
if "--knee-max" in sys.argv:   # what-if: a wider knee range (analysis only; thigh/shin interference not modelled)
    km = float(sys.argv[sys.argv.index("--knee-max") + 1])
    for n in ("left_knee", "right_knee"):
        m.jnt_range[m.joint(n).id] = (-km, km)
if "--hip-back" in sys.argv:   # what-if: both hip mounts moved back (-x, towards the tail) on the trunk, in metres
    hb = float(sys.argv[sys.argv.index("--hip-back") + 1])
    for n in ("left_hip_yaw", "right_hip_yaw"):
        m.body_pos[m.body(n).id][0] -= hb
name = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
FLOOR = [r"^(left|right)_foot_collision$", r"^(FRONT|BACK|HEADSHELL|ARML|ARMR)$",
         r"^leg_[LR]_(HAUNCH|SPO|THIGH|FOOT)$"]
TAIL = r"^tail(\d+_c\d+|_plug\d+)$"
FEET = r"^((left|right)_foot_collision|leg_[LR]_FOOT)$"
HANDS = r"^(ARML|ARMR)$"
geoms = [i for i in range(m.ngeom) if any(re.match(p, name(i)) for p in FLOOR)]
assert len(geoms) >= 12, [name(i) for i in geoms]
support_set = [i for i in geoms if re.match(FEET, name(i)) or (ARMS and re.match(HANDS, name(i)))]
others = [i for i in geoms if i not in support_set]


def local_points(i):
    t, s = m.geom_type[i], m.geom_size[i]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[i]
        return m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float), 0.0
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return np.array([[sx * s[0], sy * s[1], sz * s[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]), 0.0
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return np.array([[0, 0, -s[1]], [0, 0, s[1]]]), s[0]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return np.zeros((1, 3)), s[0]
    raise ValueError(f"geom type {t} ({name(i)})")


LOC = {i: local_points(i) for i in geoms}
# self-contact layer of the training model (soccat_v15_constants SOCCAT_V15_GROUND_COLLISION: contype/conaffinity 2)
SELF = [r"^(BPLATE|LTABL|LTABR)$", r"^BACK_(0|2|3|4|5|14)_collision$", r"^FRONT_(0|1|5|17)_collision$",
        r"^leg_[LR]_(SPI|KS|AS|RS|THIGH|FOOT)$"]
self_geoms = [i for i in range(m.ngeom) if any(re.match(p, name(i)) for p in SELF)]
assert len(self_geoms) >= 20, [name(i) for i in self_geoms]


def related(b1, b2):   # same body or parent/child: never checked (as MuJoCo's default parent filter)
    return b1 == b2 or m.body_parentid[b1] == b2 or m.body_parentid[b2] == b1


SELF_PAIRS = [(a, b) for k, a in enumerate(self_geoms) for b in self_geoms[k + 1:]
              if not related(m.geom_bodyid[a], m.geom_bodyid[b])]
_ft = np.zeros(6)


def self_collides(tol=0.0005):
    for a, b in SELF_PAIRS:
        if mujoco.mj_geomDistance(m, d, a, b, 0.01, _ft) < -tol:
            return True
    return False
jid = lambda n: m.joint(n).id
qa = lambda n: m.jnt_qposadr[jid(n)]
act_dofs = [m.jnt_dofadr[m.actuator_trnid[a, 0]] for a in range(m.nu)]
act_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, m.actuator_trnid[a, 0]) for a in range(m.nu)]
sole = m.geom("left_foot_collision").id
root = 1
mass = m.body_subtreemass[root]


def pose(hip, knee, ankle, shoulder, theta):
    d.qpos[:] = 0
    d.qpos[3:7] = [math.cos(theta / 2), 0, math.sin(theta / 2), 0]
    for side, sg in (("left", 1), ("right", -1)):   # right leg = negated mirror of the left
        d.qpos[qa(f"{side}_hip_pitch")], d.qpos[qa(f"{side}_knee")], d.qpos[qa(f"{side}_ankle")] = \
            sg * hip, sg * knee, sg * ankle
        d.qpos[qa(f"{side}_shoulder_pitch")] = shoulder   # arms: same sign both sides
    d.qvel[:] = 0
    mujoco.mj_kinematics(m, d)


def world_points(i):
    p, r = LOC[i]
    w = d.geom_xpos[i] + p @ d.geom_xmat[i].reshape(3, 3).T
    return w, r


def evaluate(hip, knee, ankle, shoulder):
    pose(hip, knee, ankle, shoulder, 0.0)
    z = d.geom_xmat[sole].reshape(3, 3)[:, 2]
    theta = math.atan2(-z[0], z[2])            # rotate about y so the sole's normal is vertical
    pose(hip, knee, ankle, shoulder, theta)
    if d.geom_xmat[sole].reshape(3, 3)[2, 2] < 0.999:
        return None
    low = {i: (lambda w, r: (w[:, 2] - r).min())(*world_points(i)) for i in geoms}
    ground = min(low.values())
    if min(low[i] for i in support_set) > ground + 1e-4:
        return None                             # something other than the support set is lowest
    if any(low[i] < ground + 0.004 for i in others):
        return None                             # body / rump not clear of the floor
    if CHECK_SELF and self_collides():
        return None                             # parts pass through each other
    pts, bodies, is_foot = [], [], []
    for i in support_set:
        w, r = world_points(i)
        lo = w[:, 2] - r
        for k in np.nonzero(lo < ground + 0.002)[0]:
            pts.append([w[k, 0], w[k, 1], ground]); bodies.append(m.geom_bodyid[i])
            is_foot.append(bool(re.match(FEET, name(i))))
    pts = np.array(pts)
    if len(pts) < 3:
        return None
    try:
        hull = ConvexHull(pts[:, :2])
    except QhullError:
        return None
    mujoco.mj_comPos(m, d)
    com = d.subtree_com[root]
    margin = -float((hull.equations[:, :2] @ com[:2] + hull.equations[:, 2]).max())
    fp = pts[np.array(is_foot)]
    try:   # the same pose with the weight on the feet alone (hands lifted without moving anything else)
        fh = ConvexHull(fp[:, :2]) if len(fp) >= 3 else None
        feet_margin = -float((fh.equations[:, :2] @ com[:2] + fh.equations[:, 2]).max()) if fh else -1.0
    except QhullError:
        feet_margin = -1.0
    trunk_z = d.xpos[root][2] - ground
    res = dict(hip=hip, knee=knee, ankle=ankle, shoulder=shoulder, theta=theta, trunk_z=trunk_z, margin=margin,
               hands=any(re.match(HANDS, name(i)) for i in support_set if low[i] < ground + 0.002),
               feet_margin=feet_margin)
    if margin < 0:
        return res | dict(tau=None)
    # static torques: LP over contact forces f >= 0 (vertical) minimising max |tau|
    mujoco.mj_forward(m, d)                     # qfrc_bias with qvel = 0 = gravity
    bias = d.qfrc_bias.copy()
    jac = np.zeros((3, m.nv))
    Jz = []
    for p, b in zip(pts, bodies):
        mujoco.mj_jac(m, d, jac, None, p, b)
        Jz.append(jac[2].copy())
    Jz = np.array(Jz)                           # (n, nv)
    n = len(pts)
    A_eq, b_eq = Jz[:, :6].T, bias[:6]          # free-body equilibrium by contact forces alone
    Ja = Jz[:, act_dofs].T                      # tau = bias_a - Ja f, |tau| <= t
    ba = bias[act_dofs]
    c = np.r_[np.zeros(n), 1.0]
    A_ub = np.block([[-Ja, -np.ones((len(ba), 1))], [Ja, -np.ones((len(ba), 1))]])
    b_ub = np.r_[-ba, ba]
    lp = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=np.c_[A_eq, np.zeros(6)], b_eq=b_eq,
                 bounds=[(0, None)] * n + [(0, None)], method="highs")
    if lp.status != 0:
        return res | dict(tau=None)
    tau = ba - Ja @ lp.x[:n]
    j = int(np.abs(tau).argmax())
    return res | dict(tau=float(np.abs(tau).max()), tau_joint=act_names[j],
                      knee_tau=float(abs(tau[act_names.index("left_knee")])))


rng = {n: m.jnt_range[jid(n)] for n in ("left_hip_pitch", "left_knee", "left_ankle", "left_shoulder_pitch")}
grid = lambda n, k: np.linspace(rng[n][0], rng[n][1], k)
SHOULDER = float(sys.argv[sys.argv.index("--shoulder") + 1]) if "--shoulder" in sys.argv else 0.0   # feet only, arms held here
shoulders = grid("left_shoulder_pitch", 14) if ARMS else [SHOULDER]
t0 = time.time()
out = []
for s in shoulders:
    for h in grid("left_hip_pitch", N_LEG):
        for k in grid("left_knee", N_LEG):
            for a in grid("left_ankle", N_LEG):
                r = evaluate(h, k, a, s)
                if r is not None:
                    out.append(r)
print(f"{'feet + arms' if ARMS else 'feet only'}: {len(shoulders) * N_LEG ** 3} poses in {time.time() - t0:.0f} s; "
      f"{len(out)} rest on the support set only; {sum(r['margin'] >= 0 for r in out)} with the CoM over it")
print(f"robot mass {mass * 1000:.0f} g; reference trunk z: rump_sit 61 mm, crouch_sit 93.5 mm, stand 116.8 mm")
for budget in (None, 0.963, 0.6, 0.4):
    for marg in (0.0, 0.005):
        ok = [r for r in out if r["margin"] >= marg and r.get("tau") is not None and (budget is None or r["tau"] <= budget)]
        if not ok:
            print(f"  torque <= {budget or 'any':>5} Nm, CoM margin >= {marg * 1000:.0f} mm: NONE"); continue
        b = min(ok, key=lambda r: r["trunk_z"])
        print(f"  torque <= {str(budget or 'any'):>5} Nm, CoM margin >= {marg * 1000:.0f} mm: lowest trunk z {b['trunk_z'] * 1000:5.1f} mm"
              f" (hip {b['hip']:+.2f} knee {b['knee']:+.2f} ankle {b['ankle']:+.2f} shoulder {b['shoulder']:+.2f},"
              f" trunk pitch {math.degrees(b['theta']):+.0f} deg, margin {b['margin'] * 1000:.0f} mm, max torque {b['tau']:.2f} Nm"
              f" at {b['tau_joint']}{', hands down' if b['hands'] else ''}) [{len(ok)} poses]")
# height bands: how much of the rump -> crouch range is statically holdable
print("  holdable (CoM margin >= 5 mm, torque <= 0.963 Nm) by trunk height band:")
for lo in range(50, 120, 10):
    band = [r for r in out if lo <= r["trunk_z"] * 1000 < lo + 10]
    ok = [r for r in band if r["margin"] >= 0.005 and r.get("tau") is not None and r["tau"] <= 0.963]
    best_m = max((r["margin"] for r in band), default=float("nan"))
    print(f"    {lo:3d}-{lo + 10:3d} mm: {len(band):6d} feet-only poses, {len(ok):5d} holdable; best CoM margin {best_m * 1000:+.0f} mm"
          + (f", min torque {min(r['tau'] for r in ok):.2f} Nm" if ok else ""))
if "--save" in sys.argv:
    np.save(sys.argv[sys.argv.index("--save") + 1], np.array(out, dtype=object), allow_pickle=True)
