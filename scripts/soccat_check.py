"""Physics sanity checks for the SoCCat MJCF, run before any training.

  uv run --no-project --with mujoco --with numpy python scripts/soccat_check.py [scene.xml]

Default scene: robot/soccat (v1.4). For v1.5: src/mjlab_microduck/robot/soccat_v15/scene_soccat.xml.
Passive joints (v1.5's tail) stay at zero; the 16 servo joints are addressed by name.

1. Model loads; prints total mass, per-body mass, CoM vs the support polygon.
2. Joint sign check: both feet must move identically under a mirrored crouch.
3. STAND proposal: lean that puts the CoM over the ankle axes, per crouch angle.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "src/mjlab_microduck/robot/soccat/scene_soccat.xml"

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)
J = [m.joint(i).name for i in range(1, m.njnt) if not m.joint(i).name.startswith("passive_")]  # skip freejoint
assert len(J) == 16 and m.nu == 16, (len(J), m.nu)
QADR = [int(m.joint(n).qposadr[0]) for n in J]


def set_q(q: np.ndarray) -> None:
    """Servo joint angles (in J's order) into qpos; passive joints stay where they are."""
    d.qpos[QADR] = q


print(f"total mass {mujoco.mj_getTotalmass(m) * 1000:.0f} g")
for b in range(1, m.nbody):
    print(f"  {m.body(b).name:22s} {m.body_mass[b] * 1000:6.1f} g")

mujoco.mj_forward(m, d)
com = d.subtree_com[1]
feet = [d.site("left_foot").xpos, d.site("right_foot").xpos]
print(f"zero pose CoM (mm): {np.round(com * 1000, 1)}  feet x: {[round(f[0] * 1000, 1) for f in feet]}")


def leg_pose(phi: float, lean: float) -> np.ndarray:
    """Crouch by phi (rad) with feet flat; lean shifts hip pitch forward by `lean`.

    Thigh swings forward by phi, shin back by phi, foot stays flat. Signs follow
    each joint's axis: rotation about +y by +q tilts a downward link toward -x.
    """
    q = np.zeros(16)
    for side in ("left", "right"):
        s = lambda name: int(np.sign(m.jnt_axis[m.joint(f"{side}_{name}").id][1]))  # noqa: E731
        i = lambda name: J.index(f"{side}_{name}")  # noqa: E731
        thigh = -(phi + lean)          # absolute thigh pitch about +y (forward = negative)
        shin = phi - lean               # absolute shin pitch about +y
        q[i("hip_pitch")] = s("hip_pitch") * thigh
        q[i("knee")] = s("knee") * (shin - thigh)
        q[i("ankle")] = s("ankle") * (0.0 - shin)
    return q


# 2. sign check
mujoco.mj_resetData(m, d)
q0 = leg_pose(0.3, 0.0)
set_q(q0)
mujoco.mj_kinematics(m, d)
lf, rf = d.site("left_foot").xpos.copy(), d.site("right_foot").xpos.copy()
print(f"crouch 0.3 rad: left foot z {lf[2]*1000:.1f} x {lf[0]*1000:.1f} | right foot z {rf[2]*1000:.1f} x {rf[0]*1000:.1f} (should match)")


def com_minus_ankle(q: np.ndarray) -> tuple[float, float]:
    """Trunk placed so the soles are on the floor; returns (CoM x - ankle x, trunk z)."""
    mujoco.mj_resetData(m, d)
    set_q(q)
    mujoco.mj_kinematics(m, d)
    d.qpos[2] -= min(d.site("left_foot").xpos[2], d.site("right_foot").xpos[2])
    mujoco.mj_forward(m, d)
    ankle_x = 0.5 * (d.xanchor[m.joint("left_ankle").id][0] + d.xanchor[m.joint("right_ankle").id][0])
    return d.subtree_com[1][0] - ankle_x, d.qpos[2]


# 3. Kinematic STAND proposal: for each crouch angle, find the lean that puts the
# CoM over the ankle axes (microduck's STAND2 criterion).
print("\nSTAND proposals (CoM over ankle axis):")
for phi in (0.3, 0.4, 0.5):
    lo, hi = -0.4, 0.4
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        err, _z = com_minus_ankle(leg_pose(phi, mid))
        f_lo, _ = com_minus_ankle(leg_pose(phi, lo))
        if np.sign(err) == np.sign(f_lo):
            lo = mid
        else:
            hi = mid
    q = leg_pose(phi, mid)
    err, z = com_minus_ankle(q)
    print(f"  phi {phi:.2f} lean {mid:+.3f}: trunk z {z * 1000:.1f} mm, CoM-ankle {err * 1000:+.2f} mm")
    print("    qpos:", " ".join(f"{x:.4f}" for x in q))

# 4. Passive-margin comparison with microduck. Under plain XML position
# actuators neither robot holds a stand passively for long (gravity stiffness
# m*g*h is about equal to the two ankles' kp), so balance is the policy's job.
# Run the real settle test under the BAM actuator inside mjlab.
md = mujoco.MjModel.from_xml_path(str(ROOT / "src/mjlab_microduck/robot/microduck/scene_walk.xml"))
mdd = mujoco.MjData(md)
mujoco.mj_resetDataKeyframe(md, mdd, md.key("STAND").id)
mujoco.mj_forward(md, mdd)
rows = []
for name, mm_, dd in (("microduck STAND", md, mdd), ("soccat zero", m, d)):
    if name.startswith("soccat"):
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
    M = mujoco.mj_getTotalmass(mm_)
    h = dd.subtree_com[1][2] - dd.site("left_foot").xpos[2]
    rows.append(f"  {name:16s} mass {M * 1000:4.0f} g  CoM above sole {h * 1000:4.0f} mm  m*g*h {M * 9.81 * h:.2f} Nm/rad  2x ankle kp {2 * mm_.actuator_gainprm[0, 0]:.2f}")
print("\npassive margin vs microduck:")
print("\n".join(rows))
