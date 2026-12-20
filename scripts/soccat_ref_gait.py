"""Generate SoCCat's reference walking gait for imitation (DeepMimic-style) training.

A kinematic gait, not a dynamic one: foot trajectories in the trunk frame, turned into leg joint
angles by damped-least-squares IK on the SoCCat v1.4 MJCF. Tabulated over a command grid
(vx, vy, wz) and gait phase; the env interpolates the table at run time.

Gait: period T, each foot swings for SWING of the cycle (left in [0.05, 0.45), right half a cycle
later), so both feet are down for 10% around each switch. During stance a foot moves with the
ground in the trunk frame (-v at that point, including the turn), during swing it returns along a
smooth arc lifted by H. The trunk sways A sideways over the stance foot and walks CROUCH lower than
STAND (STAND has straight knees, which IK cannot move from). Step size is clamped to what the
101.5 mm leg reaches, so the reference saturates near 0.21 m/s; tracking rewards ask for the rest.

Usage: uv run scripts/soccat_ref_gait.py [out.npz] [--dy-max M]   (default: ref_gait.npz next to the MJCF)
  v1 (ref_gait.npz): defaults. v2 (ref_gait_v2.npz): --dy-max 0.018 (side steps up to ~0.15 m/s).
  v3 (ref_gait_v3.npz, stairs): --dy-max 0.018 --lift 0.014 --crouch 0.003. Standing taller is what lets the foot go
  higher; at 16 mm the IK misses by over 1 mm and the joints need 14 rad/s.
"""

import sys
import time
from pathlib import Path

import mujoco
import numpy as np

import mjlab_microduck.robot.soccat_constants  # noqa: F401  (first: circular import otherwise)
from mjlab_microduck.robot.soccat_constants import SOCCAT_XML, get_soccat_spec

T = 0.4          # gait period (s)
SWING = 0.4      # swing fraction of the cycle per foot (0.16 s in the air)
LEFT_SWING_START = 0.05
H = 0.01         # swing height (m); the walking policy lifts ~13 mm, the knee allows little more
A = 0.008        # lateral trunk sway amplitude (m)
CROUCH = 0.006   # trunk lower than STAND (m)
STAND_Z = 0.1189
DX_MAX, DY_MAX, YAW_MAX = 0.025, 0.012, 0.25  # half-stride clamps (m, m, rad): IK error < 0.5 mm

VX = np.linspace(-0.4, 0.4, 9)
VY = np.linspace(-0.3, 0.3, 7)
WZ = np.linspace(-1.0, 1.0, 9)
N_PHASE = 40

LEG_JOINTS = [f"{s}_{j}" for s in ("left", "right") for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
STAND = np.array([0, 0, -0.45797, -0.00489, 0.45291, 0, 0, 0.45797, 0.00489, -0.45291])


def smooth(s):  # 0..1 -> 0..1 with zero end velocity
    return 0.5 - 0.5 * np.cos(np.pi * s)


def foot_targets(vx, vy, wz, phase, p0):
    """Trunk-frame foot positions (2,3) and yaws (2,) at this phase."""
    ts = (1.0 - SWING) * T
    sway = A * np.sin(2 * np.pi * (phase - LEFT_SWING_START))  # >0: trunk over right foot (left swinging)
    pos, yaw = np.zeros((2, 3)), np.zeros(2)
    for f, start in enumerate((LEFT_SWING_START, LEFT_SWING_START + 0.5)):
        u = (phase - start) % 1.0
        vfx, vfy = vx - wz * p0[f, 1], vy + wz * p0[f, 0]  # ground velocity at the foot, trunk frame
        dx = np.clip(vfx * ts / 2, -DX_MAX, DX_MAX)
        dy = np.clip(vfy * ts / 2, -DY_MAX, DY_MAX)
        dyaw = np.clip(wz * ts / 2, -YAW_MAX, YAW_MAX)
        if u < SWING:  # swing: -d -> +d, lifted
            s = u / SWING
            k = -1 + 2 * smooth(s)
            z = H * np.sin(np.pi * s)
        else:          # stance: +d -> -d, on the ground
            s = (u - SWING) / (1 - SWING)
            k = 1 - 2 * s
            z = 0.0
        pos[f] = p0[f] + [k * dx, k * dy + sway, z]
        yaw[f] = k * dyaw
    return pos, yaw


class LegIK:
    def __init__(self):
        self.m = get_soccat_spec().compile()
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in LEG_JOINTS])
        self.dadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in LEG_JOINTS])
        self.lo = np.array([m.jnt_range[m.joint(n).id][0] for n in LEG_JOINTS])
        self.hi = np.array([m.jnt_range[m.joint(n).id][1] for n in LEG_JOINTS])
        mid, half = (self.lo + self.hi) / 2, (self.hi - self.lo) / 2
        self.lo, self.hi = mid - 0.9 * half, mid + 0.9 * half  # = soft_joint_pos_limit_factor
        self.sites = [m.site("left_foot").id, m.site("right_foot").id]
        self.z = STAND_Z - CROUCH
        self.set(STAND)
        mujoco.mj_kinematics(m, self.d)
        p0 = np.array([self.d.site_xpos[s] for s in self.sites])
        p0[:, 2] = 0.0
        self.p0 = p0  # nominal sole positions (z = 0 = floor)

    def set(self, q, z=STAND_Z):
        self.d.qpos[:] = 0
        self.d.qpos[:7] = [0, 0, z, 1, 0, 0, 0]
        self.d.qpos[self.qadr] = q

    def solve(self, pos, yaw, q0, iters=60):
        """pos: (2,3) sole targets in the world, trunk at (0, 0, STAND_Z - CROUCH), no rotation."""
        m, d = self.m, self.d
        q = q0.copy()
        w = np.array([1, 1, 1, 0.05, 0.05, 0.05])  # metres vs radians; roll is underactuated
        for _ in range(iters):
            self.set(q, self.z)
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            J, e = [], []
            for f, s in enumerate(self.sites):
                jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
                mujoco.mj_jacSite(m, d, jp, jr, s)
                tgt = pos[f]
                ep = tgt - d.site_xpos[s]
                R = d.site_xmat[s].reshape(3, 3)
                Rt = np.array([[np.cos(yaw[f]), -np.sin(yaw[f]), 0], [np.sin(yaw[f]), np.cos(yaw[f]), 0], [0, 0, 1]])
                Re = Rt @ R.T
                er = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
                er[0] *= 0.1  # foot roll: no ankle roll joint, keep it soft
                J.append(np.vstack([jp, jr])[:, self.dadr] * w[:, None])
                e.append(np.concatenate([ep, er]) * w)
            J, e = np.vstack(J), np.concatenate(e)
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(len(e)), e)
            q = np.clip(q + dq, self.lo, self.hi)
            if np.abs(dq).max() < 1e-7:
                break
        return q, np.abs(e[[0, 1, 2, 6, 7, 8]]).max()  # worst position error (m)


def main(out: Path):
    ik = LegIK()
    p0 = ik.p0
    t0 = time.time()
    q_stand, err = ik.solve(p0, np.zeros(2), STAND)
    print(f"stand pose {np.round(q_stand, 3)} err {err * 1000:.2f} mm")
    table = np.zeros((len(VX), len(VY), len(WZ), N_PHASE, 10), dtype=np.float32)
    worst = 0.0
    for i, vx in enumerate(VX):
        for j, vy in enumerate(VY):
            for k, wz in enumerate(WZ):
                q = q_stand.copy()
                for _ in range(2):  # second lap warm-starts phase 0 from the end of the cycle
                    for n in range(N_PHASE):
                        pos, yaw = foot_targets(vx, vy, wz, n / N_PHASE, p0)
                        q, err = ik.solve(pos, yaw, q)
                        table[i, j, k, n] = q
                worst = max(worst, err)
        print(f"vx {vx:+.2f} done, worst foot error so far {worst * 1000:.1f} mm, {time.time() - t0:.0f} s", flush=True)
    np.savez(out, dy_max=DY_MAX, table=table, q_stand=q_stand.astype(np.float32), vx=VX, vy=VY, wz=WZ,
             period=T, swing=SWING, left_swing_start=LEFT_SWING_START, swing_height=H,
             crouch=CROUCH, joints=np.array(LEG_JOINTS))
    print("wrote", out)


if __name__ == "__main__":
    args = sys.argv[1:]
    for flag, name in (("--dy-max", "DY_MAX"), ("--lift", "H"), ("--crouch", "CROUCH")):
        if flag in args:
            i = args.index(flag)
            globals()[name] = float(args[i + 1])
            del args[i:i + 2]
    main(Path(args[0]) if args else Path(SOCCAT_XML).parent / "ref_gait.npz")
