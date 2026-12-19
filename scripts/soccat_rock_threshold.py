#!/usr/bin/env python3
"""PROTOTYPE: how much forward pitch rate does SoCCat v1.5 need to rock from its rump onto its feet?

Plain MuJoCo, training collision layers, position servos with an XL330-like torque-speed line (stall / no-load
below; not the BAM model, so thresholds are approximate). Each trial: robot tipped back (pitch th0) on the floor
with the legs at a random tuck, forward pitch rate w0 about the lowest point; the tuck is held until t1, then the
legs go to the crouch sit (arms: random targets in both phases). Success = tilt < 25 deg and trunk 80-110 mm for
the last 0.5 s of 2.5 s.   python scripts/soccat_rock_threshold.py [--trials 250] [--procs 4] [--seed 0]
"""
import argparse, math
from multiprocessing import Pool
import mujoco
import numpy as np

STALL, NOLOAD, DT = 0.77, 16.0, 0.002   # Nm, rad/s at ~7.4 V
RATES = (0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)


def build():
    import mjlab_microduck.tasks  # noqa: F401  (import order)
    from mjlab_microduck.robot import soccat_v15_constants as c
    s = c.get_soccat_v15_spec()
    c.SOCCAT_V15_GROUND_COLLISION.edit_spec(s)
    s.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], contype=1, conaffinity=1)
    s.option.timestep = DT
    return s.compile(), np.array(c.SOCCAT_V15_POSES["crouch_sit"])


def work(a):
    seed, n = a
    m, crouch = build(); d = mujoco.MjData(m); rng = np.random.default_rng(seed)
    jn = [m.actuator_trnid[i, 0] for i in range(m.nu)]
    qa, da = m.jnt_qposadr[jn], m.jnt_dofadr[jn]
    lo, hi = m.jnt_range[jn].T
    floor = m.geom("floor").id
    cg = [g for g in range(m.ngeom) if g != floor and (m.geom_contype[g] & 1 or m.geom_conaffinity[g] & 1)]
    ft = np.zeros(6); out = []
    for _ in range(n):
        w0 = RATES[rng.integers(len(RATES))]; th = rng.uniform(-1.6, -0.3); t1 = rng.uniform(0.0, 0.5)
        tuck = np.zeros(16)
        leg = np.array([0, 0, rng.uniform(-1.57, 0.2), rng.uniform(-0.3, 1.57), rng.uniform(-0.6, 1.57)])
        tuck[:5], tuck[5:10] = leg, -leg
        arm = rng.uniform([-2.4, 0.0], [2.6, 0.8]); tuck[12:14] = tuck[14:16] = arm
        end = np.r_[crouch, np.zeros(6)]; arm2 = rng.uniform([0.0, 0.0], [2.6, 0.5]); end[12:14] = end[14:16] = arm2
        mujoco.mj_resetData(m, d)
        d.qpos[2] = 0.3; d.qpos[3:7] = [math.cos(th / 2), 0, math.sin(th / 2), 0]
        d.qpos[qa] = np.clip(tuck, lo, hi); mujoco.mj_forward(m, d)
        dist = [(mujoco.mj_geomDistance(m, d, floor, g, 1.0, ft), ft[3], ft[5]) for g in cg if "tail" not in m.geom(g).name]
        gap, xp, zp = min(dist)
        d.qpos[2] -= gap - 0.0005
        # rotate about the contact point: v = w x r
        rx, rz = d.qpos[0] - xp, 0.3 - zp
        d.qvel[0], d.qvel[2], d.qvel[4] = w0 * rz, -w0 * rx, w0
        ok = 0; reach = 9.0
        for k in range(int(2.5 / DT)):
            t = k * DT; d.ctrl[:] = np.clip(tuck if t < t1 else end, lo, hi)
            v = d.qvel[da] / NOLOAD
            m.actuator_forcerange[:, 1] = STALL * np.clip(1 - v, 0.0, 1.0)
            m.actuator_forcerange[:, 0] = -STALL * np.clip(1 + v, 0.0, 1.0)
            mujoco.mj_step(m, d)
            if t > 2.0:
                up = d.xmat[1][8]; ok += (up > 0.906) and (0.08 < d.qpos[2] < 0.11)
        out.append((w0, th, t1, ok >= 0.49 / DT, math.degrees(math.acos(np.clip(d.xmat[1][8], -1, 1))), d.qpos[2], *leg, *arm, *arm2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--trials", type=int, default=250)
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    with Pool(a.procs) as p:
        r = np.array(sum(p.map(work, [(a.seed * 100 + i, a.trials) for i in range(a.procs)]), []), float)
    np.save("/tmp/rock_threshold.npy", r)
    print("w0 rad/s | trials | ends crouched on its feet | tip-back angle of the hits")
    for w in RATES:
        x = r[r[:, 0] == w]; h = x[x[:, 3] > 0]
        print(f"{w:8.1f} | {len(x):6d} | {len(h):4d} ({100 * len(h) / max(1, len(x)):4.1f}%) | "
              + (f"{np.degrees(h[:, 1]).min():.0f} to {np.degrees(h[:, 1]).max():.0f} deg" if len(h) else "-"))
