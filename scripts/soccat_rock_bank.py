#!/usr/bin/env python3
"""Build robot/soccat_v15/rock_bank.npz: mid-rock spawn states for the Rise task (soccat_rise_env_cfg.py).
Random leg / arm poses (left-right symmetric), trunk pitched -95..+20 deg, lowest non-tail point placed on the floor,
self-colliding poses dropped. Per state: z, pitch, q (16, policy order) and the floor-contact offset (rx, rz) that
turns a pitch rate into a root velocity.   python scripts/soccat_rock_bank.py [--n 4096]"""
import argparse, math
from pathlib import Path
import mujoco, numpy as np
from soccat_rock_threshold import build

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=4096); a = ap.parse_args()
m, _ = build(); d = mujoco.MjData(m); rng = np.random.default_rng(0); jn = m.actuator_trnid[:, 0]; qa = m.jnt_qposadr[jn]
floor = m.geom("floor").id; ft = np.zeros(6)
cg = [g for g in range(m.ngeom) if g != floor and m.geom_conaffinity[g] & 1 and "tail" not in m.geom(g).name]
rows = []; tried = 0
while len(rows) < a.n:
    tried += 1; th = rng.uniform(-1.66, 0.35); q = np.zeros(16)
    q[:5] = [0, 0, rng.uniform(-1.55, .3), rng.uniform(-.2, 1.55), rng.uniform(-.4, 1.55)]; q[5:10] = -q[:5]
    q[12:14] = q[14:16] = rng.uniform([-1.5, 0.], [2.5, .6])
    d.qpos[:] = 0; d.qpos[2] = .3; d.qpos[3:7] = [math.cos(th / 2), 0, math.sin(th / 2), 0]; d.qpos[qa] = q
    mujoco.mj_forward(m, d)
    if any(c.dist < -.001 for c in d.contact[:d.ncon]): continue
    gap, x, z = min((mujoco.mj_geomDistance(m, d, floor, g, 1., ft), ft[3], ft[5]) for g in cg)
    rows.append(np.r_[.3 - gap + .001, th, q, -x, .3 - z])
r = np.array(rows, np.float32); out = Path(__file__).resolve().parents[1] / "src/mjlab_microduck/robot/soccat_v15/rock_bank.npz"
np.savez_compressed(out, z=r[:, 0], pitch=r[:, 1], q=r[:, 2:18], contact=r[:, 18:20])
print(f"{len(r)} of {tried} tried -> {out} ({out.stat().st_size // 1024} KB); z {r[:, 0].min():.3f}..{r[:, 0].max():.3f}; rz {r[:,19].min():.3f}..{r[:,19].max():.3f}")
