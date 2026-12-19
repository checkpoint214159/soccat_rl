#!/usr/bin/env python3
"""PROTOTYPE: from the hits of soccat_rock_threshold.py, search (CEM, plain MuJoCo) for a kick from REST:
settle 1 s in robot.yaml's rump_sit (arms 0) with no initial velocity, then three searched poses, then crouch. Reports whether a
settled, motionless robot on its rump reaches the crouch, and how often under small perturbations.
    python scripts/soccat_rock_refine.py [--seconds 45] [--procs 4]"""
import argparse, math, time
from multiprocessing import Pool
import mujoco
import numpy as np
from soccat_rock_threshold import build, STALL, NOLOAD, DT

# params: pose A leg(3) arm(2) | pose B leg(3) arm(2) | pose C leg(3) arm(2) | arm end(2) | tA tB tC
LO = np.array([-1.57, -.3, -.6, -2.4, 0.] * 3 + [0., 0., .05, .05, .04])
HI = np.array([.2, 1.57, 1.57, 2.6, 1.0] * 3 + [2.6, .6, .9, .7, .6])
G = {}


def init():
    m, G["crouch"] = build(); from mjlab_microduck.robot.soccat_v15_constants import SOCCAT_V15_POSES as P; G["rump"] = np.r_[P["rump_sit"], np.zeros(6)]; G["m"], G["d"] = m, mujoco.MjData(m)
    jn = m.actuator_trnid[:, 0]; G["qa"], G["da"] = m.jnt_qposadr[jn], m.jnt_dofadr[jn]; G["r"] = m.jnt_range[jn].T


def full(p):
    q = np.zeros(16); q[2:5] = p[:3]; q[5:10] = -q[:5]; q[12:14] = q[14:16] = p[3:5]; return np.clip(q, *G["r"])


def run(a):
    p, th0, seed = a; m, d = G["m"], G["d"]; rng = np.random.default_rng(seed) if seed else None
    tg = [G["rump"].copy(), full(p[0:5]), full(p[5:10]), full(p[10:15])]
    e = np.zeros(16); e[:10] = G["crouch"]; e[12:14] = e[14:16] = p[15:17]; tg.append(np.clip(e, *G["r"]))
    s = 1.0
    if rng is not None:
        tg = [np.clip(t + rng.normal(0, .03, 16), *G["r"]) for t in tg]; s = rng.uniform(.9, 1.1); th0 = th0 + rng.normal(0, .05)
    mujoco.mj_resetData(m, d); d.qpos[2] = .066; d.qpos[3:7] = [math.cos(th0 / 2), 0, math.sin(th0 / 2), 0]; d.qpos[G["qa"]] = tg[0]
    b = 1.0 + np.r_[0, np.cumsum(p[17:20])]; hold = n = 0; best = -1.0; rest = None
    for k in range(int((b[3] + 1.8) / DT)):
        t = k * DT; d.ctrl[:] = tg[int((t >= b).sum())]; v = d.qvel[G["da"]] / NOLOAD
        m.actuator_forcerange[:, 1] = s * STALL * np.clip(1 - v, 0, 1); m.actuator_forcerange[:, 0] = -s * STALL * np.clip(1 + v, 0, 1)
        mujoco.mj_step(m, d); up = d.xmat[1][8]; z = d.qpos[2]
        if k == int(1.0 / DT) - 1:
            rest = (math.degrees(math.asin(np.clip(d.xmat[1][6] * -1, -1, 1))), z, float(np.abs(d.qvel[:6]).max()))
            if z > .068 or rest[2] > .15: return -5.0, False, rest   # must be motionless and in the rump sit
        if t > b[3]: best = max(best, up * min(z / .0935, 1.05))
        if t > b[3] + 1.0: n += 1; hold += (up > .906 and .08 < z < .11)
    return best + 3 * hold / n, hold == n, rest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seconds", type=float, default=45); ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0); a = ap.parse_args(); rng = np.random.default_rng(a.seed)
    r = np.load("/tmp/rock_threshold.npy"); h = r[r[:, 3] > 0]; print(len(h), "hits to start from")
    # cols: w0 th t1 ok tilt z | leg 5 | arm 2 | arm2 2
    seeds = [np.r_[np.tile(np.r_[x[8:11], x[11:13]], 3), x[13:15], .3, .2, max(.05, x[2])] for x in h]
    th = -0.40; t0 = time.time(); K = len(seeds)
    mean = np.array(seeds); std = np.full_like(mean, .22) * (HI - LO); best = (-9, None); it = 0
    with Pool(a.procs, init) as pool:
        while time.time() - t0 < a.seconds:
            per = 240 // K; x = np.clip(mean[:, None] + std[:, None] * rng.normal(size=(K, per, 20)), LO, HI); x[:, 0] = np.clip(mean, LO, HI)
            o = pool.map(run, [(p, th, 0) for p in x.reshape(-1, 20)], chunksize=8); sc = np.array([y[0] for y in o]).reshape(K, per)
            for i in range(K):
                j = np.argsort(-sc[i])[:max(3, per // 6)]; mean[i] = x[i, j].mean(0); std[i] = .3 * std[i] + .7 * x[i, j].std(0) + .01 * (HI - LO)
            i, j = np.unravel_index(sc.argmax(), sc.shape)
            if sc[i, j] > best[0]: best = (sc[i, j], x[i, j].copy())
            print(f"it {it} {time.time() - t0:.0f}s best {sc.max():.2f} (all-time {best[0]:.2f}) ok {sum(y[1] for y in o)}/{len(o)}", flush=True); it += 1
        o = pool.map(run, [(best[1], th, 0)] + [(best[1], th, s) for s in range(1, 81)])
    print("best from rest:", "REACHES AND HOLDS THE CROUCH" if o[0][1] else "fails", "| rest pitch, z, speed", np.round(o[0][2], 3), "| perturbed", f"{sum(y[1] for y in o[1:])}/80")
    np.save(f"/tmp/rock_best_{a.seed}.npy", best[1]); print(np.round(best[1], 2).tolist())
