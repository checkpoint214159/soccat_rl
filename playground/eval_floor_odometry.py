#!/usr/bin/env python3
"""Drive the walking robot along test routes and compare floor-plane odometry with the runtime's dead reckoning.

Both estimates only use what the real robot has. Floor odometry: eye camera, IMU orientation, joint angles.
Dead reckoning (runtime/soccat_runtime/control.py): commanded speed x gain (0.92 forward, 1.0 sideways), IMU heading.
Ground truth is the simulated trunk position.

    MUJOCO_GL=egl PYTHONPATH=src:playground python playground/eval_floor_odometry.py --floor textured
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from floor_odometry import FloorOdometry  # noqa: E402
from policies import PolicyRegistry  # noqa: E402
from sim import CONTROL_DT, SimCore  # noqa: E402

DR_GAIN = (0.92, 1.0)   # runtime/soccat_runtime/config.py: XL330 forward gain as measured in simulation, sideways 1.0

# Each route: a list of (seconds, vx, vy, wz, head) segments, ("walk_to", x, y) waypoints, ("push", fx, fy, seconds)
# shoves (N, robot frame) and ("spawn", kind, x, y) props; positions in the robot frame at the start.
# head: None (the policy has it) or (neck yaw deg, head pitch deg).
ROUTES = {
    "straight": [(15.0, 0.20, 0.0, 0.0, None)],
    "arc": [(20.0, 0.15, 0.0, 0.30, None)],
    "square": [("walk_to", 0.8, 0.0), ("walk_to", 0.8, 0.8), ("walk_to", 0.0, 0.8), ("walk_to", 0.0, 0.0)],
    "sidestep": [(8.0, 0.0, 0.10, 0.0, None), (8.0, 0.15, 0.0, 0.0, None), (8.0, 0.0, -0.10, 0.0, None)],
    "head_sweep": [(2.5, 0.15, 0.0, 0.0, (35, 0)), (2.5, 0.15, 0.0, 0.0, (-35, 15)), (2.5, 0.15, 0.0, 0.0, (0, 25)),
                   (2.5, 0.15, 0.0, 0.0, (35, 10)), (2.5, 0.15, 0.0, 0.2, (-35, 0)), (2.5, 0.15, 0.0, 0.2, (0, 0)),
                   (2.5, 0.15, 0.0, -0.2, (25, 20)), (2.5, 0.15, 0.0, -0.2, (-25, 5))],
    # shoved while standing sideways (4 N for 0.2 s makes it step; 6 N, or 4 N from the front, knocks it over), walking in between: dead reckoning
    # only knows the commands, so it cannot see the shoves
    "pushed": [(2.0, 0.0, 0.0, 0.0, None), ("push", 0.0, 4.0, 0.2), (2.0, 0.0, 0.0, 0.0, None),
               (4.0, 0.15, 0.0, 0.0, None), (2.0, 0.0, 0.0, 0.0, None), ("push", 0.0, -4.0, 0.2),
               (2.0, 0.0, 0.0, 0.0, None), (4.0, 0.15, 0.0, 0.0, None), (2.0, 0.0, 0.0, 0.0, None),
               ("push", 0.0, 4.0, 0.2), (2.0, 0.0, 0.0, 0.0, None)],
    # props beside the path, in view most of the time: not floor, must be rejected
    "props": [("spawn", "big_box", 0.5, 0.17), ("spawn", "cube", 0.8, -0.13), ("spawn", "big_box", 1.2, -0.2),
              ("spawn", "cube", 1.6, 0.14), ("spawn", "big_box", 2.0, 0.2), (14.0, 0.18, 0.0, 0.0, None)],
}


def textured_floor(sim: SimCore, seed=1):
    """Replace the checkerboard with a fine, non-repeating-looking texture (wood/carpet-like), 1 texture per metre.

    Must run before the first eye render: the renderer uploads textures when it is created.
    """
    m = sim.model
    tid = next(i for i in range(m.ntex) if m.tex(i).name == "groundplane")
    w, h, nc = m.tex_width[tid], m.tex_height[tid], m.tex_nchannel[tid]
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w))
    for octave, amp in ((4, 1.0), (16, 0.6), (64, 0.5), (150, 0.35)):
        spec = np.fft.fft2(rng.normal(size=(h, w)))
        fy, fx = np.meshgrid(np.fft.fftfreq(h) * h, np.fft.fftfreq(w) * w, indexing="ij")
        spec *= np.exp(-(fx ** 2 + fy ** 2) / (2 * octave ** 2))   # periodic, so it tiles without seams
        layer = np.real(np.fft.ifft2(spec))
        img += amp * layer / layer.std()
    img = (img - img.min()) / (img.max() - img.min())
    tone = np.array([150, 110, 75]) / 255.0          # a mid wood tone
    rgb = np.clip((0.45 + 0.9 * img[..., None]) * tone[None, None, :] * 255, 0, 255).astype(np.uint8)
    adr = m.tex_adr[tid]
    m.tex_data[adr:adr + w * h * nc] = rgb[..., :nc].ravel()
    mat = next(i for i in range(m.nmat) if m.mat_texid[i][1] == tid or m.mat_texid[i][0] == tid)
    m.mat_texrepeat[mat] = [1.0, 1.0]


def robot_joints(sim: SimCore):
    """qpos address and count of the robot's joints after the trunk's free joint (contiguous in the model)."""
    m = sim.model
    free = m.body_jntadr[sim.trunk]
    subtree = {b for b in range(m.nbody) if _under(m, b, sim.trunk)}
    joints = [j for j in range(m.njnt) if m.jnt_bodyid[j] in subtree and j != free]
    adrs = sorted(m.jnt_qposadr[j] for j in joints)
    start = m.jnt_qposadr[free] + 7
    if adrs != list(range(start, start + len(adrs))):
        raise RuntimeError("the robot's joints are not contiguous after its free joint")
    return start, len(adrs)


def _under(m, b, root):
    while b > 0:
        if b == root:
            return True
        b = m.body_parentid[b]
    return b == root


def run_route(name, route, floor, fps, width, height, yaw_drift_deg_min, seed, save_frames: Path | None):
    reg = PolicyRegistry(HERE / "policies_v15.json")
    sim = SimCore(reg, seed=seed, firm_floor=True)
    try:
        if floor == "textured":
            textured_floor(sim)
        odo = FloorOdometry(sim.model, width, height)
        q0, nq = robot_joints(sim)
        orient = sim.model.sensor_adr[sim.model.sensor("orientation").id]
        for _ in range(50):                      # settle standing
            with sim.lock:
                sim.step()
        x0, y0, yaw0 = sim.robot_xy_yaw()
        c0, s0 = math.cos(yaw0), math.sin(yaw0)
        odo.reset(x0, y0)
        dr = np.array([x0, y0])
        every = max(1, round(1.0 / (fps * CONTROL_DT)))
        rows, t, k, lost, path, cpu_ms = [], 0.0, 0, 0, 0.0, []
        last_gt = np.array([x0, y0])

        def imu_quat():
            q = sim.data.sensordata[orient:orient + 4].copy()
            if yaw_drift_deg_min:                # the robot's IMU heading drifts (game rotation vector)
                a = math.radians(yaw_drift_deg_min) * t / 60.0 / 2
                q = np.array([math.cos(a) * q[0] - math.sin(a) * q[3], math.cos(a) * q[1] - math.sin(a) * q[2],
                              math.cos(a) * q[2] + math.sin(a) * q[1], math.cos(a) * q[3] + math.sin(a) * q[0]])
            return q

        def tick():
            nonlocal t, k, dr, lost, path, last_gt
            with sim.lock:
                sim.step()
            t += CONTROL_DT
            q = imu_quat()
            yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
            v = sim.cmd[:2] * DR_GAIN
            dr = dr + np.array([math.cos(yaw) * v[0] - math.sin(yaw) * v[1],
                                math.sin(yaw) * v[0] + math.cos(yaw) * v[1]]) * CONTROL_DT
            gt = np.array(sim.robot_xy_yaw()[:2])
            path += float(np.linalg.norm(gt - last_gt))
            last_gt = gt
            k += 1
            if k % every == 0:
                with sim.lock:
                    joints = sim.data.qpos[q0:q0 + nq].copy()
                f = sim.eye_rgbd(width, height)
                gray = cv2.cvtColor(f["rgb"], cv2.COLOR_RGB2GRAY)
                t_cpu = time.perf_counter()
                est = odo.update(gray, joints, q)
                cpu_ms.append(1000 * (time.perf_counter() - t_cpu))
                lost += est["status"] == "lost"
                if save_frames is not None and len(rows) % 20 == 0:
                    cv2.imwrite(str(save_frames / f"{name}_{floor}_{len(rows):04d}.png"), cv2.cvtColor(f["rgb"], cv2.COLOR_RGB2BGR))
                rows.append({"t": round(t, 3), "gt": gt.tolist(), "vo": [est["x"], est["y"]], "dr": dr.tolist(),
                             "status": est["status"], "inliers": est["inliers"], "h": est["camera_height_m"],
                             "h_true": float(f["cam_pos"][2])})
            if sim.fallen:
                raise RuntimeError(f"{name}: the robot fell at t={t:.1f}s")

        for seg in route:
            if seg[0] == "spawn":
                _, kind, rx, ry = seg
                sim.spawn(kind, x0 + c0 * rx - s0 * ry, y0 + s0 * rx + c0 * ry)
                continue
            if seg[0] == "push":
                _, fx, fy, secs = seg
                sim.push(fx, fy, duration=secs, frame="robot")
                continue
            if seg[0] == "walk_to":
                _, rx, ry = seg
                sim.walk_to(x0 + c0 * rx - s0 * ry, y0 + s0 * rx + c0 * ry, speed=0.18)
                t_end = t + 30.0
                while sim.behavior is not None and t < t_end:
                    tick()
            else:
                secs, vx, vy, wz, head = seg
                if head is not None:
                    sim.look(head[0], head[1], seconds=1e6)
                sim.set_command(vx, vy, wz, duration=secs)
                t_end = t + secs
                while t < t_end:
                    tick()
        sim.set_command(0, 0, 0)
        for _ in range(int(1.0 / CONTROL_DT)):   # stop and settle
            tick()
    finally:
        sim.close()
    gt = np.array([r["gt"] for r in rows])
    out = {"route": name, "floor": floor, "frames": len(rows), "lost_frames": lost, "path_m": round(path, 3),
           "camera_height_err_mm": round(1000 * float(np.mean(np.abs([r["h"] - r["h_true"] for r in rows]))), 1),
           "ms_per_frame": round(float(np.median(cpu_ms)), 2)}
    for key in ("vo", "dr"):
        e = np.linalg.norm(np.array([r[key] for r in rows]) - gt, axis=1)
        out[key] = {"final_m": round(float(e[-1]), 3), "final_pct": round(100 * float(e[-1]) / max(path, 1e-6), 1),
                    "max_m": round(float(e.max()), 3)}
    return out, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", default=",".join(ROUTES))
    ap.add_argument("--floor", choices=("checker", "textured"), default="textured")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--yaw-drift-deg-min", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="folder for per-route traces (JSON) and a few frames")
    args = ap.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for name in args.routes.split(","):
        t0 = time.time()
        res, rows = run_route(name, ROUTES[name], args.floor, args.fps, args.width, args.height,
                              args.yaw_drift_deg_min, args.seed, args.out)
        res["wall_s"] = round(time.time() - t0, 1)
        results.append(res)
        print(json.dumps(res), flush=True)
        if args.out:
            (args.out / f"{name}_{args.floor}.json").write_text(json.dumps({"result": res, "rows": rows}))
    print(f"{'route':12s} {'path':>6s}  {'floor VO final':>16s}  {'dead reckoning final':>22s}  lost      ms/frame")
    for r in results:
        print(f"{r['route']:12s} {r['path_m']:5.2f}m  {r['vo']['final_m']:6.3f} m {r['vo']['final_pct']:5.1f}%  "
              f"{r['dr']['final_m']:9.3f} m {r['dr']['final_pct']:7.1f}%    {r['lost_frames']}/{r['frames']}   {r['ms_per_frame']:.1f}")


if __name__ == "__main__":
    main()
