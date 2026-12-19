#!/usr/bin/env python3
"""PROTOTYPE: can SoCCat v1.5 physically get up? Open-loop motion search (no policy, no observations).

Searches joint-target sequences (knots 0.4 s apart, linear in between) with the cross-entropy method on batched
envs of the get-up task: BAM servos at the training P gain, training collision model, nominal physics. Each
rollout: settle 0.5 s at the home targets -> searched knots -> 0.5 s ramp to the stand pose -> hold it 1.5 s.
Success = upright (tilt < 25 deg, trunk above 0.9 x stand height) for the whole last second, i.e. standing on the
stand pose's own passive stability. A hit proves feasibility in this model; no hit does NOT prove impossibility.

One island of --pop envs per entry of ISLANDS; a stalled island restarts. Best per start -> OUT/best-<start>.npz.
    uv run scripts/soccat_getup_search.py --out DIR [--pop 1024] [--minutes 150] [--video]

--goal crouch: end in the crouch_sit pose (legs; arms/head home) instead of STAND, success = tilt < 25 deg and
trunk within 15% of the crouch height for the last second. The crouch-sit policy stands up from there (99% in
eval), so lying -> crouch + that policy is a get-up. --init DIR starts each island's mean from DIR/best-<start>.npz
(padded / cut to --knots). --islands "face_down:sym,rump_sit:asym,..." replaces ISLANDS.
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_policy as ep  # noqa: E402
import soccat_skills_eval as se  # noqa: E402

# (start, left/right symmetric motion)
ISLANDS = [("face_down", True), ("face_down", True), ("face_down", False), ("face_up", True), ("face_up", False),
           ("side", False), ("rump_sit", True), ("rump_sit", False)]
K, KNOT_S, SETTLE_S, RAMP_S, HOLD_S = 10, 0.4, 0.5, 0.5, 1.5
LEG_L, LEG_R, NECK, HEAD = list(range(5)), list(range(5, 10)), 10, 11


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--pop", type=int, default=1024)
    ap.add_argument("--minutes", type=float, default=150); ap.add_argument("--iters", type=int, default=10**6)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--goal", choices=("stand", "crouch"), default="stand")
    ap.add_argument("--knots", type=int, default=10)
    ap.add_argument("--islands", default=None, help='e.g. "face_down:sym,rump_sit:asym"')
    ap.add_argument("--init", default=None, help="dir with best-<start>.npz to start the island means from")
    a = ap.parse_args()
    global K, ISLANDS
    K = a.knots
    if a.islands:
        ISLANDS = [(x.split(":")[0], x.split(":")[1] == "sym") for x in a.islands.split(",")]
    import mjlab_microduck.tasks  # noqa: F401
    import torch
    from mjlab_microduck.robot.soccat_v15_constants import SOCCAT_V15_POSES, SOCCAT_V15_POSE_Z
    from mjlab_microduck.tasks.mdp import _servo_joint_ids
    torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev, I, P = a.device, len(ISLANDS), a.pop
    stand_z = SOCCAT_V15_POSE_Z["stand"]
    goal_z = SOCCAT_V15_POSE_Z["crouch_sit" if a.goal == "crouch" else "stand"]

    def make_rig(n, render=False):
        rig = ep.Rig(se.build(se.GETUP_TASK, n, dev, a.seed, "nominal", render=render), {})
        rig.sj = _servo_joint_ids(rig.env, rig.robot)
        return rig

    rig = make_rig(I * P)
    dt = rig.dt
    home = rig.robot.data.default_joint_pos[0, rig.sj].clone()
    lim = rig.robot.data.joint_pos_limits[0, rig.sj].clone()
    names = [rig.robot.joint_names[j] for j in rig.sj]
    assert names[0] == "left_hip_yaw" and names[9] == "right_ankle" and names[10] == "neck_yaw" and len(names) == 16, names
    mid, half = lim.mean(1), (lim[:, 1] - lim[:, 0]) / 2
    goal = home.clone()
    if a.goal == "crouch":
        goal[:10] = torch.tensor(SOCCAT_V15_POSES["crouch_sit"], device=dev)
    n_settle, n_mot, n_ramp = (round(x / dt) for x in (SETTLE_S, K * KNOT_S, RAMP_S))
    T = n_settle + n_mot + n_ramp + round(HOLD_S / dt)

    def quat(roll, pitch):
        cr, sr, cp, sp = (f(x * 0.5) for x in (roll, pitch) for f in (torch.cos, torch.sin))
        return torch.stack([cr * cp, sr * cp, cr * sp, -sr * sp], -1)  # Ry(pitch) Rx(roll)

    def symmetrise(x):  # right leg mirrors left (opposite signs), arms equal, neck centred
        x = x.clone()
        x[..., LEG_R] = -x[..., LEG_L]; x[..., NECK] = 0.0; x[..., 14:16] = x[..., 12:14]
        return x

    def rollout(rig, starts, knots, noise=0.0, record=False, frames=None):
        """starts: list of start names per env; knots (N, K, 16) joint targets."""
        env, N = rig.env, rig.N
        env.reset()
        roll, pitch = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
        z, q = torch.full((N,), 0.09, device=dev), home.repeat(N, 1)
        for s in set(starts):
            m = torch.tensor([x == s for x in starts], device=dev)
            if s == "face_down": pitch[m] = math.pi / 2
            elif s == "face_up": pitch[m] = -math.pi / 2
            elif s == "side": roll[m] = math.pi / 2
            elif s == "rump_sit":
                pitch[m], z[m] = -0.40, SOCCAT_V15_POSE_Z["rump_sit"] + 0.004
                q[m, :10] = torch.tensor(SOCCAT_V15_POSES["rump_sit"], device=dev)
        q0 = q.clone()
        if noise:
            roll += noise * torch.randn_like(roll); pitch += noise * torch.randn_like(pitch)
            q += noise * torch.randn_like(q)
        q = torch.maximum(torch.minimum(q, lim[:, 1]), lim[:, 0])
        d, origin = env.sim.data, env.scene.env_origins
        d.qpos[:, :3] = origin; d.qpos[:, 2] += z; d.qpos[:, 3:7] = quat(roll, pitch)
        d.qpos[:, [7 + j for j in rig.sj]] = q; d.qvel[:] = 0.0
        rig.set_commands(torch.zeros(N, 3, device=dev)); rig.refresh_obs()
        path = torch.cat([q0[:, None], knots, goal.repeat(N, 1)[:, None]], 1)
        cmax = torch.full((N,), -1.0, device=dev); hmax = torch.zeros(N, device=dev); hold = torch.zeros(N, device=dev)
        ok = torch.ones(N, dtype=torch.bool, device=dev); bad = torch.zeros_like(ok); n_hold = 0; tq = torch.zeros(N, device=dev)
        rec = []
        for t in range(T):
            if t < n_settle: tgt = path[:, 0]
            elif t < n_settle + n_mot:
                u = (t - n_settle) / (KNOT_S / dt); k = int(u); tgt = path[:, k] + (u - k) * (path[:, k + 1] - path[:, k])
            else:
                u = min(1.0, (t - n_settle - n_mot) / n_ramp); tgt = path[:, K] + u * (path[:, K + 1] - path[:, K])
            env.step(tgt - home)
            s = rig.state(); c = torch.cos(torch.deg2rad(s["tilt"])); h = (s["z"] / goal_z).clamp(0, 1.05)
            bad |= ~torch.isfinite(c + h) | (s["z"] > 0.30)
            c, h = torch.nan_to_num(c, nan=-1.0), torch.nan_to_num(h)
            if t >= n_settle:
                cmax = torch.maximum(cmax, c); hmax = torch.maximum(hmax, c.clamp(min=0) * h)
                tq = torch.maximum(tq, torch.nan_to_num(rig.robot.data.qfrc_actuator.abs().amax(-1)))
            if t >= T - round(1.0 / dt):
                hold += c.clamp(min=0) * h; n_hold += 1
                ok &= (c > math.cos(math.radians(25))) & (h > (0.85 if a.goal == "crouch" else 0.9)) & (s["z"] < 1.15 * goal_z if a.goal == "crouch" else True)
            if record: rec.append(torch.cat([d.qpos[:1].clone(), tgt[:1]], -1).cpu().numpy())
            if frames is not None and t % 2 == 0: frames.append(np.asarray(env.render()))
        ok &= ~bad
        rough = (path[:, 1:] - path[:, :-1]).abs().mean((1, 2))
        score = cmax + hmax + 3 * hold / n_hold + 5 * ok - 0.2 * rough
        return dict(score=torch.where(bad, torch.full_like(score, -10.0), score), ok=ok, cmax=cmax, hmax=hmax, torque=tq,
                    rec=np.concatenate(rec) if record else None)

    mean = torch.empty(I, K, 16, device=dev); std = torch.empty_like(mean)
    best_isl, stall, restarts = [-9.0] * I, [0] * I, [0] * I
    best = {s: dict(score=-9.0) for s, _ in ISLANDS}

    init = {}
    if a.init:
        for st_name, _ in ISLANDS:
            f = Path(a.init) / f"best-{st_name}.npz"
            if f.is_file() and st_name not in init:
                kn = np.load(f)["knots"]
                kn = np.concatenate([kn, np.repeat(kn[-1:], max(0, K - len(kn)), 0)])[:K]
                init[st_name] = torch.as_tensor(kn, dtype=torch.float32, device=dev)
        print(f"[search] init from {a.init}: {sorted(init)}", flush=True)

    def restart(i, first=False):
        s0 = ISLANDS[i][0]
        if first and s0 in init:   # warm start: the previous best, narrower spread
            mean[i] = init[s0]; std[i] = 0.25 * half
        else:
            mean[i] = home; std[i] = 0.6 * half
        best_isl[i] = -9.0; stall[i] = 0
    for i in range(I): restart(i, first=True)
    starts = [s for s, _ in ISLANDS for _ in range(P)]
    t0 = time.time(); it = 0
    while it < a.iters and time.time() - t0 < a.minutes * 60:
        e = torch.randn(I, P, K, 16, device=dev)
        for k in range(1, K): e[:, :, k] = 0.6 * e[:, :, k - 1] + 0.8 * e[:, :, k]   # smooth in time, unit variance
        x = mean[:, None] + std[:, None] * e
        x[:, 0] = mean
        x = torch.maximum(torch.minimum(x, (mid + half)), (mid - half))
        for i, (_, sym) in enumerate(ISLANDS):
            if sym: x[i] = symmetrise(x[i])
        r = rollout(rig, starts, x.reshape(I * P, K, 16))
        sc = r["score"].view(I, P); line = []
        for i, (s, sym) in enumerate(ISLANDS):
            v, idx = sc[i].topk(max(4, P // 16))
            el = x[i, idx]
            mean[i] = 0.2 * mean[i] + 0.8 * el.mean(0); std[i] = (0.2 * std[i] + 0.8 * el.std(0)).clamp(min=0.04)
            j = i * P + int(idx[0]); n_ok = int(r["ok"].view(I, P)[i].sum())
            if float(v[0]) > best[s]["score"]:
                best[s] = dict(score=float(v[0]), ok=bool(r["ok"][j]), sym=sym, min_tilt=math.degrees(math.acos(min(1, float(r["cmax"][j])))),
                               peak_torque=float(r["torque"][j]), iter=it, knots=x[i, idx[0]].cpu().numpy())
            if float(v[0]) > best_isl[i] + 0.02: best_isl[i] = float(v[0]); stall[i] = 0
            else: stall[i] += 1
            line.append(f"{s}{'/sym' if sym else ''} {float(v[0]):.2f} ok {n_ok}/{P}")
            if stall[i] >= 20 and n_ok < P // 20: restart(i); restarts[i] += 1
        print(f"[search] it {it} {time.time() - t0:.0f}s | " + " | ".join(line), flush=True)
        it += 1
        if it % 10 == 0:
            for s, b in best.items():
                if "knots" in b:
                    np.savez(out / f"best-{s}.npz", **b, joints=names, home=home.cpu().numpy(), goal=a.goal,
                             goal_pose=goal.cpu().numpy())

    # Replay each start's best motion with spawn noise (3 deg per axis / joint) and per-env battery voltage.
    res = dict(iters=it, rollouts=it * I * P, restarts=restarts, starts={})
    order = list(best)
    per = rig.N // len(order)
    st = [s for s in order for _ in range(per)]; st += [order[-1]] * (rig.N - len(st))
    kn = torch.stack([torch.as_tensor(best[s]["knots"], device=dev) for s in order])
    ids = torch.tensor([order.index(s) for s in st], device=dev)
    r0, r1 = rollout(rig, st, kn[ids]), rollout(rig, st, kn[ids], noise=0.05)
    for i, s in enumerate(order):
        m = ids == i; b = best[s]
        res["starts"][s] = {k: b[k] for k in ("score", "ok", "sym", "min_tilt", "peak_torque", "iter")} | dict(goal=a.goal,
            replay_ok_pct=float(r0["ok"][m].float().mean() * 100), noisy_ok_pct=float(r1["ok"][m].float().mean() * 100))
        np.savez(out / f"best-{s}.npz", **b, joints=names, home=home.cpu().numpy(), goal=a.goal, goal_pose=goal.cpu().numpy())
    (out / "search.json").write_text(json.dumps(res, indent=1)); print("== search\n" + json.dumps(res, indent=1), flush=True)
    rig.env.close()
    if a.video:
        vr = make_rig(1, render=True)
        for i, s in enumerate(order):
            fr = []; r = rollout(vr, [s], kn[i:i + 1], record=True, frames=fr)
            np.savez(out / f"traj-{s}.npz", qpos_target=r["rec"], dt=dt, joints=names)
            se.save_video(fr, out / f"search-{s}.mp4", dt, 2); print(f"video {s}: ok {bool(r['ok'][0])}", flush=True)
        vr.env.close()


if __name__ == "__main__":
    main()
