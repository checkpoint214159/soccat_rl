#!/usr/bin/env python3
"""PROTOTYPE: evaluate SoCCat v1.5 sit and get-up policies (exported ONNX) in their training tasks.

    uv run scripts/soccat_skills_eval.py sit   <policy.onnx> --pose crouch_sit|rump_sit --out DIR [--video]
    uv run scripts/soccat_skills_eval.py getup <policy.onnx> --out DIR [--video]

sit:   every env spawns standing; stand 2 s, SIT command 2-10 s, STAND command 10-17 s.
       sat %    = trunk within 12 mm of the sit height and 10 deg of the sit pitch over 8-10 s
       stood %  = trunk within 12 mm of the stand height and tilt < 20 deg over 15-17 s
       plus time to reach each pose, fell % (tilt > 60 deg), peak vertical speed and hold stillness.
getup: one pass per start (face down, face up flat, face up rolled 45-90 deg toward a side, crouch sit),
       zero command for --seconds. up % = upright (tilt < 30 deg, z > 0.8 x stand height) for the
       whole last second; never rose % = tilt never below 45 deg; t50/t90 = time the trunk last became upright, over the envs that are up.
Training physics and final-stage domain randomisation (as scripts/eval_policy.py); pushes off.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_policy as ep  # noqa: E402

SIT_TASK = {"crouch_sit": "Mjlab-SitStand-Flat-SoCCat-V15-Crouch", "rump_sit": "Mjlab-SitStand-Flat-SoCCat-V15-Rump"}
FIRM = False   # --firm: firm floor and body contacts instead of the default soft ones
GETUP_TASK = "Mjlab-StandUp-Flat-SoCCat-V15"
GETUP_STARTS = {  # set_ground_state params per start
    "face_down": dict(face_down_prob=1.0, face_up_prob=0.0, sitting_prob=0.0, standing_prob=0.0, face_up_roll_max=0.0),
    "face_up": dict(face_down_prob=0.0, face_up_prob=1.0, sitting_prob=0.0, standing_prob=0.0, face_up_roll_max=0.0),
    "face_up_rolled": dict(face_down_prob=0.0, face_up_prob=1.0, sitting_prob=0.0, standing_prob=0.0,
                           face_up_roll_max=math.radians(90)),
    "crouch_sit": dict(face_down_prob=0.0, face_up_prob=0.0, sitting_prob=1.0, standing_prob=0.0),
    # robot.yaml's rump sit at its settled pitch is not expressible here (tilt 0): it spawns upright 3-8 mm above the
    # rump height with the legs out and tips back onto the shell within ~0.5 s.
    "rump_sit": dict(face_down_prob=0.0, face_up_prob=0.0, sitting_prob=1.0, standing_prob=0.0, sitting_tilt_max=0.0,
                     sitting_z_min=0.064, sitting_z_max=0.069,
                     sitting_joint_overrides=dict(enumerate((0.0, 0.0, -1.5051, -0.0049, 0.8021,
                                                             0.0, 0.0, 1.5051, 0.0049, -0.8021)))),
}


def build(task, n, device, seed, dr, render=False):
    """eval_policy.build_env, minus everything that would re-randomise the spawn mix mid-test."""
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    orig = load_env_cfg

    def patched(t, *a, **k):
        cfg = orig(t, *a, **k)
        for name in [c for c, term in cfg.curriculum.items()
                     if (getattr(term, "params", None) or {}).get("event_name") == "set_ground_state"]:
            cfg.curriculum.pop(name)
        for name in [e for e in cfg.events if any(s in e for s in ("seated", "tip", "jerk", "push"))]:
            cfg.events.pop(name)
        # Contact buffer is pooled over envs (nconmax x num_envs). Training mixes standing and lying envs; here
        # every env may lie at once (~65 contacts each), which would overflow the pool and drop contacts.
        cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 128)
        if FIRM:
            from mjlab_microduck.tasks.soccat_rise_env_cfg import firm_contacts
            firm_contacts(cfg)
        return cfg
    import mjlab.tasks.registry as reg
    reg.load_env_cfg = patched
    try:
        env = ep.build_env(task, n, device, seed, dr, render=render)
    finally:
        reg.load_env_cfg = orig
    return env


def set_spawn(env, **params):
    env.event_manager.get_term_cfg("set_ground_state").params.update(params)


def rollout(rig, policy, sit_at, T, on_step=None, frames=None, every=2):
    """sit_at(t): the sit flag of every env at time t. The twist stays 0."""
    env, torch = rig.env, rig.torch
    zero = torch.zeros(rig.N, 3, device=rig.dev)
    obs, _ = env.reset()
    rig.set_commands(zero, sit=sit_at(0.0))
    obs = rig.refresh_obs()
    for step in range(T):
        obs, *_ = env.step(policy(obs["actor"]))
        rig.set_commands(zero, sit=sit_at((step + 1) * rig.dt))
        if on_step is not None:
            on_step(step, rig.state())
        if frames is not None and step % every == 0:
            frames.append(np.asarray(env.render()))


def save_video(frames, path, dt, every):
    import imageio.v3 as iio
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, np.stack(frames), fps=round(1.0 / (every * dt)), codec="libx264")


def eval_sit(args, policy):
    import torch
    from mjlab_microduck.robot.soccat_v15_constants import SOCCAT_V15_POSE_PITCH, SOCCAT_V15_POSE_Z
    sit_z, stand_z = SOCCAT_V15_POSE_Z[args.pose], SOCCAT_V15_POSE_Z["stand"]
    sit_p = math.degrees(SOCCAT_V15_POSE_PITCH[args.pose])
    t_sit, t_stand, t_end = 2.0, 10.0, 17.0
    task = SIT_TASK[args.pose]

    def cmd_fn(n, dev):
        return lambda t: torch.full((n,), float(t_sit <= t < t_stand), device=dev)

    rig = ep.Rig(build(task, args.envs, args.device, args.seed, args.dr), {})
    set_spawn(rig.env, face_down_prob=0.0, face_up_prob=0.0, sitting_prob=0.0, standing_prob=1.0)
    N, dt, dev = rig.N, rig.dt, rig.dev
    T = int(t_end / dt)
    z = torch.zeros(T, N, device=dev)
    pitch, tilt, vz, speed = (torch.zeros(T, N, device=dev) for _ in range(4))

    def on_step(step, s):
        z[step], pitch[step], tilt[step] = s["z"], s["pitch"], s["tilt"]
        vz[step] = rig.robot.data.root_link_lin_vel_w[:, 2]
        speed[step] = rig.robot.data.root_link_lin_vel_w.norm(dim=-1)

    rollout(rig, policy, cmd_fn(N, dev), T, on_step)
    t = (torch.arange(T, device=dev) + 1) * dt
    win = lambda a, b: (t >= a) & (t < b)  # noqa: E731
    fell = (tilt > 60).any(0)
    at_sit = ((z - sit_z).abs() < 0.012) & ((pitch - sit_p).abs() < 10)
    at_stand = ((z - stand_z).abs() < 0.012) & (tilt < 20)
    sat = at_sit[win(8, 10)].all(0)
    stood = at_stand[win(15, 17)].all(0)

    def first_time(mask, start):
        m = mask & (t >= start)[:, None]
        idx = torch.where(m.any(0), m.float().argmax(0), torch.full((N,), -1, device=dev))
        return torch.where(idx >= 0, t[idx.clamp(min=0)] - start, torch.full((N,), float("nan"), device=dev))

    t_down, t_up = first_time(at_sit, t_sit), first_time(at_stand, t_stand)
    med = lambda x: float(np.nanmedian(x.cpu().numpy())) if (~torch.isnan(x)).any() else float("nan")  # noqa: E731
    res = dict(task=task, n=N, sat_pct=sat.float().mean().item() * 100, stood_again_pct=stood.float().mean().item() * 100,
               both_pct=(sat & stood).float().mean().item() * 100, fell_pct=fell.float().mean().item() * 100,
               t_sit_p50_s=med(t_down), t_stand_p50_s=med(t_up),
               sit_z_mm=float(z[win(8, 10)].mean() * 1000), sit_pitch_deg=float(pitch[win(8, 10)].mean()),
               stand_z_mm=float(z[win(15, 17)].mean() * 1000), stand_tilt_deg=float(tilt[win(15, 17)].mean()),
               peak_vz_down_p50=float(vz[win(t_sit, t_stand)].min(0).values.median()),
               peak_vz_up_p50=float(vz[win(t_stand, t_end)].max(0).values.median()),
               hold_speed_sit_mm_s=float(speed[win(8, 10)].mean() * 1000),
               targets=dict(sit_z_mm=sit_z * 1000, sit_pitch_deg=sit_p, stand_z_mm=stand_z * 1000))
    rig.env.close()
    if args.video:
        vr = ep.Rig(build(task, 1, args.device, args.seed, args.dr, render=True), {})
        set_spawn(vr.env, face_down_prob=0.0, face_up_prob=0.0, sitting_prob=0.0, standing_prob=1.0)
        frames = []
        rollout(vr, policy, cmd_fn(1, dev), T, frames=frames, every=2)
        save_video(frames, Path(args.out) / f"{Path(args.policy).stem}-sit.mp4", vr.dt, 2)
        vr.env.close()
    return res


def eval_getup(args, policy):
    import torch
    from mjlab_microduck.robot.soccat_v15_constants import SOCCAT_V15_POSE_Z
    stand_z = SOCCAT_V15_POSE_Z["stand"]
    rig = ep.Rig(build(GETUP_TASK, args.envs, args.device, args.seed, args.dr), {})
    N, dt, dev = rig.N, rig.dt, rig.dev
    T = int(args.seconds / dt)
    zero = lambda t: torch.zeros(N, device=dev)  # noqa: E731
    res = {}
    for name, params in GETUP_STARTS.items():
        set_spawn(rig.env, **params)
        torch.manual_seed(args.seed)
        up_since = torch.zeros(N, device=dev)
        up_now = torch.zeros(N, dtype=torch.bool, device=dev)
        min_tilt = torch.full((N,), 180.0, device=dev)

        def on_step(step, s):
            up = (s["tilt"] < 30) & (s["z"] > 0.8 * stand_z)
            up_since.copy_(torch.where(up, up_since, torch.full_like(up_since, (step + 1) * dt)))
            up_now.copy_(up)
            min_tilt.copy_(torch.minimum(min_tilt, s["tilt"]))

        rollout(rig, policy, zero, T, on_step)
        ok = up_now & (up_since <= args.seconds - 1.0)
        tt = up_since[ok]
        res[name] = dict(n=N, up_pct=ok.float().mean().item() * 100,
                         t_up_p50_s=tt.median().item() if ok.any() else float("nan"),
                         t_up_p90_s=tt.quantile(0.9).item() if ok.any() else float("nan"),
                         never_rose_pct=(min_tilt > 45).float().mean().item() * 100,
                         end_tilt_p50=float(rig.state()["tilt"].median()))
    rig.env.close()
    if args.video:
        vr = ep.Rig(build(GETUP_TASK, 1, args.device, args.seed, args.dr, render=True), {})
        z1 = lambda t: torch.zeros(1, device=dev)  # noqa: E731
        for name, params in GETUP_STARTS.items():
            set_spawn(vr.env, **params)
            frames = []
            rollout(vr, policy, z1, T, frames=frames, every=2)
            save_video(frames, Path(args.out) / f"{Path(args.policy).stem}-getup{'-firm' if FIRM else ''}-{name}.mp4", vr.dt, 2)
        vr.env.close()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("skill", choices=["sit", "getup"])
    ap.add_argument("policy")
    ap.add_argument("--pose", default="crouch_sit", choices=list(SIT_TASK))
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dr", default="train", choices=["train", "nominal"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--firm", action="store_true", help="firm contacts (soft ones let limbs push into the floor)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    global FIRM
    FIRM = args.firm
    import mjlab_microduck.tasks  # noqa: F401  (register tasks before the robot constants: import order matters)
    import torch
    args.device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    policy = ep.OnnxPolicy(Path(args.policy), args.device)
    torch.manual_seed(args.seed)
    res = eval_sit(args, policy) if args.skill == "sit" else eval_getup(args, policy)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{Path(args.policy).stem}-{args.skill}" + ("-firm" if FIRM else "")
    (out / f"{tag}.json").write_text(json.dumps(res, indent=1))
    print(f"== {tag}")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
