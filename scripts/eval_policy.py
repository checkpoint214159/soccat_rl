#!/usr/bin/env python3
"""Headless evaluation of exported ONNX policies: numbers instead of eyeballing videos.

Runs each policy through a scenario suite (scripts/eval_scenarios/*.yaml) on batched mjlab envs,
with the training physics (BAM servos, command delay) and, by default, the training domain
randomisation at its final curriculum stage. Every group of envs holds one fixed command.

    # evaluate two policies, write results/ (results.json, results.md, results.csv, report.html, videos/)
    uv run scripts/eval_policy.py run ours.onnx theirs.onnx --out results/
    uv run scripts/eval_policy.py run pack:microduck-baseline/velstand.onnx hf://user/repo/policy.onnx

    # quick CPU smoke (few envs, short scenarios)
    uv run scripts/eval_policy.py run ours.onnx --device cpu --quick --out /tmp/eval

    # merge result files from separate jobs into one report
    uv run scripts/eval_policy.py report results_a/results.json results_b/results.json --out merged/

Policy specs: a path, `pack:<name>/<file>` (a pack fetched by the umbrella repo's
tools/fetch_pack.py into ../policies/.cache), or `hf://<repo_id>/<file>`.

Batteries (select with --only): tracking, drift, stand, push, rise, video. Metrics, per group:
  tracking  achieved vx/vy/wz, xy speed RMSE, yaw-rate error, falls, falls/min, survival time,
            mechanical power, cost of transport, swing-foot clearance, foot slip, action rate
  drift     sideways drift (m) and heading change (deg) on a long straight-ahead command
  stand     trunk roll/pitch/height response to body-pose commands, idle power, falls
  push      falls and recovery after a horizontal shove while walking (in the contact task:
            the walk model has feet-only collisions, so a fallen robot could never push off the ground)
  rise      get-up success, time to stand, from face-down / face-up / side spawns (contact task)
  video     one rendered rollout following a command schedule (MP4)

`--dr nominal` turns off the randomisation events (mass, CoM, friction, encoder bias, ...);
the BAM actuator still samples battery voltage per env.
Policies trained with MICRODUCK_PLASTIC_GEARS=1 must be evaluated with it set too.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import html
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUITE = ROOT / "scripts" / "eval_scenarios" / "microduck.yaml"
ALL_BATTERIES = ("tracking", "drift", "stand", "push", "rise", "video")
MAIN_BATTERIES = ("tracking", "drift", "stand")   # run in the suite's task env
CONTACT_BATTERIES = ("push", "rise")              # run in contact_task (body collisions)

# Events that randomise the world. Removed under --dr nominal; everything else (resets,
# expand_bam_friction_fields, which BAM needs) is kept.
DR_EVENT_PATTERN = re.compile(r"^(randomize_.*|foot_friction|encoder_bias|base_com)$")
# Disturbances and curricula that would break a controlled test.
DISTURBANCE_EVENTS = ("push_robot", "topple_push")
CURRICULUM_DROP = re.compile(r"(push|prone|fell_over|terrain)")


# --------------------------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------------------------

def resolve_policy(spec: str, pack_dir: Path) -> Path:
    if spec.startswith("pack:"):
        p = pack_dir / spec[len("pack:"):]
        if not p.exists():
            sys.exit(f"{p} not found: fetch the pack first (uv run tools/fetch_pack.py <name> in the umbrella repo)")
        return p
    if spec.startswith("hf://"):
        from huggingface_hub import hf_hub_download
        parts = spec[len("hf://"):].split("/")  # hf://<owner>/<repo>/<path/to/file.onnx>
        if len(parts) < 3:
            sys.exit(f"expected hf://<owner>/<repo>/<file>, got {spec}")
        return Path(hf_hub_download(repo_id="/".join(parts[:2]), filename="/".join(parts[2:])))
    p = Path(spec)
    if not p.exists():
        sys.exit(f"policy not found: {spec}")
    return p


def onnx_provenance(path: Path) -> dict:
    import onnx
    m = onnx.load(str(path))
    meta = {p.key: p.value for p in m.metadata_props}
    ins = [[d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim] for i in m.graph.input]
    outs = [[d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim] for o in m.graph.output]
    return {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "inputs": ins, "outputs": outs, "metadata": meta}


class OnnxPolicy:
    """Batched torch replica of an exported actor (normalizer Sub/Div + Gemm/Elu MLP).

    Checked against onnxruntime on random inputs at load time, so the numbers measure exactly
    the file that ships. Graphs with other ops fall back to onnxruntime, one row at a time.
    """

    SUPPORTED = {"Sub", "Div", "Gemm", "Elu", "MatMul", "Add", "Identity"}

    def __init__(self, path: Path, device: str):
        import onnx
        import onnxruntime as ort
        import torch
        from onnx import numpy_helper

        self.torch, self.device = torch, device
        g = onnx.load(str(path)).graph
        init = {i.name: torch.as_tensor(numpy_helper.to_array(i).copy(), device=device) for i in g.initializer}
        self.ops = []
        self.replica = all(n.op_type in self.SUPPORTED for n in g.node)
        for n in g.node:
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
            self.ops.append((n.op_type, [init.get(i) for i in n.input], attrs))
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.obs_dim = int(self.sess.get_inputs()[0].shape[-1])
        self.max_diff = None
        if self.replica:
            x = np.random.default_rng(0).normal(size=(64, self.obs_dim)).astype(np.float32)
            ref = np.concatenate([self.sess.run(None, {self.in_name: r[None]})[0] for r in x])
            got = self(torch.as_tensor(x, device=device)).cpu().numpy()
            self.max_diff = float(np.abs(ref - got).max())
            if self.max_diff > 1e-4:
                print(f"[eval] torch replica differs from onnxruntime by {self.max_diff:.2e}; using onnxruntime")
                self.replica = False

    def __call__(self, obs):
        torch = self.torch
        if not self.replica:
            x = obs.detach().cpu().numpy().astype(np.float32)
            y = np.concatenate([self.sess.run(None, {self.in_name: r[None]})[0] for r in x])
            return torch.as_tensor(y, device=obs.device)
        with torch.no_grad():
            x = obs
            for op, ins, at in self.ops:
                if op == "Sub":
                    x = x - ins[1]
                elif op == "Div":
                    x = x / ins[1]
                elif op == "Gemm":
                    w = ins[1].T if at.get("transB", 0) else ins[1]
                    x = x @ w + (ins[2] if len(ins) > 2 and ins[2] is not None else 0)
                elif op == "MatMul":
                    x = x @ ins[1]
                elif op == "Add":
                    x = x + ins[1]
                elif op == "Elu":
                    x = torch.nn.functional.elu(x, alpha=at.get("alpha", 1.0))
            return x


# --------------------------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------------------------

def build_env(task: str, num_envs: int, device: str, seed: int, dr: str, render: bool = False):
    import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(task)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    cfg.episode_length_s = 1e5
    cfg.terminations.clear()  # falls are measured, not reset
    for k in DISTURBANCE_EVENTS:
        cfg.events.pop(k, None)
    if dr == "nominal":
        for k in [k for k in cfg.events if DR_EVENT_PATTERN.match(k)]:
            cfg.events.pop(k)
    for k in [k for k in cfg.curriculum if CURRICULUM_DROP.search(k)]:
        cfg.curriculum.pop(k)
    for k in [k for k, c in cfg.curriculum.items()  # curricula driving an event we removed
              if (ev := (getattr(c, "params", None) or {}).get("event_name")) and ev not in cfg.events]:
        cfg.curriculum.pop(k)
    if "random_prone_init" in cfg.events:
        cfg.events["random_prone_init"].params.update(prone_prob=0.0, crouch_prob=0.0)
    for c in cfg.commands.values():
        c.resampling_time_range = (1e6, 1e6)
    if render:  # close tracking camera, as in tools/record_rollout.py (the default sits 3 m away)
        cfg.viewer.height, cfg.viewer.width = 480, 640
        cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth = 0.9, -20.0, 135.0
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array" if render else None)
    env.common_step_counter = 10**9  # every remaining curriculum (DR ranges) at its final stage
    return env


class Rig:
    """Fixed-command driver and state readout for one env."""

    def __init__(self, env, suite: dict):
        import torch
        self.torch, self.env = torch, env
        self.robot = env.scene["robot"]
        cm = env.command_manager
        names = set(cm.active_terms) if hasattr(cm, "active_terms") else {"twist", "head_pose", "body_pose"}
        self.twist = cm.get_term("twist")
        self.head = cm.get_term("head_pose") if "head_pose" in names else None
        self.body = cm.get_term("body_pose") if "body_pose" in names else None
        self.posture = cm.get_term("posture") if "posture" in names else None   # SoCCat's sit flag
        self.N, self.dt, self.dev = env.num_envs, env.step_dt, env.device
        site_re = re.compile(suite.get("feet_sites", ".*_foot$"))
        self.feet = [i for i, n in enumerate(self.robot.site_names) if site_re.match(n)]
        sensors = env.scene.sensors if hasattr(env.scene, "sensors") else {}
        self.contact = sensors.get(suite.get("feet_contact_sensor", "feet_ground_contact"))
        self.mass = float(np.sum(env.sim.mj_model.body_mass))
        self.fall_tilt = float(suite.get("fall_tilt_deg", 60))
        up = suite.get("upright", {})
        self.up_tilt, self.up_z = float(up.get("tilt_deg", 30)), float(up.get("min_height", 0.08))

    def set_commands(self, twist, body=None, sit=None):
        """sit: (N,) sit flag, 0 or 1 (SoCCat only; default 0)."""
        torch = self.torch
        tw = self.twist
        tw.vel_command_b[:] = twist
        tw.is_standing_env[:] = twist.abs().sum(-1) == 0
        for flag in ("is_heading_env", "is_world_env", "is_forward_env"):
            if hasattr(tw, flag):
                getattr(tw, flag)[:] = False
        if self.head is not None:
            self.head._command[:] = 0.0
        if self.posture is not None:
            values = self.posture.vel_command_b if hasattr(self.posture, "vel_command_b") else self.posture._command
            values[:] = 0.0
            if sit is not None:
                values[:, 0] = sit
        elif sit is not None:
            raise ValueError("this task has no sit flag")
        if self.body is not None:
            b = torch.zeros(self.N, 6, device=self.dev) if body is None else body
            if hasattr(self.body, "_raw"):  # StandingGatedPoseCommand (VelStand)
                self.body._raw[:] = b
                self.body._gate()
            else:
                self.body._command[:] = b

    def refresh_obs(self):
        e = self.env
        e.scene.write_data_to_sim()
        e.sim.forward()
        e.sim.sense()
        return e.observation_manager.compute(update_history=True)

    def state(self):
        torch = self.torch
        r = self.robot.data
        g = r.projected_gravity_b
        tilt = torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1)))
        w, x, y, z = r.root_link_quat_w.unbind(-1)
        roll = torch.rad2deg(torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
        pitch = torch.rad2deg(torch.asin((2 * (w * y - z * x)).clamp(-1, 1)))
        pos = r.root_link_pos_w - self.env.scene.env_origins
        return dict(tilt=tilt, roll=roll, pitch=pitch, z=pos[:, 2], pos=pos, yaw=r.heading_w,
                    v=r.root_link_lin_vel_b, w=r.root_link_ang_vel_b)

    def upright(self, s):
        return (s["tilt"] < self.up_tilt) & (s["z"] > self.up_z)

    def power(self):
        r = self.robot.data
        return (r.qfrc_actuator * r.joint_vel).abs().sum(-1)  # mechanical power, W


def group_ids(rig, n_groups, k):
    torch = rig.torch
    if n_groups * k > rig.N:
        raise ValueError(f"need {n_groups * k} envs, have {rig.N}")
    gid = torch.arange(rig.N, device=rig.dev) // k
    gid[gid >= n_groups] = -1
    return gid


def rows_to_tensor(rig, gid, rows, width):
    torch = rig.torch
    out = torch.zeros(rig.N, width, device=rig.dev)
    for i, row in enumerate(rows):
        out[gid == i] = torch.tensor(row, dtype=torch.float, device=rig.dev)
    return out


def nan_mean(x):
    return float(x.mean()) if x.numel() else float("nan")


# --------------------------------------------------------------------------------------------
# Batteries
# --------------------------------------------------------------------------------------------

class Gait:
    """Per-env gait accumulators: power, action rate, swing apex height, slip while in contact."""

    def __init__(self, rig):
        torch = rig.torch
        self.rig = rig
        N, F = rig.N, len(rig.feet)
        z = lambda *s: torch.zeros(*s, device=rig.dev)  # noqa: E731
        self.power, self.arate, self.n = z(N), z(N), z(N)
        self.apex_sum, self.apex_n = z(N), z(N)
        self.slip_sum, self.slip_n = z(N), z(N)
        self.cur_apex, self.ground = z(N, F), z(N, F)
        self.prev_action = None

    def step(self, action, alive):
        rig, torch = self.rig, self.rig.torch
        a = alive.float()
        self.power += rig.power() * a
        if self.prev_action is not None:
            self.arate += (action - self.prev_action).abs().mean(-1) * a
        self.prev_action = action.clone()
        self.n += a
        if not rig.feet or rig.contact is None:
            return
        fz = rig.robot.data.site_pos_w[:, rig.feet, 2]
        in_contact = rig.contact.data.found[:, : len(rig.feet)] > 0.5
        # swing apex = highest foot point between lift-off and touchdown, above its last stance height
        self.ground = torch.where(in_contact, fz, self.ground)
        lifted = ~in_contact
        self.cur_apex = torch.where(lifted, torch.maximum(self.cur_apex, fz - self.ground), self.cur_apex)
        touchdown = in_contact & (self.cur_apex > 0)
        self.apex_sum += (self.cur_apex * touchdown).sum(-1) * a
        self.apex_n += touchdown.float().sum(-1) * a
        self.cur_apex = torch.where(touchdown, torch.zeros_like(self.cur_apex), self.cur_apex)
        v = rig.robot.data.site_lin_vel_w[:, rig.feet, :2].norm(dim=-1)
        self.slip_sum += (v * in_contact).sum(-1) * a
        self.slip_n += in_contact.float().sum(-1) * a

    def summary(self, sel):
        n = self.n[sel].clamp(min=1)
        return dict(
            power_w=nan_mean(self.power[sel] / n),
            action_rate=nan_mean(self.arate[sel] / n),
            clearance_mm=nan_mean((self.apex_sum[sel] / self.apex_n[sel].clamp(min=1))[self.apex_n[sel] > 0]) * 1000,
            slip_mm_s=nan_mean((self.slip_sum[sel] / self.slip_n[sel].clamp(min=1))[self.slip_n[sel] > 0]) * 1000,
        )


def fall_stats(rig, fell, t_fall, T_s, g):
    n = g.sum().item()
    surv = t_fall[g]
    return dict(n=n, fell_pct=fell[g].float().mean().item() * 100,
                falls_per_min=fell[g].float().sum().item() / max(surv.sum().item() / 60.0, 1e-9),
                survival_s=surv.mean().item(), survival_pct=surv.mean().item() / T_s * 100)


def run_tracking(rig, policy, cfg, k):
    torch = rig.torch
    groups = list(cfg["groups"].items())
    gid = group_ids(rig, len(groups), k)
    twist = rows_to_tensor(rig, gid, [v for _, v in groups], 3)
    T, t0 = int(cfg["seconds"] / rig.dt), int(cfg.get("settle", 2) / rig.dt)
    env = rig.env
    env.reset()
    rig.set_commands(twist)
    obs = rig.refresh_obs()
    fell = torch.zeros(rig.N, dtype=torch.bool, device=rig.dev)
    t_fall = torch.full((rig.N,), T * rig.dt, device=rig.dev)
    acc = {k_: torch.zeros(rig.N, device=rig.dev) for k_ in ("vx", "vy", "wz", "exy2", "ewz", "n")}
    gait = Gait(rig)
    for step in range(T):
        action = policy(obs["actor"])
        obs, *_ = env.step(action)
        rig.set_commands(twist)
        s = rig.state()
        newly = (s["tilt"] > rig.fall_tilt) & ~fell
        t_fall[newly] = (step + 1) * rig.dt
        fell |= newly
        if step >= t0:
            alive = ~fell
            a = alive.float()
            v, w = s["v"], s["w"]
            acc["vx"] += v[:, 0] * a
            acc["vy"] += v[:, 1] * a
            acc["wz"] += w[:, 2] * a
            acc["exy2"] += ((v[:, :2] - twist[:, :2]) ** 2).sum(-1) * a
            acc["ewz"] += (w[:, 2] - twist[:, 2]).abs() * a
            acc["n"] += a
            gait.step(action, alive)
    out = {}
    for i, (name, cmd) in enumerate(groups):
        g = gid == i
        sel = g & ~fell & (acc["n"] > 0)
        n = acc["n"][sel]
        r = dict(cmd=cmd, **fall_stats(rig, fell, t_fall, T * rig.dt, g))
        r.update(vx=nan_mean(acc["vx"][sel] / n), vy=nan_mean(acc["vy"][sel] / n), wz=nan_mean(acc["wz"][sel] / n),
                 err_xy=nan_mean(torch.sqrt(acc["exy2"][sel] / n)), err_wz=nan_mean(acc["ewz"][sel] / n))
        r.update(gait.summary(sel))
        speed = math.hypot(r["vx"], r["vy"]) if not math.isnan(r["vx"]) else float("nan")
        r["cost_of_transport"] = r["power_w"] / (rig.mass * 9.81 * speed) if speed > 0.03 else float("nan")
        out[name] = r
    return out


def run_drift(rig, policy, cfg, k):
    torch = rig.torch
    gid = group_ids(rig, 1, k)
    twist = torch.zeros(rig.N, 3, device=rig.dev)
    twist[gid == 0] = torch.tensor(cfg["command"], dtype=torch.float, device=rig.dev)
    T, t0 = int(cfg["seconds"] / rig.dt), int(cfg.get("settle", 2) / rig.dt)
    env = rig.env
    env.reset()
    rig.set_commands(twist)
    obs = rig.refresh_obs()
    fell = torch.zeros(rig.N, dtype=torch.bool, device=rig.dev)
    yaw_acc = torch.zeros(rig.N, device=rig.dev)
    p0 = yaw0 = prev_yaw = None
    for step in range(T):
        obs, *_ = env.step(policy(obs["actor"]))
        rig.set_commands(twist)
        s = rig.state()
        fell |= s["tilt"] > rig.fall_tilt
        if step == t0:
            p0, yaw0, prev_yaw = s["pos"][:, :2].clone(), s["yaw"].clone(), s["yaw"].clone()
        elif step > t0:
            d = s["yaw"] - prev_yaw
            yaw_acc += torch.atan2(torch.sin(d), torch.cos(d))  # unwrapped heading change
            prev_yaw = s["yaw"].clone()
    s = rig.state()
    disp = s["pos"][:, :2] - p0
    c, sn = torch.cos(yaw0), torch.sin(yaw0)
    along = disp[:, 0] * c + disp[:, 1] * sn       # in the heading frame at the end of settle
    side = -disp[:, 0] * sn + disp[:, 1] * c       # + = left
    secs = (T - t0) * rig.dt
    g = gid == 0
    sel = g & ~fell
    return {"straight": dict(
        cmd=cfg["command"], n=int(g.sum()), fell_pct=fell[g].float().mean().item() * 100, seconds=secs,
        along_m=nan_mean(along[sel]), side_m=nan_mean(side[sel]), side_abs_m=nan_mean(side[sel].abs()),
        heading_deg=nan_mean(torch.rad2deg(yaw_acc[sel])), heading_abs_deg=nan_mean(torch.rad2deg(yaw_acc[sel]).abs()),
        speed=nan_mean(along[sel]) / secs if sel.any() else float("nan"))}


def run_stand(rig, policy, cfg, k):
    torch = rig.torch
    groups = list(cfg["groups"].items())
    gid = group_ids(rig, len(groups), k)
    body = rows_to_tensor(rig, gid, [v for _, v in groups], 6)
    zero = torch.zeros(rig.N, 3, device=rig.dev)
    T, t0 = int(cfg["seconds"] / rig.dt), int(cfg.get("settle", 3) / rig.dt)
    env = rig.env
    env.reset()
    rig.set_commands(zero, body)
    obs = rig.refresh_obs()
    fell = torch.zeros(rig.N, dtype=torch.bool, device=rig.dev)
    acc = {k_: torch.zeros(rig.N, device=rig.dev) for k_ in ("roll", "pitch", "z", "drift", "n")}
    gait = Gait(rig)
    p_settle = None
    for step in range(T):
        action = policy(obs["actor"])
        obs, *_ = env.step(action)
        rig.set_commands(zero, body)
        s = rig.state()
        fell |= s["tilt"] > rig.fall_tilt
        if step == t0:
            p_settle = s["pos"][:, :2].clone()
        if step >= t0:
            a = (~fell).float()
            for k_ in ("roll", "pitch", "z"):
                acc[k_] += s[k_] * a
            acc["n"] += a
            gait.step(action, ~fell)
    walk = (rig.state()["pos"][:, :2] - p_settle).norm(dim=-1)
    out = {}
    for i, (name, b) in enumerate(groups):
        g = gid == i
        sel = g & ~fell
        n = acc["n"][sel].clamp(min=1)
        out[name] = dict(body_cmd=b, n=int(g.sum()), fell_pct=fell[g].float().mean().item() * 100,
                         roll=nan_mean(acc["roll"][sel] / n), pitch=nan_mean(acc["pitch"][sel] / n),
                         z_mm=nan_mean(acc["z"][sel] / n) * 1000, wander_mm=nan_mean(walk[sel]) * 1000,
                         power_w=gait.summary(sel)["power_w"])
    base = out[groups[0][0]]
    for r in out.values():
        r["d_roll"], r["d_pitch"], r["d_z_mm"] = r["roll"] - base["roll"], r["pitch"] - base["pitch"], r["z_mm"] - base["z_mm"]
    return out


def run_push(rig, policy, cfg, k):
    torch = rig.torch
    speeds = cfg["speeds"]
    gid = group_ids(rig, len(speeds), k)
    twist = torch.zeros(rig.N, 3, device=rig.dev)
    twist[gid >= 0] = torch.tensor(cfg["command"], dtype=torch.float, device=rig.dev)
    push_v = torch.zeros(rig.N, device=rig.dev)
    for i, v in enumerate(speeds):
        push_v[gid == i] = v
    ang = torch.rand(rig.N, device=rig.dev) * 2 * math.pi
    T, tp = int(cfg["seconds"] / rig.dt), int(cfg.get("at", 2) / rig.dt)
    env = rig.env
    env.reset()
    rig.set_commands(twist)
    obs = rig.refresh_obs()
    fell = torch.zeros(rig.N, dtype=torch.bool, device=rig.dev)
    pre_fell = fell.clone()
    for step in range(T):
        if step == tp:
            pre_fell = fell.clone()
            env.sim.data.qvel[:, 0] += push_v * torch.cos(ang)
            env.sim.data.qvel[:, 1] += push_v * torch.sin(ang)
        obs, *_ = env.step(policy(obs["actor"]))
        rig.set_commands(twist)
        fell |= rig.state()["tilt"] > rig.fall_tilt
    end_up = rig.upright(rig.state())
    out = {}
    for i, v in enumerate(speeds):
        g = (gid == i) & ~pre_fell
        f = fell[g]
        out[f"push {v} m/s"] = dict(
            n=int(g.sum()), fell_pct=f.float().mean().item() * 100 if g.any() else float("nan"),
            recovered_of_fell_pct=end_up[g][f].float().mean().item() * 100 if f.any() else float("nan"),
            up_at_end_pct=end_up[g].float().mean().item() * 100 if g.any() else float("nan"),
            fell_before_push_pct=pre_fell[gid == i].float().mean().item() * 100)
    return out


def run_rise(rig, policy, cfg, k):
    torch = rig.torch
    from mjlab_microduck.tasks import mdp as m
    fams = list(cfg["families"].items())
    gid = group_ids(rig, len(fams), k)
    env = rig.env
    env.reset()
    for i, (_, (fd, side, jr)) in enumerate(fams):
        ids = (gid == i).nonzero().flatten()
        m.maybe_set_random_prone_orientation(env, ids, prone_prob=1.0, face_down_prob=fd, side_prob=side,
                                             prone_z_min=0.05, prone_z_max=0.09, joint_random_prob=jr,
                                             joint_range_frac=0.9)
        env.sim.data.qvel[ids] = 0.0
    zero = torch.zeros(rig.N, 3, device=rig.dev)
    rig.set_commands(zero)
    obs = rig.refresh_obs()
    T = int(cfg["seconds"] / rig.dt)
    up_since = torch.zeros(rig.N, device=rig.dev)
    ever_rose = torch.zeros(rig.N, dtype=torch.bool, device=rig.dev)
    peak_w = torch.zeros(rig.N, device=rig.dev)
    for step in range(T):
        obs, *_ = env.step(policy(obs["actor"]))
        rig.set_commands(zero)
        s = rig.state()
        up = rig.upright(s)
        ever_rose |= s["tilt"] < 45
        up_since = torch.where(up, up_since, torch.full_like(up_since, (step + 1) * rig.dt))
        peak_w = torch.maximum(peak_w, s["w"].norm(dim=-1))
    end_up = rig.upright(rig.state())
    out = {}
    for i, (name, _) in enumerate(fams):
        g = gid == i
        rec = end_up[g]
        t = up_since[g][rec]
        out[name] = dict(n=int(g.sum()), recovered_pct=rec.float().mean().item() * 100,
                         never_rose_pct=(~ever_rose[g]).float().mean().item() * 100,
                         t_rec_p50_s=t.median().item() if rec.any() else float("nan"),
                         t_rec_p90_s=t.quantile(0.9).item() if rec.any() else float("nan"),
                         peak_w_p50=peak_w[g].median().item())
    return out


def run_video(rig, policy, cfg, path: Path):
    torch = rig.torch
    sched = sorted(cfg["schedule"], key=lambda x: x[0])
    T = int(cfg["seconds"] / rig.dt)
    every = max(1, round(1.0 / (cfg.get("fps", 25) * rig.dt)))
    env = rig.env
    env.reset()

    def cmd_at(t):
        cur = sched[0][1]
        for t_start, c in sched:
            if t >= t_start:
                cur = c
        return torch.tensor(cur, dtype=torch.float, device=rig.dev).expand(rig.N, 3).clone()

    twist = cmd_at(0.0)
    rig.set_commands(twist)
    obs = rig.refresh_obs()
    frames = []
    for step in range(T):
        twist = cmd_at(step * rig.dt)
        obs, *_ = env.step(policy(obs["actor"]))
        rig.set_commands(twist)
        if step % every == 0:
            frames.append(np.asarray(env.render()))
    import imageio.v3 as iio
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, np.stack(frames), fps=round(1.0 / (every * rig.dt)), codec="libx264")
    s = rig.state()
    return {"schedule": dict(file=str(path), frames=len(frames), upright_at_end=bool(rig.upright(s)[0].item()))}


# --------------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------------

COLUMNS = {  # battery: [(metric, header, format)]
    "tracking": [("vx", "vx", ".2f"), ("vy", "vy", ".2f"), ("wz", "wz", ".2f"), ("err_xy", "xy err", ".3f"),
                 ("err_wz", "wz err", ".2f"), ("fell_pct", "fell %", ".0f"), ("falls_per_min", "falls/min", ".2f"),
                 ("power_w", "power W", ".1f"), ("cost_of_transport", "CoT", ".1f"),
                 ("clearance_mm", "clear mm", ".1f"), ("slip_mm_s", "slip mm/s", ".0f"), ("action_rate", "act rate", ".3f")],
    "drift": [("along_m", "along m", ".2f"), ("side_m", "side m (+left)", "+.2f"), ("side_abs_m", "|side| m", ".2f"),
              ("heading_deg", "heading deg", "+.0f"), ("heading_abs_deg", "|heading| deg", ".0f"), ("fell_pct", "fell %", ".0f")],
    "stand": [("d_roll", "d roll deg", "+.1f"), ("d_pitch", "d pitch deg", "+.1f"), ("d_z_mm", "d z mm", "+.1f"),
              ("wander_mm", "wander mm", ".0f"), ("power_w", "power W", ".1f"), ("fell_pct", "fell %", ".0f")],
    "push": [("fell_pct", "fell %", ".0f"), ("recovered_of_fell_pct", "recovered of fell %", ".0f"),
             ("up_at_end_pct", "up at end %", ".0f")],
    "rise": [("recovered_pct", "recovered %", ".0f"), ("never_rose_pct", "never rose %", ".0f"),
             ("t_rec_p50_s", "t p50 s", ".1f"), ("t_rec_p90_s", "t p90 s", ".1f")],
}
TITLES = {
    "tracking": "Velocity tracking (means over envs that stayed up; velocities m/s and rad/s)",
    "drift": "Straight-walk drift",
    "stand": "Standing and body-pose response (d = vs neutral)",
    "push": "Push while walking",
    "rise": "Get up from the ground",
}


def fmt(v, f):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return format(v, f)


def tables_md(results: dict) -> str:
    names = list(results["policies"])
    lines = []
    for b, cols in COLUMNS.items():
        present = [n for n in names if b in results["policies"][n]["batteries"]]
        if not present:
            continue
        lines += [f"## {TITLES[b]}", ""]
        groups = list(results["policies"][present[0]]["batteries"][b])
        if len(present) == 1:
            n = present[0]
            lines.append("| case | " + " | ".join(h for _, h, _ in cols) + " |")
            lines.append("|---" * (len(cols) + 1) + "|")
            for g in groups:
                r = results["policies"][n]["batteries"][b][g]
                lines.append(f"| {g} | " + " | ".join(fmt(r.get(m), f) for m, _, f in cols) + " |")
        else:
            for m, h, f in cols:
                lines.append(f"**{h}**")
                lines.append("")
                lines.append("| case | " + " | ".join(present) + " |")
                lines.append("|---" * (len(present) + 1) + "|")
                for g in groups:
                    lines.append(f"| {g} | " + " | ".join(
                        fmt(results["policies"][n]["batteries"][b].get(g, {}).get(m), f) for n in present) + " |")
                lines.append("")
        lines.append("")
    return "\n".join(lines)


def headline(results: dict) -> list[dict]:
    """One row per policy with the numbers people compare first."""
    rows = []
    for n, p in results["policies"].items():
        b = p["batteries"]
        tr = b.get("tracking", {})
        moving = [r for g, r in tr.items() if any(abs(c) > 0 for c in r["cmd"])]
        row = {"policy": n}
        if tr:
            row["xy_err"] = float(np.nanmean([r["err_xy"] for r in moving])) if moving else float("nan")
            row["wz_err"] = float(np.nanmean([r["err_wz"] for r in moving])) if moving else float("nan")
            row["fell_pct"] = float(np.mean([r["fell_pct"] for r in tr.values()]))
            row["power_w"] = float(np.nanmean([r["power_w"] for r in moving])) if moving else float("nan")
            row["clearance_mm"] = float(np.nanmean([r["clearance_mm"] for r in moving])) if moving else float("nan")
        if "drift" in b:
            row["drift_side_m"] = b["drift"]["straight"]["side_m"]
            row["drift_heading_deg"] = b["drift"]["straight"]["heading_deg"]
        if "push" in b:
            pushed = [r for g, r in b["push"].items() if not g.startswith("push 0.0")]
            row["push_fell_pct"] = float(np.nanmean([r["fell_pct"] for r in pushed])) if pushed else float("nan")
        if "rise" in b:
            row["rise_pct"] = float(np.mean([r["recovered_pct"] for r in b["rise"].values()]))
        rows.append(row)
    return rows


HEADLINE_COLS = [("xy_err", "xy err m/s", ".3f"), ("wz_err", "wz err rad/s", ".2f"), ("fell_pct", "fell % (tracking)", ".1f"),
                 ("power_w", "power W", ".1f"), ("clearance_mm", "clearance mm", ".1f"),
                 ("drift_side_m", "drift m (+left)", "+.2f"), ("drift_heading_deg", "heading deg", "+.0f"),
                 ("push_fell_pct", "fell % (pushed)", ".0f"), ("rise_pct", "rise %", ".0f")]


def headline_md(rows) -> str:
    cols = [c for c in HEADLINE_COLS if any(c[0] in r for r in rows)]
    out = ["| policy | " + " | ".join(h for _, h, _ in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for r in rows:
        out.append(f"| {r['policy']} | " + " | ".join(fmt(r.get(m), f) for m, _, f in cols) + " |")
    return "\n".join(out)


def write_outputs(results: dict, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2, default=float))
    rows = headline(results)
    md = [f"# Policy evaluation, {results['meta']['created']}", "",
          f"Suite `{results['meta']['suite_name']}` (sha {results['meta']['suite_sha256'][:10]}), "
          f"dr={results['meta']['dr']}, {results['meta']['envs_per_group']} envs per group, seed {results['meta']['seed']}, "
          f"soccat_rl {results['meta']['commit']}.", "",
          "## Summary", "", headline_md(rows), "",
          "xy/wz err: mean over moving tracking groups. drift: sideways distance and heading change over the "
          "straight-walk battery (+ = left). rise: mean over spawn families.", "",
          tables_md(results)]
    (out / "results.md").write_text("\n".join(md))
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "battery", "case", "metric", "value"])
        for n, p in results["policies"].items():
            for b, groups in p["batteries"].items():
                for g, r in groups.items():
                    for m, v in r.items():
                        if isinstance(v, (int, float)):
                            w.writerow([n, b, g, m, v])
    write_html(results, rows, out)
    print(f"[eval] wrote {out}/results.json, results.md, results.csv, report.html")


def _md_to_html(md: str) -> str:
    """Tiny markdown subset (headings, bold lines, pipe tables, paragraphs) to HTML."""
    out, table = [], []

    def flush():
        if table:
            rows = [r for r in table if not re.match(r"^\|(-+\|)+$", r)]
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
            out.append("<table><thead><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cells[0]) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in cells[1:])
                       + "</tbody></table>")
            table.clear()

    for line in md.splitlines():
        if line.startswith("|"):
            table.append(line)
            continue
        flush()
        if line.startswith("# "):
            out.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            out.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("**") and line.endswith("**"):
            out.append(f"<h4>{html.escape(line.strip('*'))}</h4>")
        elif line.strip():
            out.append(f"<p>{html.escape(line)}</p>")
    flush()
    return "\n".join(out)


def write_html(results, rows, out: Path):
    md = (out / "results.md").read_text()
    vids = []
    for n, p in results["policies"].items():
        v = p["batteries"].get("video", {}).get("schedule")
        if v and Path(v["file"]).exists():
            rel = os.path.relpath(v["file"], out)
            vids.append(f"<figure><video src='{html.escape(rel)}' controls loop muted width='480'></video>"
                        f"<figcaption>{html.escape(n)}</figcaption></figure>")
    prov = "".join(f"<tr><td>{html.escape(n)}</td><td>{html.escape(p['provenance']['sha256'][:12])}</td>"
                   f"<td>{html.escape(json.dumps(p['provenance'].get('metadata', {})))}</td></tr>"
                   for n, p in results["policies"].items())
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Policy evaluation</title>
<style>
body{{font:14px/1.45 system-ui,sans-serif;max-width:1200px;margin:2em auto;padding:0 1em;color:#1d1d1f}}
table{{border-collapse:collapse;margin:.5em 0 1.2em;font-variant-numeric:tabular-nums}}
th,td{{border-bottom:1px solid #ddd;padding:.25em .7em;text-align:right}} th:first-child,td:first-child{{text-align:left}}
th{{background:#f4f4f6}} h2{{margin-top:2em;border-bottom:1px solid #ccc}} h4{{margin:.8em 0 .2em}}
figure{{display:inline-block;margin:0 1em 1em 0}} .videos{{margin:1em 0}}
@media (prefers-color-scheme:dark){{body{{background:#161618;color:#e8e8ea}} th{{background:#26262a}} th,td{{border-color:#333}}}}
</style></head><body>
{_md_to_html(md)}
<h2>Videos</h2><div class="videos">{''.join(vids) or '<p>No videos (run with the video battery).</p>'}</div>
<h2>Provenance</h2><table><thead><tr><th>policy</th><th>sha256</th><th>ONNX metadata</th></tr></thead><tbody>{prov}</tbody></table>
</body></html>"""
    (out / "report.html").write_text(page)


def log_wandb(results: dict, project: str, entity: str | None, group: str | None):
    import wandb
    for n, p in results["policies"].items():
        run = wandb.init(project=project, entity=entity, group=group, job_type="eval", name=n, reinit=True,
                         config={"meta": results["meta"], "provenance": p["provenance"]})
        flat = {}
        for b, groups in p["batteries"].items():
            for g, r in groups.items():
                for m, v in r.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        flat[f"eval/{b}/{g}/{m}"] = v
        row = next(r for r in headline(results) if r["policy"] == n)
        flat.update({f"eval/summary/{k}": v for k, v in row.items() if k != "policy"})
        vid = p["batteries"].get("video", {}).get("schedule")
        if vid and Path(vid["file"]).exists():
            flat["eval/video"] = wandb.Video(vid["file"], format="mp4")
        if "tracking" in p["batteries"]:
            cols = ["case"] + [m for m, _, _ in COLUMNS["tracking"]]
            flat["eval/tracking_table"] = wandb.Table(columns=cols, data=[
                [g] + [r.get(m) for m in cols[1:]] for g, r in p["batteries"]["tracking"].items()])
        run.summary.update({k: v for k, v in flat.items() if isinstance(v, (int, float))})
        wandb.log(flat)
        run.finish()


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------

def git_commit() -> str:
    try:
        c = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "diff", "--quiet"], cwd=ROOT).returncode != 0
        return c + (" (dirty)" if dirty else "")
    except Exception:
        return "unknown"


def quick(suite: dict) -> dict:
    """Shrink every battery for a CPU smoke test."""
    b = suite["batteries"]
    for k in ("tracking", "stand"):
        if k in b:
            b[k]["seconds"], b[k]["settle"] = 3, 1
    if "drift" in b:
        b["drift"]["seconds"], b["drift"]["settle"] = 4, 1
    if "push" in b:
        b["push"]["seconds"], b["push"]["at"] = 3, 1
    if "rise" in b:
        b["rise"]["seconds"] = 3
    if "video" in b:
        b["video"]["seconds"] = 3
        b["video"]["schedule"] = [s for s in b["video"]["schedule"] if s[0] < 3]
    return suite


def cmd_run(args):
    import torch
    suite_path = Path(args.suite)
    suite = yaml.safe_load(suite_path.read_text())
    if args.quick:
        suite = quick(suite)
    only = [b for b in (args.only.split(",") if args.only else ALL_BATTERIES) if b in suite["batteries"]]
    k = args.envs_per_group
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    pack_dir = Path(args.pack_dir)

    policies = {}
    for spec in args.policies:
        path = resolve_policy(spec, pack_dir)
        name = Path(path).stem
        while name in policies:
            name += "_"
        policies[name] = path

    B = suite["batteries"]
    contact_task = suite.get("contact_task", suite.get("rise_task"))
    sizes = {"tracking": len(B.get("tracking", {}).get("groups", {})) * k,
             "drift": k, "stand": len(B.get("stand", {}).get("groups", {})) * k,
             "push": len(B.get("push", {}).get("speeds", [])) * k,
             "rise": len(B.get("rise", {}).get("families", {})) * k}
    n_main = max([sizes[b] for b in only if b in MAIN_BATTERIES] or [0])
    n_contact = max([sizes[b] for b in only if b in CONTACT_BATTERIES] or [0])

    # Three envs: the task env for tracking, a body-collision env for falls that must be physical,
    # and a single-env render env (rendering from a large batched env copies every env each frame).
    t_build = time.time()
    rig = Rig(build_env(suite["task"], n_main, device, args.seed, args.dr), suite) if n_main else None
    rig_contact = Rig(build_env(contact_task, n_contact, device, args.seed, args.dr), suite) if n_contact else None
    rig_video = Rig(build_env(suite["task"], 1, device, args.seed, args.dr, render=True), suite) if "video" in only else None
    built = ([f"{suite['task']} x{n_main}"] if n_main else []) + ([f"{contact_task} x{n_contact}"] if n_contact else []) \
        + (["render x1"] if rig_video else [])
    print(f"[eval] envs built in {time.time() - t_build:.0f}s on {device}: {', '.join(built)}", flush=True)

    results = {"meta": dict(
        created=dt.datetime.now().isoformat(timespec="seconds"), suite=str(suite_path), suite_name=suite_path.stem,
        suite_sha256=hashlib.sha256(suite_path.read_bytes()).hexdigest(), quick=args.quick, task=suite["task"],
        contact_task=contact_task, dr=args.dr, envs_per_group=k, seed=args.seed, device=device,
        commit=git_commit(), plastic_gears=os.environ.get("MICRODUCK_PLASTIC_GEARS", ""), batteries=only),
        "policies": {}}

    runners = {"tracking": run_tracking, "drift": run_drift, "stand": run_stand, "push": run_push, "rise": run_rise}
    for name, path in policies.items():
        policy = OnnxPolicy(path, device)
        prov = onnx_provenance(path)
        prov["torch_replica_max_diff"] = policy.max_diff
        res = {}
        t0 = time.time()
        for b in only:
            torch.manual_seed(args.seed)  # same spawns, DR draws and push directions for every policy
            tb = time.time()
            if b == "video":
                res[b] = run_video(rig_video, policy, B[b], out / "videos" / f"{name}.mp4")
            else:
                res[b] = runners[b](rig_contact if b in CONTACT_BATTERIES else rig, policy, B[b], k)
            print(f"[eval] {name}: {b} in {time.time() - tb:.0f}s", flush=True)
        results["policies"][name] = {"provenance": prov, "batteries": res}
        print(f"[eval] {name} done in {time.time() - t0:.0f}s", flush=True)

    for r_ in (rig, rig_contact, rig_video):  # close renderers before interpreter teardown (else EGL errors on exit)
        if r_ is not None:
            r_.env.close()
    prev = out / "results.json"
    if prev.exists() and not args.overwrite:  # add batteries to an earlier run (e.g. videos rendered elsewhere)
        old = json.loads(prev.read_text())
        for key in ("suite_sha256", "dr", "envs_per_group", "seed"):
            if old["meta"].get(key) != results["meta"].get(key) and set(only) != {"video"}:
                print(f"[eval] warning: merging into {prev}, which differs in {key}")
        for n, p in results["policies"].items():
            if n in old["policies"]:
                old["policies"][n]["batteries"].update(p["batteries"])
            else:
                old["policies"][n] = p
        old["meta"]["batteries"] = sorted(set(old["meta"].get("batteries", [])) | set(only))
        results = old
        print(f"[eval] merged into existing {prev} (--overwrite to replace)")
    write_outputs(results, out)
    print()
    print(headline_md(headline(results)))
    if args.wandb_project:
        log_wandb(results, args.wandb_project, args.wandb_entity, args.wandb_group)


def cmd_report(args):
    merged = None
    for f in args.results:
        r = json.loads(Path(f).read_text())
        if merged is None:
            merged = r
            continue
        for key in ("suite_sha256", "dr", "envs_per_group", "seed", "task", "contact_task"):
            if r["meta"].get(key) != merged["meta"].get(key):
                print(f"[eval] warning: {f} differs in {key}: {r['meta'].get(key)} vs {merged['meta'].get(key)}")
        for n, p in r["policies"].items():
            name = n
            while name in merged["policies"]:
                name += "_"
            merged["policies"][name] = p
    out = Path(args.out)
    write_outputs(merged, out)
    print(headline_md(headline(merged)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="evaluate policies")
    r.add_argument("policies", nargs="+")
    r.add_argument("--suite", default=str(DEFAULT_SUITE))
    r.add_argument("--only", default=None, help=f"comma list of {','.join(ALL_BATTERIES)}")
    r.add_argument("--envs-per-group", type=int, default=32)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--dr", choices=["train", "nominal"], default="train")
    r.add_argument("--device", default=None)
    r.add_argument("--out", default="eval_results")
    r.add_argument("--pack-dir", default=str(ROOT.parent / "policies" / ".cache"))
    r.add_argument("--quick", action="store_true", help="short scenarios for a CPU smoke test")
    r.add_argument("--overwrite", action="store_true",
                   help="replace an existing results.json in --out instead of merging the new batteries into it")
    r.add_argument("--wandb-project", default=None, help="also log each policy as a W&B eval run")
    r.add_argument("--wandb-entity", default=None)
    r.add_argument("--wandb-group", default=None)
    r.set_defaults(func=cmd_run)
    p = sub.add_parser("report", help="merge results.json files into one report")
    p.add_argument("results", nargs="+")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_report)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
