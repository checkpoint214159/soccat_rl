"""One network that walks, sits AND gets up: three policies distilled into one (DAgger).

Extends soccat_combine_walk_sit.py (read that first) with the get-up. Differences:
- Env: the walker's, but on the strict-collision robot with firm contacts (as the get-up was trained), falls do not end
  the episode, and odd-numbered envs start lying (front, back, sides, rump) and restart soon after they are up.
  Even-numbered envs walk / sit and get a hard shove now and then, so the student also sees real falls.
- Get-up flag in body_command[1] (obs column 62). The runtime sets it: lying still for a moment -> 1 until upright for
  0.6 s. Between the fall and the flag the robot holds STAND (zero action), as in the playground; not trained on.
- --push-practice: some walking spells go against a drag force (a pushed crate), half of them with the arms held out as
  the playground does. Without it the first run (seed 1) walked up to a crate, leaned on it and froze.
- Labels: flag -> get-up policy, else as before. Get-up frames are rare and count more in the loss.

    python scripts/soccat_combine_skills.py --init walk-sit.pt --walker W.pt --sitter S.pt --riser R.pt --out DIR
    python scripts/soccat_combine_skills.py --to-onnx model.pt --walker-onnx W.onnx --out X.onnx
"""
import argparse
import copy
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from soccat_combine_walk_sit import (  # noqa: E402
    BODY, SAT_Z, SIT, TWIST, UP_Z, Actor, Schedule, label, load, student_state_dict, to_onnx)

RISE = 62
TRY_S, UP_S = 3.0, 0.6
LYING = (0.0, 0.0, 0.0, 0.2, 0.4, 0.4)   # spawn buckets of soccat_rise_env_cfg: stand, crouch, rock, rump, front, back
STANDING = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def reset_mixed(env, env_ids):
    """Odd envs start lying, even ones standing."""
    from mjlab_microduck.tasks.soccat_rise_env_cfg import reset_rise_state
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None or isinstance(env_ids, slice) else env_ids
    for odd, probs in ((1, LYING), (0, STANDING)):
        reset_rise_state(env, ids[ids % 2 == odd], bucket_probs=probs, assist_max=0.0)


def make_env_cfg():
    from mjlab.managers import EventTermCfg, TerminationTermCfg
    from mjlab.tasks.registry import load_env_cfg

    import mjlab_microduck.tasks  # noqa: F401
    from mjlab_microduck.tasks.soccat_rise_env_cfg import blown_up, firm_contacts, make_soccat_rise_env_cfg
    cfg = load_env_cfg("Mjlab-Velocity-Flat-SoCCat-V15-QuietArms")
    rise = make_soccat_rise_env_cfg(assist=False, strict=True)             # not firm yet: firm_contacts below does it once
    cfg.scene.entities = {**cfg.scene.entities, "robot": rise.scene.entities["robot"]}
    cfg.sim = rise.sim
    cfg = firm_contacts(cfg)
    cfg.terminations.pop("fell_over")
    cfg.terminations["blown_up"] = TerminationTermCfg(func=blown_up, time_out=False, params={})
    cfg.events["set_ground_state"] = EventTermCfg(func=reset_mixed, mode="reset", params={})
    return cfg


def widen_normalizer(student, other):
    """Give every input a spread that also covers `other` (lying poses), leaving the network's output unchanged."""
    k = other.mean.shape[1]
    m0, s0 = student.mean.clone(), student.std.clone()
    m1, s1 = m0.clone(), s0.clone()
    m1[:, :k] = (m0[:, :k] + other.mean) / 2
    s1[:, :k] = ((s0[:, :k] ** 2 + other.std ** 2) / 2 + ((m0[:, :k] - other.mean) / 2) ** 2).sqrt()
    keep = torch.arange(m0.shape[1]) >= TWIST.start                         # commands keep their scaling
    m1[:, keep], s1[:, keep] = m0[:, keep], s0[:, keep]
    lin = student.mlp[0]
    lin.bias.data += lin.weight.data @ ((m1 - m0) / (s0 + 1e-2))[0]
    lin.weight.data *= (s1 + 1e-2) / (s0 + 1e-2)
    student.mean.copy_(m1), student.std.copy_(s1)


def new_student(sd, riser):
    s = Actor(sd)
    if abs(float(s.std[0, RISE]) - 0.5) < 1e-6:       # already a three-skill network: continue it unchanged
        return s
    s.mean[0, RISE], s.std[0, RISE] = 0.0, 0.5
    s.mlp[0].weight.data[:, RISE] = 0.0
    widen_normalizer(s, riser)
    return s


class Falls:
    """Who is down, who is being asked to get up, and since when (the playground's rules)."""

    def __init__(self, n, dt, dev):
        self.n, self.dt, self.dev = n, dt, dev
        self.down, self.rise = (torch.zeros(n, dtype=torch.bool, device=dev) for _ in range(2))
        self.low, self.wait, self.t, self.up = (torch.zeros(n, device=dev) for _ in range(4))

    def reset(self, ids):
        for x in (self.down, self.rise, self.low, self.wait, self.t, self.up):
            x[ids] = 0

    def update(self, z, cos):
        """-> (fell now, got up now, try failed now)"""
        dt = self.dt
        self.low = torch.where(z < 0.075, self.low + dt, 0.0)
        fell = ~self.down & ((cos < 0.5) | (z < 0.06) | (self.low > 1.0))
        self.wait = torch.where(fell, 0.2 + 1.0 * torch.rand(self.n, device=self.dev), self.wait - dt)
        self.down |= fell
        start = self.down & ~self.rise & (self.wait <= 0)
        self.t = torch.where(start, 0.0, self.t + dt)
        self.up = torch.where(start, 0.0, self.up)
        self.rise |= start
        upright = (cos > math.cos(math.radians(25))) & (z > 0.105)
        self.up = torch.where(self.rise & upright, self.up + dt, 0.0)
        got = self.rise & (self.up > UP_S)
        failed = self.rise & ~got & (self.t > TRY_S) & (self.up == 0)
        self.rise &= ~(got | failed)
        self.down &= ~got
        self.wait = torch.where(failed, 1.0, self.wait)
        return fell, got, failed


ARM_ACT, ARM_OUT = slice(50, 54), (0.8, 0.0, 0.8, 0.0)    # last-action columns of the arms; held-out pose (pitch, roll) x 2


class Pushing:
    """Walking spells against a crate: it resists up to its friction force, also at rest, so it can hold up a leaning robot;
    it never pulls."""

    GIVE = 200.0    # N/m until the crate slides

    def __init__(self, n, dt, dev, robot, share):
        self.dt, self.dev, self.robot, self.share = dt, dev, robot, share
        z = lambda *k: torch.zeros(n, *k, device=dev)  # noqa: E731
        self.left, self.drag, self.lever, self.out, self.press, self.cmd = z(), z(), z(), z(), z(), z(3)
        self.body = [robot.body_names.index("trunk_base")]
        self.arms, self.own = torch.tensor(ARM_OUT, device=dev), z(4)

    @property
    def on(self):
        return self.left > 0

    def update(self, free):
        """free: envs that are up, walking and not sitting down. Starts spells so that about `share` of them push."""
        k = len(free)
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(k, device=self.dev)  # noqa: E731
        self.left = torch.where(free, (self.left - self.dt).clamp(min=0.0), 0.0)
        mean_s = 5.0
        new = free & ~self.on & (torch.rand(k, device=self.dev) < self.dt * self.share / (1 - self.share) / mean_s)
        self.left = torch.where(new, u(2.0, 8.0), self.left)
        self.drag = torch.where(new, u(0.2, 1.5), self.drag)           # N; the 250 g crate drags with about 0.9 N
        self.lever = torch.where(new, u(-0.03, 0.05), self.lever)      # m above the trunk's centre
        self.out = torch.where(new, (torch.rand(k, device=self.dev) < 0.5) * u(0.8, 1.1), self.out)
        c = torch.stack([u(0.12, 0.25), u(-0.04, 0.04), u(-0.4, 0.4)], 1)
        self.cmd = torch.where(new.unsqueeze(1), c, self.cmd)
        q = self.robot.data.root_link_quat_w
        yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        fwd = torch.stack([torch.cos(yaw), torch.sin(yaw)], 1)
        v = (self.robot.data.root_link_lin_vel_w[:, :2] * fwd).sum(1)
        v = torch.nan_to_num(v)
        self.press = torch.minimum((self.press + self.GIVE * self.dt * v).clamp(min=0.0), self.drag) * (self.on & ~new)
        f = -self.press
        force, torque = torch.zeros(k, 1, 3, device=self.dev), torch.zeros(k, 1, 3, device=self.dev)
        force[:, 0, :2] = f.unsqueeze(1) * fwd
        torque[:, 0, 0], torque[:, 0, 1] = -self.lever * force[:, 0, 1], self.lever * force[:, 0, 0]
        self.robot.write_external_wrench_to_sim(force, torque, body_ids=self.body)
        return v

    def student_obs(self, sobs):
        on = self.on.unsqueeze(1)
        sobs[:, TWIST] = torch.where(on, self.cmd, sobs[:, TWIST])
        sobs[:, ARM_ACT] = torch.where(on & (self.out > 0).unsqueeze(1), self.own, sobs[:, ARM_ACT])   # the policy's own output

    def arms_out(self, act):
        """The arms are held out by the runtime, whatever the policy says."""
        self.own = act[:, 12:16].clone()
        hold = (self.on & (self.out > 0)).unsqueeze(1)
        act[:, 12:16] = torch.where(hold, self.out.unsqueeze(1) * self.arms, act[:, 12:16])
        return act


def train(a):
    from mjlab.envs import ManagerBasedRlEnv

    # SoCCat's layout (docs/obs_contract.md) has a sit flag but no get-up flag: RISE points into the body pose now.
    raise SystemExit("soccat_combine_skills.py still trains with a get-up flag, which the 68-input layout does not have. "
                     "Train the get-up without a flag (the student's input says nothing, the labels stay) and convert the "
                     "teachers with scripts/soccat_convert_layout.py.")
    torch.manual_seed(a.seed)
    cfg = make_env_cfg()
    cfg.scene.num_envs, cfg.seed = a.envs, a.seed
    env = ManagerBasedRlEnv(cfg, device=a.device)
    dev, n, dt = env.device, env.num_envs, env.step_dt
    assert abs(dt - 0.02) < 1e-9, dt
    ck = load(a.init)
    walker, sitter, riser = (Actor(load(p)["actor_state_dict"]).eval() for p in (a.walker, a.sitter, a.riser))
    assert (walker.mean.shape[1], sitter.mean.shape[1], riser.mean.shape[1]) == (69, 67, 67)
    student = new_student(ck["actor_state_dict"], riser).to(dev)
    walker, sitter, riser = walker.to(dev), sitter.to(dev), riser.to(dev)
    opt = torch.optim.Adam(student.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=1e-5)

    env.reset()
    env.common_step_counter = 5500 * 24       # the walker's curricula at their end
    env.curriculum_manager.compute()
    obs = env.reset()[0]["actor"]
    sch, fl = Schedule(n, dt, dev), Falls(n, dt, dev)
    robot = env.scene["robot"]
    push = Pushing(n, dt, dev, robot, a.push_practice) if a.push_practice > 0 else None
    push_v = {}
    idx = torch.arange(n, device=dev)
    lying_env = idx % 2 == 1
    control = idx < n // 8
    clean = ~control & (idx < n // 4)
    sigma = torch.where(control | clean, 0.0, 0.1 * torch.rand(n, device=dev)).unsqueeze(1)
    end_in = torch.full((n,), 1e9, device=dev)     # seconds until a lying env that got up starts over
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def pose():
        g = robot.data.projected_gravity_b
        return (robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]), torch.nan_to_num(-g[:, 2], nan=-1.0)

    keys = ("walk", "sit", "f_walk", "f_sit", "sat", "sat_n", "up", "up_n", "err", "err_n", "got", "tries", "got_t",
            "fgot", "ftries")
    buf, stats, t0 = [], {}, time.time()
    for it in range(a.iters):
        if it % a.log_every == 0:
            stats = {g: dict.fromkeys(keys, 0.0) for g in ("student", "control")}
            push_v = {g: [0.0, 0.0, 0.0] for g in stats}
        so, la, wt = [], [], []
        with torch.no_grad():
            for _ in range(24):
                sobs = sch.student_obs(obs)
                sobs[:, RISE] = fl.rise.float()
                sobs[:, TWIST] = torch.where(fl.down.unsqueeze(1), 0.0, sobs[:, TWIST])
                if push:
                    push.student_obs(sobs)
                y = label(walker, sitter, sch, sobs, obs)          # gives the walker its own body command in SIT ...
                if fl.rise.any():
                    r = sobs[:, :67].clone()
                    r[:, TWIST], r[:, BODY] = 0.0, 0.0
                    y = torch.where(fl.rise.unsqueeze(1), riser(r), y)
                hold = fl.down & ~fl.rise
                mix = (torch.rand(n, device=dev) < 0.5) & ~clean if it < a.warm else torch.zeros_like(control)
                act = torch.where((control | mix).unsqueeze(1), y, student(sobs)) + sigma * torch.randn_like(y)
                act = torch.where(hold.unsqueeze(1), 0.0, act)
                if push:
                    act = push.arms_out(act)
                so.append(sobs), la.append(y), wt.append(torch.where(hold, 0.0, torch.where(fl.rise, a.rise_weight, 1.0)))
                o, _, term, trunc, _ = env.step(act)
                obs = o["actor"]
                z, cos = pose()
                v = robot.data.root_link_lin_vel_b
                ended = term | trunc
                was_down, t_try, from_lying = fl.down.clone(), fl.t.clone(), lying_env
                fell, got, failed = fl.update(z, cos)
                if push:
                    free = ~lying_env & ~fl.down & ~sch.sit & ~sch.rising & ~sch.halt & ~ended
                    pushing = push.on.clone()
                    ahead = push.update(free)
                    for g, m in (("student", clean), ("control", control)):
                        m = m & pushing & free
                        push_v[g][0] += ahead[m].sum().item(); push_v[g][1] += (ahead[m].abs() < 0.02).sum().item()
                        push_v[g][2] += m.sum().item()
                walking = ~(sch.sit | sch.rising | was_down)
                for g, m in (("student", clean), ("control", control)):
                    s, m = stats[g], m & ~ended
                    for k, p in (("walk", walking | sch.rising & ~was_down), ("sit", sch.sit & ~was_down)):
                        p = p & ~lying_env
                        s[k] += (m & p).sum().item() * dt / 60
                        s["f_" + k] += (m & p & fell).sum().item()
                    late = m & sch.sit & (sch.t > 2.0) & ~fl.down
                    s["sat"] += (late & (z < SAT_Z) & (z > 0.08)).sum().item(); s["sat_n"] += late.sum().item()
                    late = m & ~sch.sit & (sch.t > 2.0) & (sch.t < 4.0) & ~fl.down
                    s["up"] += (late & (z > UP_Z)).sum().item(); s["up_n"] += late.sum().item()
                    late = m & walking & ~sch.halt & (sch.t > 3.0) & (sch.left > 0) & ~fl.down & ~lying_env
                    s["err"] += ((v[:, :2] - sobs[:, TWIST][:, :2]).norm(dim=1) * late).sum().item(); s["err_n"] += late.sum().item()
                    s["got"] += (m & got & lying_env).sum().item(); s["tries"] += (m & (got | failed) & lying_env).sum().item()
                    s["fgot"] += (m & got & ~lying_env).sum().item(); s["ftries"] += (m & (got | failed) & ~lying_env).sum().item()
                    s["got_t"] += ((t_try - UP_S) * (m & got)).sum().item()
                sch.update(z)
                # down: no posture command; up again: a fresh walking / standing segment
                new = (fell | got) & ~ended
                if new.any():
                    sch.reset(new.nonzero().flatten())
                sch.left = torch.where(fl.down, 99.0, sch.left)
                sch.left = torch.where(got, 1.0 + 4.0 * torch.rand(n, device=dev), sch.left)
                end_in = torch.where(got & lying_env, 0.5 + 2.0 * torch.rand(n, device=dev), end_in - dt)
                over = (end_in <= 0) & lying_env
                env.episode_length_buf = torch.where(over, env.max_episode_length, env.episode_length_buf)
                end_in = torch.where(over | ended, 1e9, end_in)
                # hard shoves on the walking / sitting envs, about one per 12 s: about half of them end in a fall
                hit = ~lying_env & ~fl.down & ~ended & (torch.rand(n, device=dev) < dt / 12)
                ids = hit.nonzero().flatten()
                if len(ids):
                    vel = env.sim.data.qvel[ids, :6].clone()
                    ang, mag = 2 * math.pi * torch.rand(len(ids), device=dev), 0.4 + 0.8 * torch.rand(len(ids), device=dev)
                    vel[:, 0] += mag * torch.cos(ang)
                    vel[:, 1] += mag * torch.sin(ang)
                    env.sim.data.qvel[ids, :6] = vel
                ids = ended.nonzero().flatten()
                if len(ids):
                    sch.reset(ids), fl.reset(ids)
        buf.append((torch.cat(so), torch.cat(la), torch.cat(wt)))
        buf = buf[-a.keep:]
        X, Y, W = (torch.cat([b[i] for b in buf]) for i in range(3))
        ok = (torch.isfinite(X).all(1) & torch.isfinite(Y).all(1) & (W > 0)).nonzero().flatten()
        tot, rise_sq, rise_n = 0.0, 0.0, 0
        for _ in range(a.steps):
            i = ok[torch.randint(len(ok), (min(16384, len(ok)),), device=dev)]
            sq = (student(X[i]) - Y[i]).pow(2).mean(1)
            loss = (W[i] * sq).sum() / W[i].sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            m = X[i][:, RISE] > 0.5
            tot += sq[~m].mean().item(); rise_sq += sq[m].sum().item(); rise_n += int(m.sum())
        sched.step()
        if (it + 1) % a.log_every == 0:
            print(f"it {it + 1} bc_rmse walk/sit {(tot / a.steps) ** .5:.4f} get-up {(rise_sq / max(rise_n, 1)) ** .5:.4f} rad, "
                  f"get-up share {(W[ok] > 1).float().mean().item():.2f}, {(time.time() - t0) / (it + 1):.2f} s/it", flush=True)
            for g, s in stats.items():
                pc = lambda k, d: f"{100 * s[k] / max(s[d], 1):.1f}%"  # noqa: B023, E731
                print(f"   {g:8s} get-up lying {pc('got', 'tries')} of {int(s['tries'])} after falls {pc('fgot', 'ftries')} of "
                      f"{int(s['ftries'])} in {s['got_t'] / max(s['got'] + s['fgot'], 1):.2f} s | falls/min (shoved) walk "
                      f"{s['f_walk'] / max(s['walk'], 1e-6):.2f} sit {s['f_sit'] / max(s['sit'], 1e-6):.2f} | sitting {pc('sat', 'sat_n')} "
                      f"up again {pc('up', 'up_n')} | speed error {s['err'] / max(s['err_n'], 1):.3f}"
                      + (f" | pushing at {push_v[g][0] / max(push_v[g][2], 1):.3f} m/s, stuck {100 * push_v[g][1] / max(push_v[g][2], 1):.1f}%"
                         if push else ""), flush=True)
        if (it + 1) % a.save_every == 0 or it + 1 == a.iters:
            c = copy.deepcopy(ck)
            c["actor_state_dict"] = student_state_dict(student, ck["actor_state_dict"])
            torch.save(c, out / f"model_{it + 1}.pt")
    env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("init", "walker", "sitter", "riser", "to-onnx", "walker-onnx"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--rise-weight", type=float, default=3.0)
    ap.add_argument("--push-practice", type=float, default=0.0, help="share of walking time spent pushing, e.g. 0.3")
    for k, v in dict(iters=3000, envs=4096, steps=32, keep=6, warm=100, seed=1, log_every=25, save_every=250).items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=int, default=v)
    a = ap.parse_args()
    if a.to_onnx:
        to_onnx(a, {"getup_flag_obs": str(RISE)})
    else:
        train(a)
