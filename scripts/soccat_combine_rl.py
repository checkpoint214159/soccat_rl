"""Rewards on top of the teachers (Microduck's velstand recipe, tasks/distill.py) for soccat_combine_skills.py --ppo.

Copying alone stops at the teachers' level. Here every iteration is a PPO update on rewards, then a copying pass with its own
optimizer. The walker's pull fades to --anchor-end so that rewards can move the walk away from it (Microduck: no pull at all
loses skills); sitting and getting up keep theirs. The rewards cover what the teachers are bad at: the asked speed (also
backwards), staying up when shoved, short falls, motor torque above the gear-wear limit, and many motors drawing current
at once. Being down never pays: the get-up rewards are differences (rising pays, falling costs), plus a price per fall and
per second on the floor."""
import math

import torch
from soccat_combine_walk_sit import SIT, TWIST

GEAR_NM = 0.40


def mlp(i, o, hidden=(512, 256, 128)):
    layers = []
    for h in hidden:
        layers += [torch.nn.Linear(i, h), torch.nn.ELU()]
        i = h
    return torch.nn.Sequential(*layers, torch.nn.Linear(i, o))


class Critic(torch.nn.Module):
    """Value of a state, from the simulator's noise-free observation and what the trainer knows (who is down, pushing, ...)."""

    def __init__(self, dim):
        super().__init__()
        self.net = mlp(dim, 1)
        self.register_buffer("mean", torch.zeros(dim)), self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    def seen(self, x):
        n, m, v = len(x), x.mean(0), x.var(0)
        tot = self.count + n
        d = m - self.mean
        self.var = (self.var * self.count + v * n + d ** 2 * self.count * n / tot) / tot
        self.mean, self.count = self.mean + d * n / tot, tot

    def forward(self, x):
        return self.net(((x - self.mean) / (self.var + 1e-4).sqrt()).clamp(-10, 10)).squeeze(-1)


def widen(sd, dim):
    """A saved value network for more inputs (new practice the earlier run did not have): the new ones start ignored."""
    sd = dict(sd)
    old = sd["mean"].shape[0]
    if old == dim:
        return sd
    assert old < dim, f"the saved value network has {old} inputs, this run {dim}"
    k = dim - old
    w = sd["net.0.weight"]
    sd["net.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], k, dtype=w.dtype, device=w.device)], 1)
    sd["mean"] = torch.cat([sd["mean"], torch.zeros(k, dtype=sd["mean"].dtype, device=sd["mean"].device)])
    sd["var"] = torch.cat([sd["var"], torch.ones(k, dtype=sd["var"].dtype, device=sd["var"].device)])
    return sd


class Rl:
    GAMMA, LAM, CLIP, KL, EPOCHS, BATCHES = 0.99, 0.95, 0.2, 0.01, 5, 4
    STD = (0.05, 0.2)

    def __init__(self, a, student, env, learn, saved=None):
        self.saved = saved                 # --resume: the value network and noise of an earlier --ppo run
        self.a, self.student, self.env, self.learn = a, student, env, learn.nonzero().flatten()
        self.dev, self.dt, n = env.device, env.step_dt, env.num_envs
        self.log_std = torch.nn.Parameter(torch.full((16,), math.log(0.1), device=self.dev))
        self.critic, self.lr, self.it = None, 1e-4, 0
        self.robot = env.scene["robot"]
        self.prev = dict(z=torch.zeros(n, device=self.dev), cos=torch.ones(n, device=self.dev), act=torch.zeros(n, 16, device=self.dev))
        self.fresh = torch.ones(n, dtype=torch.bool, device=self.dev)      # no difference to the last step yet
        self.roll, self.sums, self.steps = [], {}, 0

    speed_gain = 1.0                                           # per env, set by the caller each step

    @property
    def std(self):
        return self.log_std.exp().clamp(*self.STD)

    def state(self, critic_obs, sobs, *known):
        x = torch.cat([critic_obs, sobs[:, TWIST.start:SIT + 1]] + [k.float().view(len(sobs), -1) for k in known], 1)
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).clamp(-100, 100)
        if self.critic is None:
            self.critic = Critic(x.shape[1]).to(self.dev)
            if self.saved:
                self.critic.load_state_dict(widen(self.saved["critic"], x.shape[1]))
                self.log_std.data.copy_(self.saved["log_std"])
            self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=1e-3)
            self.opt = torch.optim.Adam([*self.student.parameters(), self.log_std], lr=self.lr)
        return x

    def before(self, x, sobs, act, mean):
        logp = torch.distributions.Normal(mean, self.std).log_prob(act).sum(1)
        self.now = dict(x=x, o=sobs, a=act, m=mean, logp=logp, v=self.critic(x))

    def reward(self, cmd, v, wz, z, cos, down, walking, fell, act):
        """Per step; cmd = what the student was asked for; walking = up and neither sitting nor changing posture."""
        from mjlab_microduck.tasks.soccat_power import supply_current_excess
        from mjlab_microduck.tasks.soccat_rise_env_cfg import IMPACTS, impact_excess
        a, p = self.a, self.prev
        w = walking.float()
        torque = torch.nan_to_num(self.robot.data.actuator_force, nan=0.0).abs()
        excess = supply_current_excess(self.env)              # A, all servos together
        ramp = 1.0 if a.resume else min(1.0, self.it / 500)
        zc, zp = z.clamp(0.03, 0.115), p["z"].clamp(0.03, 0.115)
        r = {
            "speed": 1.5 * self.speed_gain * w * torch.exp(-((v[:, :2] - cmd[:, :2]) ** 2).sum(1) / a.speed_tol ** 2) * self.dt,
            "turning": 1.0 * w * torch.exp(-((wz - cmd[:, 2]) ** 2) / 0.4 ** 2) * self.dt,
            "righting": 2.0 * (cos - p["cos"]),
            "rising": 15.0 * (zc - zp) * down.float(),
            "fall": -2.0 * fell.float(),                       # more than "rising" can pay back (15 x 0.055 = 0.8)
            "on_floor": -0.5 * down.float() * self.dt,
            "gears": -a.gear_weight * (0.2 + 0.8 * ramp) * (torque - GEAR_NM).clamp(min=0.0).sum(1) * self.dt,
            "amps": -a.supply_weight * (0.2 + 0.8 * ramp) * excess * self.dt,
            "impact": a.impact_weight * (0.2 + 0.8 * ramp) * self.dt * sum(
                w * impact_excess(self.env, f"{k}_floor", free) for k, (_, free, w) in IMPACTS.items()),
            "jerky": -0.05 * ((act - p["act"]) ** 2).sum(1) * self.dt,
        }
        return {k: torch.where(self.fresh, 0.0, torch.nan_to_num(x)) for k, x in r.items()}, torque

    def after(self, cmd, v, wz, z, cos, down, walking, fell, term, trunc, act):
        v, wz, z, cos = (torch.nan_to_num(q) for q in (v, wz, z, cos))
        ended = term | trunc
        self.fresh |= ended                                    # the state is already the next episode's
        parts, torque = self.reward(cmd, v, wz, z, cos, down, walking, fell & ~ended, act)
        r = sum(parts.values()).clamp(-3.0, 3.0)
        r = r + self.GAMMA * self.now["v"] * (trunc & ~term)   # cut short, not over
        self.roll.append({**self.now, "r": r, "done": ended.float()})
        i = self.learn
        for k, x in parts.items():
            self.sums[k] = self.sums.get(k, 0.0) + x[i].sum().item()
        self.sums["over_nm"] = self.sums.get("over_nm", 0.0) + (torque[i] > GEAR_NM).any(1).float().sum().item()
        self.steps += len(i)
        self.prev = dict(z=z.clone(), cos=cos.clone(), act=act.clone())
        self.fresh = ended.clone()

    def update(self, x_last):
        """One PPO update on the rollout. For the first --critic-warm iterations only the value network learns."""
        i, roll = self.learn, self.roll
        with torch.no_grad():
            nxt, adv, out = self.critic(x_last)[i], 0.0, []
            for s in reversed(roll):
                live = 1.0 - s["done"][i]
                d = s["r"][i] + self.GAMMA * nxt * live - s["v"][i]
                adv = d + self.GAMMA * self.LAM * live * adv
                out.append(adv)
                nxt = s["v"][i]
            A = torch.cat(out[::-1])
            D = {k: torch.cat([s[k][i] for s in roll]) for k in ("x", "o", "a", "m", "logp", "v")}
            R = A + D["v"]
            A = (A - A.mean()) / (A.std() + 1e-8)
            old = self.std.detach().clone()
            ok = torch.isfinite(D["o"]).all(1) & torch.isfinite(R) & torch.isfinite(D["logp"])
        self.critic.seen(D["x"])
        ok = ok.nonzero().flatten()
        vl = kl_sum = k = 0.0
        train_actor = self.it >= self.a.critic_warm
        for _ in range(self.EPOCHS):
            for b in ok[torch.randperm(len(ok), device=self.dev)].chunk(self.BATCHES):
                loss_v = torch.nn.functional.huber_loss(self.critic(D["x"][b]), R[b])
                self.opt_c.zero_grad(), loss_v.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.opt_c.step()
                vl, k = vl + loss_v.item(), k + 1
                if not train_actor:
                    continue
                m, sd = self.student(D["o"][b]), self.std
                with torch.no_grad():
                    kl = (torch.log(sd / old) + (old ** 2 + (D["m"][b] - m) ** 2) / (2 * sd ** 2) - 0.5).sum(1).mean().item()
                kl_sum += kl
                if kl > 2 * self.KL:
                    self.lr = max(1e-6, self.lr / 1.5)
                elif 0 < kl < self.KL / 2:
                    self.lr = min(3e-4, self.lr * 1.5)
                for g in self.opt.param_groups:
                    g["lr"] = self.lr
                ratio = (torch.distributions.Normal(m, sd).log_prob(D["a"][b]).sum(1) - D["logp"][b]).clamp(-10, 10).exp()
                loss = -torch.min(ratio * A[b], ratio.clamp(1 - self.CLIP, 1 + self.CLIP) * A[b]).mean() - 1e-3 * self.log_std.sum()
                self.opt.zero_grad(), loss.backward()
                torch.nn.utils.clip_grad_norm_([*self.student.parameters(), self.log_std], 1.0)
                self.opt.step()
                with torch.no_grad():
                    self.log_std.clamp_(*(math.log(x) for x in self.STD))
        self.roll, self.it = [], self.it + 1
        self.info = f"value loss {vl / max(k, 1):.4f} kl {kl_sum / max(k, 1):.4f} lr {self.lr:.1e} noise {self.std.mean().item():.3f}"

    def anchor(self):
        """The walker's pull: full while the value network warms up, then fading to --anchor-end over --anchor-fade iterations."""
        f = 1.0 if self.a.resume else min(1.0, max(0.0, (self.it - self.a.critic_warm) / max(self.a.anchor_fade, 1)))
        return 1.0 + (self.a.anchor_end - 1.0) * f

    def report(self):
        per_s = self.steps * self.dt
        s = " ".join(f"{k} {v / per_s:+.3f}" for k, v in self.sums.items() if k != "over_nm")
        tot = sum(v for k, v in self.sums.items() if k != "over_nm") / per_s
        over = 100 * self.sums["over_nm"] / self.steps
        self.sums, self.steps = {}, 0
        return f"   rewards/s total {tot:+.3f} | {s} | over {GEAR_NM} Nm {over:.1f}% of the time | anchor {self.anchor():.2f} | {self.info}"
