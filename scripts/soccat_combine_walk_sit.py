"""One network that walks AND sits: the quiet-arm walker and the crouch-sit policy distilled into one (DAgger).

The student drives the walking env; every state it visits is labelled by the teacher that would be in charge:
  sit flag 1 -> crouch-sit policy (its vx = 1); flag 0 but not up yet -> crouch-sit policy (vx = 0); else the walker.
Observation: SoCCat's 68-D (docs/obs_contract.md), with the sit flag in its `posture` slot; 0 = walk/stand. Teachers
from before that layout (67-D / 69-D) have to be converted first: scripts/soccat_convert_layout.py.
Same handover rules as the playground, plus sitting down straight out of a walk. 1/8 of the envs are driven by the
two teachers with that switching: the control group every student number should be compared with.

    python scripts/soccat_combine_walk_sit.py --walker W.pt --sitter S.pt --out DIR [--iters 1500 --envs 4096]
    python scripts/soccat_combine_walk_sit.py --to-onnx model.pt --walker-onnx W.onnx --out X.onnx
"""
import argparse
import copy
import time
from pathlib import Path

import torch

from mjlab_microduck.robot.specs import get_spec

SPEC = get_spec("soccat")
OBS = SPEC.obs_len
TWIST, SIT, BODY = SPEC.obs_slice("twist"), SPEC.obs_slice("posture").start, SPEC.obs_slice("body_pose")   # actor obs columns
STAND_Z, UP_Z, SAT_Z = 0.1168, 0.107, 0.099           # trunk height (m): stand, "is up", "is sitting" (sit = 0.0935)
HALT_S, MIN_RISE_S = 0.6, 0.5


class Actor(torch.nn.Module):
    """The rsl_rl actor (normalizer + ELU MLP), same state-dict names for the weights."""

    def __init__(self, sd):
        super().__init__()
        self.register_buffer("mean", sd["obs_normalizer._mean"].clone())
        self.register_buffer("std", sd["obs_normalizer._std"].clone())
        layers = []
        for i in (0, 2, 4, 6):
            w, b = sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]
            lin = torch.nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w), lin.bias.data.copy_(b)
            layers += [lin, torch.nn.ELU()]
        self.mlp = torch.nn.Sequential(*layers[:-1])

    def forward(self, obs):
        return self.mlp((obs - self.mean) / (self.std + 1e-2))   # rsl_rl EmpiricalNormalization eps


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def new_student(sd):
    """The walker, with a clean, zero-weight input for the sit flag: identical to the walker until trained."""
    s = Actor(sd)
    s.mean[0, SIT], s.std[0, SIT] = 0.0, 0.5
    s.mlp[0].weight.data[:, SIT] = 0.0
    return s


def student_state_dict(student, sd):
    out = {k: v.clone() for k, v in sd.items()}
    out["obs_normalizer._mean"], out["obs_normalizer._std"] = student.mean.cpu().clone(), student.std.cpu().clone()
    out["obs_normalizer._var"] = out["obs_normalizer._std"] ** 2
    out.update({f"mlp.{k}": v.detach().cpu().clone() for k, v in student.mlp.state_dict().items()})
    return out


class Schedule:
    """Per-env posture commands: flag, whether the robot is still rising, and what the twist slot shows."""

    def __init__(self, n, dt, dev):
        self.n, self.dt, self.dev = n, dt, dev
        z = lambda dtype=torch.float: torch.zeros(n, device=dev, dtype=dtype)  # noqa: E731
        self.sit, self.rising, self.halt, self.stand, self.show = (z(torch.bool) for _ in range(5))
        self.left, self.t = z(), z()      # seconds left in the segment, seconds since the last flag change
        self.reset(torch.arange(n, device=dev))

    def _u(self, k, lo, hi):
        return lo + (hi - lo) * torch.rand(k, device=self.dev)

    def reset(self, ids):
        k = len(ids)
        for x in (self.sit, self.rising, self.halt):
            x[ids] = False
        self.stand[ids] = torch.rand(k, device=self.dev) < 0.15
        self.left[ids], self.t[ids] = self._u(k, 1.0, 5.0), 99.0

    def update(self, z):
        self.left -= self.dt
        self.t += self.dt
        self.rising &= ~((z > UP_Z) & (self.t > MIN_RISE_S))
        done = self.left <= 0
        r = torch.rand(self.n, device=self.dev)
        go_sit = done & ~self.sit & ~self.halt & ~self.rising & (r < 0.6)
        halted = done & self.halt
        direct = go_sit & (torch.rand(self.n, device=self.dev) < 0.5)
        self.halt |= go_sit & ~direct
        self.left[go_sit & ~direct] = HALT_S
        down = direct | halted
        up = done & self.sit
        other = done & ~go_sit & ~halted & ~up
        self.halt &= ~halted
        self.sit = (self.sit | down) & ~up
        self.rising |= up
        self.rising &= ~down
        self.t[down | up] = 0.0
        self.left[down] = self._u(self.n, 1.0, 6.0)[down]
        self.left[up | other] = self._u(self.n, 2.5, 8.0)[up | other]
        self.stand[up | other] = (torch.rand(self.n, device=self.dev) < 0.15)[up | other]
        self.show[down] = (torch.rand(self.n, device=self.dev) < 0.2)[down]   # a leftover walk command while sitting

    def student_obs(self, obs):
        o = obs.clone()
        hide = self.halt | (self.sit & ~self.show) | (self.stand & ~self.sit)
        o[:, TWIST] = torch.where(hide.unsqueeze(1), 0.0, o[:, TWIST])
        o[:, SIT] = self.sit.float()
        return o


def check_width(**teachers):
    for name, t in teachers.items():
        if t.mean.shape[1] != OBS:
            raise SystemExit(f"--{name} has {t.mean.shape[1]} inputs, the layout has {OBS}: convert it first with "
                             "scripts/soccat_convert_layout.py")


def label(walker, sitter, sch, sobs, obs):
    w = sobs.clone()
    w[:, SIT] = obs[:, SIT]                  # the walker sees what it was trained on
    s = sobs.clone()                         # with the sit flag
    s[:, TWIST] = 0.0
    s[:, BODY] = 0.0
    return torch.where((sch.sit | sch.rising).unsqueeze(1), sitter(s), walker(w))


def train(a):
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    torch.manual_seed(a.seed)
    cfg = load_env_cfg("Mjlab-Velocity-Flat-SoCCat-V15-QuietArms")
    cfg.scene.num_envs, cfg.seed = a.envs, a.seed
    env = ManagerBasedRlEnv(cfg, device=a.device)
    dev, n = env.device, env.num_envs
    ck = load(a.walker)
    wsd = ck["actor_state_dict"]
    walker = Actor(wsd).to(dev).eval()
    sitter = Actor(load(a.sitter)["actor_state_dict"]).to(dev).eval()
    check_width(walker=walker, sitter=sitter)
    student = new_student(wsd).to(dev)
    opt = torch.optim.Adam(student.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=1e-5)

    env.reset()
    env.common_step_counter = 5500 * 24       # every curriculum at its end
    env.curriculum_manager.compute()
    obs = env.reset()[0]["actor"]
    sch = Schedule(n, env.step_dt, dev)
    robot = env.scene["robot"]
    zpos = lambda: robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]  # noqa: E731
    control = torch.arange(n, device=dev) < n // 8
    clean = ~control & (torch.arange(n, device=dev) < n // 4)         # student without action noise: the one to judge
    sigma = torch.where(control | clean, 0.0, 0.1 * torch.rand(n, device=dev)).unsqueeze(1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    buf, stats, t0 = [], None, time.time()
    for it in range(a.iters):
        if it % a.log_every == 0:
            stats = {g: dict(walk=0., sit=0., rise=0., f_walk=0., f_sit=0., f_rise=0., sat=0., sat_n=0., up=0., up_n=0.,
                             err=0., err_n=0.) for g in ("student", "control")}
        so, la = [], []
        with torch.no_grad():
            for _ in range(24):
                sobs = sch.student_obs(obs)
                y = label(walker, sitter, sch, sobs, obs)
                drive = control | ((torch.rand(n, device=dev) < 0.5) & ~clean if it < a.warm else False)
                act = torch.where(drive.unsqueeze(1), y, student(sobs)) + sigma * torch.randn_like(y)
                so.append(sobs), la.append(y)
                o, _, term, trunc, _ = env.step(act)
                obs = o["actor"]
                z, v = zpos(), robot.data.root_link_lin_vel_b
                for g, m in (("student", clean), ("control", control)):
                    s = stats[g]
                    phase = {"sit": sch.sit, "rise": sch.rising, "walk": ~(sch.sit | sch.rising)}
                    for k, p in phase.items():
                        s[k] += (m & p).sum().item() * env.step_dt / 60
                        s["f_" + k] += (m & p & term).sum().item()
                    late = m & sch.sit & (sch.t > 2.0) & ~term
                    s["sat"] += (late & (z < SAT_Z) & (z > 0.08)).sum().item(); s["sat_n"] += late.sum().item()
                    late = m & ~sch.sit & (sch.t > 2.0) & (sch.t < 4.0) & ~term
                    s["up"] += (late & (z > UP_Z)).sum().item(); s["up_n"] += late.sum().item()
                    late = m & phase["walk"] & ~sch.halt & (sch.t > 3.0) & ~term
                    s["err"] += ((v[:, :2] - sobs[:, TWIST][:, :2]).norm(dim=1) * late).sum().item(); s["err_n"] += late.sum().item()
                sch.update(z)
                ids = (term | trunc).nonzero().flatten()
                if len(ids):
                    sch.reset(ids)
        buf.append((torch.cat(so), torch.cat(la)))
        buf = buf[-a.keep:]
        X, Y = torch.cat([b[0] for b in buf]), torch.cat([b[1] for b in buf])
        ok = torch.isfinite(X).all(1) & torch.isfinite(Y).all(1)
        X, Y = X[ok], Y[ok]
        loss_sum = 0.0
        for _ in range(a.steps):
            i = torch.randint(len(X), (min(16384, len(X)),), device=dev)
            loss = (student(X[i]) - Y[i]).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            loss_sum += loss.item()
        sched.step()
        if (it + 1) % a.log_every == 0:
            print(f"it {it + 1} bc_rmse {(loss_sum / a.steps) ** .5:.4f} rad {(time.time() - t0) / (it + 1):.2f} s/it", flush=True)
            for g, s in stats.items():
                r = " ".join(f"{k} {s['f_' + k] / max(s[k], 1e-6):.2f}" for k in ("walk", "sit", "rise"))
                print(f"   {g:8s} falls/min: {r} | sitting {100 * s['sat'] / max(s['sat_n'], 1):.1f}% up again "
                      f"{100 * s['up'] / max(s['up_n'], 1):.1f}% | speed error {s['err'] / max(s['err_n'], 1):.3f} m/s", flush=True)
        if (it + 1) % a.save_every == 0 or it + 1 == a.iters:
            c = copy.deepcopy(ck)
            c["actor_state_dict"] = student_state_dict(student, wsd)
            c["optimizer_state_dict"]["state"] = {}
            torch.save(c, out / f"model_{it + 1}.pt")
    env.close()


def to_onnx(a, extra=None):
    """The walker's ONNX with the student's weights in it (same graph, plus a note on the sit flag)."""
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper as nh
    sd = load(a.to_onnx)["actor_state_dict"]
    m = onnx.load(a.walker_onnx)
    div = next(x.input[1] for x in m.graph.node if x.op_type == "Div")
    for t in m.graph.initializer:
        v = sd["obs_normalizer._std"] + 1e-2 if t.name == div else sd[t.name]
        t.CopyFrom(nh.from_array(v.numpy(), t.name))
    width = int(sd["obs_normalizer._mean"].shape[-1])       # more than OBS: trained with --arm-inputs
    if width != OBS:
        for d in (m.graph.input[0].type.tensor_type.shape.dim[-1],):
            d.dim_value = width
        del m.graph.value_info[:]                          # shapes inferred anew
    meta = {p.key: p.value for p in m.metadata_props}
    meta.update(run_path=str(a.to_onnx), sit_flag_obs=str(SIT), **(extra or {}))
    onnx.helper.set_model_props(m, meta)
    onnx.save(m, a.out)
    x = torch.randn(1, width)
    got = ort.InferenceSession(a.out).run(None, {m.graph.input[0].name: x.numpy()})[0]
    err = abs(got - Actor(sd)(x).detach().numpy()).max()
    assert err < 1e-4, err
    print("wrote", a.out, "| max difference to the checkpoint", float(err))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("walker", "sitter", "to-onnx", "walker-onnx"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--lr", type=float, default=5e-4)
    for k, v in dict(iters=1500, envs=4096, steps=24, keep=6, warm=50, seed=1, log_every=25, save_every=250).items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=int, default=v)
    a = ap.parse_args()
    to_onnx(a) if a.to_onnx else train(a)
