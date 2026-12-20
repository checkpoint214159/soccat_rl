#!/usr/bin/env python3
"""Convert a SoCCat policy from the layout before issue #7 to today's 68 inputs (docs/obs_contract.md).

    python scripts/soccat_convert_layout.py old.onnx new.onnx
    python scripts/soccat_convert_layout.py model_5498.pt model_5498_68.pt
    python scripts/soccat_convert_layout.py sit-crouch.onnx sit.onnx --sit-from-vx     # the separate sit/stand policies

Nothing is retrained: the first layer's input columns are moved, and the new policy gives the old one's output
for the same sensing and commands. Columns, old (67, or 69 with the gait clock) -> new (68):

    0-56  sensing, twist                    -> the same
    57-60 head_pose, Microduck's 4 slots    -> dropped, read as 0 (what every SoCCat runtime fed them)
    61-66 body_pose                         -> 60-65
    67-68 gait clock                        -> 66-67 (a 67-input policy ignores the clock)
    the sit flag (61 in a combined policy, 54 in a separate sit/stand one) -> 59; its old slot is then ignored

A policy that must be told when to get up (`getup_flag_obs`, e.g. v15-all-in-one) has no place in the layout and
is refused. The sit flag of a combined .pt is not recorded in the file: pass --sit-col 61.

A .pt keeps its critic when it is a walker's (the critic reads the same command blocks), so training can continue
from it; the optimizer state is cleared. With a sit flag the critic is dropped: use the file as a teacher or export it.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mjlab_microduck.robot.specs import SOCCAT_LEGACY_OBS_LENS, get_spec  # noqa: E402

SPEC = get_spec("soccat")
NEW = SPEC.obs_len
TWIST, HEAD, SIT, BODY, CLOCK = (SPEC.obs_slice(n) for n in ("twist", "head_pose", "posture", "body_pose", "gait_clock"))
OLD_BODY, OLD_CLOCK = slice(61, 67), slice(67, 69)
OBS_NAMES = "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command,head_command,posture,body_command,gait_clock"


def column_map(old_len: int, sit_col: int | None) -> dict[int, int]:
    """{new column: old column}. New columns that are missing have no input in the old policy."""
    if old_len not in SOCCAT_LEGACY_OBS_LENS:
        raise SystemExit(f"{old_len} inputs: expected a policy of the old layout ({' or '.join(map(str, SOCCAT_LEGACY_OBS_LENS))})")
    m = {i: i for i in range(TWIST.stop)}
    m.update(zip(range(BODY.start, BODY.stop), range(OLD_BODY.start, OLD_BODY.stop)))
    if old_len == 69:
        m.update(zip(range(CLOCK.start, CLOCK.stop), range(OLD_CLOCK.start, OLD_CLOCK.stop)))
    if sit_col is not None:
        m = {new: old for new, old in m.items() if old != sit_col}
        m[SIT.start] = sit_col
    return m


def convert_first_layer(mean, std, w, b, m: dict[int, int], new_len: int):
    """Move the columns of (x - mean) / std @ w.T + b. An old column without a new one is fixed at input 0: what it
    added at 0 goes into the bias. A new column without an old one gets zero weight."""
    n_mean, n_std, n_w = np.zeros(new_len, mean.dtype), np.ones(new_len, std.dtype), np.zeros((w.shape[0], new_len), w.dtype)
    for new, old in m.items():
        n_mean[new], n_std[new], n_w[:, new] = mean[old], std[old], w[:, old]
    gone = sorted(set(range(len(mean))) - set(m.values()))
    return n_mean, n_std, n_w, b + w[:, gone] @ (-mean[gone] / std[gone])


def to_old(x: np.ndarray, m: dict[int, int], old_len: int) -> np.ndarray:
    """The old policy's input for the new layout's input `x`."""
    out = np.zeros((len(x), old_len), np.float32)
    for new, old in m.items():
        out[:, old] = x[:, new]
    return out


def convert_onnx(src: Path, dst: Path, sit_from_vx: bool = False) -> dict[int, int]:
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper as nh

    model = onnx.load(str(src))
    g, meta = model.graph, {p.key: p.value for p in model.metadata_props}
    if meta.get("getup_flag_obs"):
        raise SystemExit(f"{src.name}: it must be told when to get up (getup_flag_obs); today's layout has no such input")
    sit_col = int(meta["sit_flag_obs"]) if meta.get("sit_flag_obs") else (TWIST.start if sit_from_vx else None)
    init = {t.name: t for t in g.initializer}
    sub, div, gemm = (next(n for n in g.node if n.op_type == t) for t in ("Sub", "Div", "Gemm"))
    names = [sub.input[1], div.input[1], gemm.input[1], gemm.input[2]]
    mean, std, w, b = (nh.to_array(init[n]) for n in names)
    old_len = w.shape[1]
    m = column_map(old_len, sit_col)
    n_mean, n_std, n_w, n_b = convert_first_layer(mean.reshape(-1), std.reshape(-1), w, b, m, NEW)
    for name, v in zip(names, (n_mean[None], n_std[None], n_w, n_b)):
        init[name].CopyFrom(nh.from_array(v.astype(np.float32), name))
    g.input[0].type.tensor_type.shape.dim[-1].dim_value = NEW
    del g.value_info[:]  # shapes of the old width
    meta.update(observation_names=OBS_NAMES, converted_from_obs_len=str(old_len))
    if sit_col is not None:
        meta["sit_flag_obs"] = str(SIT.start)
    onnx.helper.set_model_props(model, meta)
    onnx.checker.check_model(model)

    x = check_inputs()
    run = lambda p, v: np.concatenate([p.run(None, {p.get_inputs()[0].name: r[None]})[0] for r in v])  # noqa: E731
    old, new = ort.InferenceSession(str(src)), ort.InferenceSession(model.SerializeToString())
    report(np.abs(run(new, x) - run(old, to_old(x, m, old_len))).max())
    onnx.save(model, str(dst))
    return m


def convert_pt(src: Path, dst: Path, sit_col: int | None = None) -> dict[int, int]:
    import torch

    ck = torch.load(src, map_location="cpu", weights_only=False)
    actor = ck["actor_state_dict"]
    old_len = actor["mlp.0.weight"].shape[1]
    m = column_map(old_len, sit_col)
    x = check_inputs()
    before = mlp(actor, torch.from_numpy(to_old(x, m, old_len)))
    convert_state_dict(actor, m, NEW)
    report(float((mlp(actor, torch.from_numpy(x)) - before).abs().max()))

    critic = ck.get("critic_state_dict") or {}
    if sit_col is not None:
        ck.pop("critic_state_dict", None)
    elif critic:
        # The critic ends with the same blocks: head 4, body 6, (clock 2) -> head 2, sit flag, body 6, clock 2.
        c_old = critic["mlp.0.weight"].shape[1]
        tail = old_len - HEAD.start
        c_head = c_old - tail
        cm = {i: i for i in range(c_head)}
        cm.update({c_head + n - HEAD.start: c_head + o - HEAD.start for n, o in m.items() if n >= HEAD.start})
        convert_state_dict(critic, cm, c_head + NEW - HEAD.start)
    if ck.get("optimizer_state_dict"):
        ck["optimizer_state_dict"]["state"] = {}
    torch.save(ck, dst)
    return m


def convert_state_dict(sd, m, new_len):
    import torch

    eps = 1e-2  # rsl_rl's EmpiricalNormalization: (x - mean) / (std + eps)
    t = lambda v, like: torch.from_numpy(np.ascontiguousarray(v)).to(like.dtype)  # noqa: E731
    mean, std = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]
    n_mean, n_std, n_w, n_b = convert_first_layer(
        mean.double().numpy().reshape(-1), std.double().numpy().reshape(-1) + eps,
        sd["mlp.0.weight"].double().numpy(), sd["mlp.0.bias"].double().numpy(), m, new_len)
    sd["obs_normalizer._mean"], sd["obs_normalizer._std"] = t(n_mean[None], mean), t(n_std[None] - eps, std)
    sd["obs_normalizer._var"] = sd["obs_normalizer._std"] ** 2
    sd["mlp.0.weight"], sd["mlp.0.bias"] = t(n_w, sd["mlp.0.weight"]), t(n_b, sd["mlp.0.bias"])


def mlp(sd, x):
    import torch

    h = (x - sd["obs_normalizer._mean"]) / (sd["obs_normalizer._std"] + 1e-2)
    layers = sorted(int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight"))
    for i in layers:
        h = h @ sd[f"mlp.{i}.weight"].T + sd[f"mlp.{i}.bias"]
        h = torch.nn.functional.elu(h) if i != layers[-1] else h
    return h


def check_inputs() -> np.ndarray:
    """Plausible inputs of the new layout; head slots at random too (the converted policy must ignore them)."""
    x = np.random.default_rng(0).normal(0, 0.3, (256, NEW)).astype(np.float32)
    x[:, SIT] = np.arange(256)[:, None] % 2
    return x


def report(err: float) -> None:
    print(f"max |new - old| output: {err:.1e} rad")
    if not err < 1e-3:
        raise SystemExit("the converted policy does not reproduce the old one; nothing written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--sit-from-vx", action="store_true", help="a separate sit/stand policy: its sit flag was the forward speed")
    ap.add_argument("--sit-col", type=int, choices=(54, 61), help=".pt only: the old sit flag column (61 = combined policy)")
    a = ap.parse_args()
    if a.src.suffix == ".pt":
        convert_pt(a.src, a.dst, TWIST.start if a.sit_from_vx else a.sit_col)
    else:
        convert_onnx(a.src, a.dst, a.sit_from_vx)
    print("wrote", a.dst)
