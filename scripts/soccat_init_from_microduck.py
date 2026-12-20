"""Start a SoCCat policy from a trained microduck policy (warm start across robots).

Copies a microduck actor (ONNX: obs normalizer + 61-512-256-128-14 ELU MLP, as microduck's policy set ships)
into a SoCCat rsl_rl checkpoint of the same architecture (68 -> 16), joint by joint:

    SoCCat legs 0-4 / 5-9  <- microduck legs 0-4 / 9-13 (same joints, same axes and signs)
    SoCCat neck_yaw (10)   <- microduck head_yaw (7)
    SoCCat head_pitch (11) <- microduck head_pitch (6)
    SoCCat arms (12-15)    <- nothing: zero input weights, zero output (the arms hold their rest pose)
    microduck neck_pitch, head_roll: dropped (their inputs and commands read as their normalizer mean)
    SoCCat commands: twist and body pose as microduck's; sit flag and gait clock: ignored (zero weights)

The two robots' default poses differ (microduck hip roll +-0.087, head pitch 0.349); those offsets are folded
into the normalizer means (joint position and last-action inputs) and the output biases, so for every mapped
joint the SoCCat network commands exactly the absolute target microduck's would. The check at the end
verifies that on random observations.

The critic, optimizer and iteration count come from the SoCCat checkpoint given as --template (any checkpoint
of the target task, e.g. model_0.pt of a 1-iteration run); the optimizer state is cleared and the iteration
reset to 0. Train from the result with MICRODUCK_WARM_START=1 and --agent.resume (curricula restart at 0).

    python scripts/soccat_init_from_microduck.py --onnx alpha_stand.onnx --template logs/.../model_0.pt \
        --out logs/rsl_rl/soccat_v15_standup/<run>/model_0.pt --std 0.5
"""

import argparse

import numpy as np
import onnx
import torch
from onnx import numpy_helper

from mjlab_microduck.robot.specs import get_spec

MD_DEF = np.array([0.0, -0.087, -0.458, -0.005, 0.453, 0.349, 0.349, 0.0, 0.0, 0.0, 0.087, 0.458, 0.005, -0.453])
SC_DEF = np.array([0.0, 0.0, -0.4579, -0.0049, 0.453, 0.0, 0.0, 0.4579, 0.0049, -0.453, 0, 0, 0, 0, 0, 0])
SC_FROM_MD = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 9, 6: 10, 7: 11, 8: 12, 9: 13, 10: 7, 11: 6}
NJ_MD, NJ_SC = 14, 16
MD, SC = get_spec("microduck"), get_spec("soccat")
N_SC = SC.obs_len
# obs layout: ang_vel 3, gravity 3, joint pos N, joint vel N, last action N, command blocks (robot/specs.py)
def _blocks(n):
    return {"pos": 6, "vel": 6 + n, "act": 6 + 2 * n}


def load_onnx_actor(path):
    w = {t.name: numpy_helper.to_array(t) for t in onnx.load(path).graph.initializer}
    mean = w["obs_normalizer._mean"].reshape(-1)
    std = w.get("obs_normalizer._std")
    if std is None:  # Div by a constant named otherwise
        std = next(v for k, v in w.items() if v.shape == w["obs_normalizer._mean"].shape and k != "obs_normalizer._mean")
    layers = [(w[f"mlp.{i}.weight"], w[f"mlp.{i}.bias"]) for i in (0, 2, 4, 6)]
    return mean, std.reshape(-1), layers


def convert(onnx_path, template_path, out_path, std_init):
    mean, std, layers = load_onnx_actor(onnx_path)
    assert mean.shape == (61,) and layers[-1][0].shape == (NJ_MD, 128), "expects a 61-D, 14-joint microduck actor"
    ck = torch.load(template_path, map_location="cpu", weights_only=False)
    a = ck["actor_state_dict"]
    assert a["mlp.0.weight"].shape == (512, N_SC) and a["mlp.6.weight"].shape == (NJ_SC, 128), f"expects a {N_SC}-D, 16-joint SoCCat actor"

    md, sc = _blocks(NJ_MD), _blocks(NJ_SC)
    col = {i: i for i in range(6)}  # SoCCat input column -> microduck input column
    off = np.zeros(N_SC)            # x_md = x_sc + off (default-pose offsets)
    for s, m in SC_FROM_MD.items():
        c = SC_DEF[s] - MD_DEF[m]
        col[sc["pos"] + s], off[sc["pos"] + s] = md["pos"] + m, c
        col[sc["vel"] + s] = md["vel"] + m
        col[sc["act"] + s], off[sc["act"] + s] = md["act"] + m, c
    for block in ("twist", "body_pose"):
        s, m = SC.obs_slice(block), MD.obs_slice(block)
        col.update(zip(range(s.start, s.stop), range(m.start, m.stop)))
    s, m = SC.obs_slice("head_pose").start, MD.obs_slice("head_pose").start
    col[s], col[s + 1] = m + 2, m + 1   # neck_yaw <- head_yaw, head_pitch <- head_pitch (offsets from the default pose)

    W0 = np.zeros((512, N_SC)); n_mean = np.zeros(N_SC); n_std = np.ones(N_SC)
    for s, m in col.items():
        W0[:, s] = layers[0][0][:, m]
        n_mean[s] = mean[m] - off[s]
        n_std[s] = std[m]
    W3 = np.zeros((NJ_SC, 128)); b3 = np.zeros(NJ_SC)
    for s, m in SC_FROM_MD.items():  # a_sc = target - SC_DEF = a_md + MD_DEF - SC_DEF
        W3[s], b3[s] = layers[3][0][m], layers[3][1][m] - (SC_DEF[s] - MD_DEF[m])

    t = lambda x: torch.tensor(np.asarray(x), dtype=a["mlp.0.weight"].dtype)
    a["obs_normalizer._mean"] = t(n_mean[None]); a["obs_normalizer._std"] = t(n_std[None])
    a["obs_normalizer._var"] = t(n_std[None] ** 2); a["obs_normalizer.count"] = torch.tensor(1e6)
    a["mlp.0.weight"], a["mlp.0.bias"] = t(W0), t(layers[0][1])
    a["mlp.2.weight"], a["mlp.2.bias"] = t(layers[1][0]), t(layers[1][1])
    a["mlp.4.weight"], a["mlp.4.bias"] = t(layers[2][0]), t(layers[2][1])
    a["mlp.6.weight"], a["mlp.6.bias"] = t(W3), t(b3)
    a["distribution.std_param"] = torch.full_like(a["distribution.std_param"], std_init)
    ck["optimizer_state_dict"]["state"] = {}
    ck["iter"] = 0
    torch.save(ck, out_path)

    # Check: SoCCat net on SoCCat obs == microduck ONNX on the mapped microduck obs, as absolute joint targets.
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path)
    rng = np.random.default_rng(0)
    x_sc = rng.normal(0, 0.3, (256, N_SC)).astype(np.float32)
    x_md = np.zeros((256, 61), np.float32)
    for s, m in col.items():
        x_md[:, m] = x_sc[:, s] + off[s]
    for m in (5, 8):  # microduck neck_pitch, head_roll: SoCCat has none -> their mean
        for blk in ("pos", "vel", "act"):
            x_md[:, md[blk] + m] = mean[md[blk] + m]
    for m in (MD.obs_slice("head_pose").start, MD.obs_slice("head_pose").start + 3):   # and their commands
        x_md[:, m] = mean[m]
    y_md = np.concatenate([sess.run(None, {sess.get_inputs()[0].name: x_md[i:i + 1]})[0] for i in range(len(x_md))])

    def actor(x):
        h = (torch.tensor(x) - a["obs_normalizer._mean"]) / a["obs_normalizer._std"]
        for i in (0, 2, 4):
            h = torch.nn.functional.elu(h @ a[f"mlp.{i}.weight"].T + a[f"mlp.{i}.bias"])
        return (h @ a["mlp.6.weight"].T + a["mlp.6.bias"]).detach().numpy()
    y_sc = actor(x_sc)
    err = max(abs((y_sc[:, s] + SC_DEF[s]) - (y_md[:, m] + MD_DEF[m])).max() for s, m in SC_FROM_MD.items())
    arms = abs(y_sc[:, 12:]).max()
    print(f"wrote {out_path}: max |target difference| on mapped joints {err:.2e} rad, arms {arms:.1e}")
    assert err < 1e-4 and arms == 0.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--template", required=True, help="a SoCCat checkpoint of the target task (same architecture)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--std", type=float, default=0.5, help="initial action noise std (microduck tasks start at 1.0)")
    args = ap.parse_args()
    convert(args.onnx, args.template, args.out, args.std)
