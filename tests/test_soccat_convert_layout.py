"""scripts/soccat_convert_layout.py: policies from before issue #7 -> today's 68 inputs, exactly."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import soccat_convert_layout as conv  # noqa: E402


def state_dict(n_in, n_out, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    sd = {"obs_normalizer._mean": 0.2 * r(1, n_in), "obs_normalizer._std": 0.1 + r(1, n_in).abs()}
    sd["obs_normalizer._var"] = sd["obs_normalizer._std"] ** 2
    for i, (o, k) in {0: (32, n_in), 2: (16, 32), 4: (n_out, 16)}.items():
        sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"] = 0.3 * r(o, k), 0.3 * r(o)
    return sd


def export(sd, path, meta=None):
    """The graph rsl_rl exports: Sub, Div, Gemm, Elu, ..."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper as nh

    n_in, n_out = sd["mlp.0.weight"].shape[1], sd["mlp.4.weight"].shape[0]
    init = {k: v for k, v in sd.items() if k.startswith("mlp.") or k.endswith("_mean")}
    init["div"] = sd["obs_normalizer._std"] + 1e-2
    nodes = [helper.make_node("Sub", ["obs", "obs_normalizer._mean"], ["a"]), helper.make_node("Div", ["a", "div"], ["h0"])]
    for i in (0, 2, 4):
        last = i == 4
        nodes.append(helper.make_node("Gemm", [f"h{i}", f"mlp.{i}.weight", f"mlp.{i}.bias"], ["actions" if last else f"g{i}"], transB=1))
        if not last:
            nodes.append(helper.make_node("Elu", [f"g{i}"], [f"h{i + 2}"]))
    g = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, n_in])],
                          [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, n_out])],
                          [nh.from_array(v.numpy(), k) for k, v in init.items()])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    helper.set_model_props(m, meta or {})
    onnx.save(m, str(path))


def run(path, x):
    import onnxruntime as ort
    s = ort.InferenceSession(str(path))
    return np.concatenate([s.run(None, {"obs": r[None]})[0] for r in x.astype(np.float32)])


@pytest.mark.parametrize("old_len, meta, from_vx, sit_old", [
    (69, {}, False, None), (67, {}, False, None), (69, {"sit_flag_obs": "61"}, False, 61), (67, {}, True, 54)])
def test_onnx_gives_the_same_actions(tmp_path, old_len, meta, from_vx, sit_old):
    import onnx
    export(state_dict(old_len, 16), tmp_path / "old.onnx", meta)
    conv.convert_onnx(tmp_path / "old.onnx", tmp_path / "new.onnx", from_vx)
    rng = np.random.default_rng(1)
    new, old = rng.normal(0, 0.5, (20, 68)), np.zeros((20, old_len))
    # written out by hand, not with the script's own map
    old[:, :57], old[:, 61:67] = new[:, :57], new[:, 60:66]
    if old_len == 69:
        old[:, 67:69] = new[:, 66:68]
    if sit_old is not None:
        old[:, sit_old] = new[:, 59]
    np.testing.assert_allclose(run(tmp_path / "new.onnx", new), run(tmp_path / "old.onnx", old), atol=1e-4)
    props = {p.key: p.value for p in onnx.load(str(tmp_path / "new.onnx")).metadata_props}
    assert props.get("sit_flag_obs") == ("59" if sit_old is not None else None)
    assert "posture" in props["observation_names"].split(",")


def test_a_policy_with_a_getup_flag_is_refused(tmp_path):
    export(state_dict(69, 16), tmp_path / "old.onnx", {"sit_flag_obs": "61", "getup_flag_obs": "62"})
    with pytest.raises(SystemExit, match="get up"):
        conv.convert_onnx(tmp_path / "old.onnx", tmp_path / "new.onnx")
    assert not (tmp_path / "new.onnx").exists()


def test_todays_layout_is_refused(tmp_path):
    export(state_dict(68, 16), tmp_path / "a.onnx")
    with pytest.raises(SystemExit, match="old layout"):
        conv.convert_onnx(tmp_path / "a.onnx", tmp_path / "b.onnx")


def test_checkpoint_keeps_actor_and_critic(tmp_path):
    extra = 20   # critic terms before the head block
    ck = {"actor_state_dict": state_dict(69, 16), "critic_state_dict": state_dict(extra + 12, 1, seed=1),
          "optimizer_state_dict": {"state": {1: 0}, "param_groups": []}, "iter": 9}
    torch.save(ck, tmp_path / "old.pt")
    conv.convert_pt(tmp_path / "old.pt", tmp_path / "new.pt")
    new = torch.load(tmp_path / "new.pt", weights_only=False)
    assert new["iter"] == 9 and new["optimizer_state_dict"]["state"] == {}
    x = torch.randn(8, extra + 11)
    old = torch.cat([x[:, :extra], torch.zeros(8, 4), x[:, extra + 3:]], 1)   # head 2 + sit flag 1 -> head 4
    torch.testing.assert_close(conv.mlp(new["critic_state_dict"], x), conv.mlp(ck["critic_state_dict"], old), atol=1e-4, rtol=1e-4)


def test_playground_runs_both_layouts(tmp_path):
    """The converted policy acts like the old one in the playground's own input builder."""
    from playground.policies import OnnxVelocityPolicy, Signals
    export(state_dict(69, 16), tmp_path / "old.onnx", {"sit_flag_obs": "61"})
    conv.convert_onnx(tmp_path / "old.onnx", tmp_path / "new.onnx")
    old, new = (OnnxVelocityPolicy(tmp_path / f"{n}.onnx") for n in ("old", "new"))
    assert (old.sit_obs, new.sit_obs) == (61, 59) and old.clock_period == new.clock_period
    rng = np.random.default_rng(0)
    for k in range(6):
        s = Signals(rng.normal(size=3), rng.normal(size=3), rng.normal(size=16), rng.normal(size=16), 0.02)
        cmd = np.array([0.2, 0.0, 0.3])
        a, b = old.act(s, cmd, sit=k > 2), new.act(s, cmd, sit=k > 2)
        np.testing.assert_allclose(a, b, atol=1e-3)
        old.last_action = new.last_action = np.zeros(16, np.float32)
