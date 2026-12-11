"""scripts/eval_policy.py: policy replica, env stripping and report writers (CPU only)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("eval_policy", ROOT / "scripts" / "eval_policy.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def _tiny_onnx(path: Path, obs=61, act=14, hidden=8):
    """An exported-actor-shaped graph: (x - mean) / std -> Gemm -> Elu -> Gemm."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(1)
    inits = [numpy_helper.from_array(a.astype(np.float32), n) for n, a in [
        ("mean", rng.normal(size=obs)), ("std", rng.uniform(0.5, 2.0, size=obs)),
        ("w1", rng.normal(size=(hidden, obs))), ("b1", rng.normal(size=hidden)),
        ("w2", rng.normal(size=(act, hidden))), ("b2", rng.normal(size=act))]]
    nodes = [helper.make_node("Sub", ["obs", "mean"], ["a"]), helper.make_node("Div", ["a", "std"], ["b"]),
             helper.make_node("Gemm", ["b", "w1", "b1"], ["c"], transB=1), helper.make_node("Elu", ["c"], ["d"]),
             helper.make_node("Gemm", ["d", "w2", "b2"], ["actions"], transB=1)]
    g = helper.make_graph(nodes, "actor", [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs])],
                          [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, act])], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.metadata_props.add(key="task_id", value="Mjlab-Velocity-Flat-MicroDuck")
    onnx.save(m, str(path))


def test_replica_matches_onnxruntime(tmp_path):
    import torch
    p = tmp_path / "actor.onnx"
    _tiny_onnx(p)
    pol = ev.OnnxPolicy(p, "cpu")
    assert pol.replica and pol.max_diff < 1e-4  # same bound eval_policy enforces
    x = torch.randn(32, 61)
    y = pol(x)
    assert y.shape == (32, 14)
    pol.replica = False  # onnxruntime fallback gives the same numbers
    assert torch.allclose(pol(x), y, atol=1e-4)


def test_provenance_reads_metadata(tmp_path):
    p = tmp_path / "actor.onnx"
    _tiny_onnx(p)
    prov = ev.onnx_provenance(p)
    assert prov["metadata"]["task_id"] == "Mjlab-Velocity-Flat-MicroDuck"
    assert prov["inputs"] == [[1, 61]] and len(prov["sha256"]) == 64


def test_resolve_pack_spec(tmp_path):
    (tmp_path / "pack").mkdir()
    (tmp_path / "pack" / "walk.onnx").write_bytes(b"x")
    assert ev.resolve_policy("pack:pack/walk.onnx", tmp_path) == tmp_path / "pack" / "walk.onnx"
    with pytest.raises(SystemExit):
        ev.resolve_policy("pack:pack/missing.onnx", tmp_path)


def test_suite_file_is_complete():
    import yaml
    s = yaml.safe_load(ev.DEFAULT_SUITE.read_text())
    assert set(ev.ALL_BATTERIES) <= set(s["batteries"])
    assert all(len(v) == 3 for v in s["batteries"]["tracking"]["groups"].values())
    assert all(len(v) == 6 for v in s["batteries"]["stand"]["groups"].values())
    assert all(len(v) == 3 for v in s["batteries"]["rise"]["families"].values())
    q = ev.quick(s)
    assert q["batteries"]["tracking"]["seconds"] <= 3


def _fake_results():
    tr = {"stand": dict(cmd=[0, 0, 0], err_xy=0.01, err_wz=0.02, fell_pct=0.0, power_w=0.3, clearance_mm=float("nan")),
          "fwd 0.2": dict(cmd=[0.2, 0, 0], vx=0.15, err_xy=0.08, err_wz=0.1, fell_pct=0.0, power_w=0.8, clearance_mm=12.0)}
    return {"meta": dict(created="t", suite_name="microduck", suite_sha256="ab" * 32, dr="train", envs_per_group=2, seed=0,
                         commit="abc", task="T"),
            "policies": {"a": {"provenance": {"sha256": "0" * 64, "metadata": {}},
                               "batteries": {"tracking": tr, "drift": {"straight": dict(side_m=0.5, heading_deg=-12.0)}}}}}


def test_headline_uses_moving_groups_only():
    row = ev.headline(_fake_results())[0]
    assert row["xy_err"] == pytest.approx(0.08)  # the stand group is excluded
    assert row["drift_side_m"] == 0.5


def test_writers_produce_all_files(tmp_path):
    ev.write_outputs(_fake_results(), tmp_path)
    for f in ("results.json", "results.md", "results.csv", "report.html"):
        assert (tmp_path / f).stat().st_size > 0
    assert json.loads((tmp_path / "results.json").read_text())["policies"]["a"]
    html = (tmp_path / "report.html").read_text()
    assert "<table>" in html and "fwd 0.2" in html


@pytest.mark.parametrize("dr", ["train", "nominal"])
def test_build_env_strips_disturbances(dr):
    env = ev.build_env("Mjlab-Velocity-Flat-MicroDuck", 2, "cpu", 0, dr)
    try:
        names = {t for terms in env.event_manager.active_terms.values() for t in terms}  # {mode: [names]}
        assert "push_robot" not in names
        assert "expand_bam_friction_fields" in names  # BAM needs it in every mode
        assert ("randomize_com" in names) == (dr == "train")
        assert not env.cfg.terminations
        env.reset()  # curricula referencing removed events must be gone too
    finally:
        env.close()
