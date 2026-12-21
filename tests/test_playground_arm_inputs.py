"""A model trained with --arm-inputs has 4 more inputs, after the regular ones: where the arms are being sent."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "playground"))
from policies import ARM_INPUTS, SPEC, OnnxVelocityPolicy, Signals  # noqa: E402


def test_arm_inputs_come_after_the_clock(tmp_path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    n = SPEC.obs_len + ARM_INPUTS
    w = np.zeros((n, 16), np.float32)
    for i in range(16):
        w[n - 16 + i, i] = 1.0                              # the model answers with its last 16 inputs
    g = helper.make_graph([helper.make_node("MatMul", ["obs", "w"], ["actions"])], "echo",
                          [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, n])],
                          [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 16])], [numpy_helper.from_array(w, "w")])
    path = tmp_path / "echo.onnx"
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), path)
    p = OnnxVelocityPolicy(path, clock_period=1.0)
    assert p.arm_inputs
    p.arm_goal = np.array([0.5, 0.1, -0.2, 0.3], np.float32)
    z = np.zeros(3, np.float32)
    out = p.act(Signals(z, np.array([0, 0, -1.0], np.float32), np.zeros(16, np.float32), np.zeros(16, np.float32), 0.02), z)
    assert np.allclose(out[-4:], p.arm_goal)                # the goal last
    assert np.allclose(out[-6:-4], [0.0, 1.0])              # the clock (phase 0) where the 68-input layout has it
