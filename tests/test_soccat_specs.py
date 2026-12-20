"""SoCCat robot specs (v1.4 and v1.5) and the policy-order <-> actuator-order mapping.

mjlab hands the policy its actions and joint obs in MuJoCo joint order (the body tree); SoCCat v1.4's
actuators are in servo-ID order, which differs at the arms. Everything that drives a SoCCat model outside
mjlab (infer_policy, the rehearsal, the playground) must map by joint name. CPU only, no ONNX needed.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from mjlab_microduck.robot.specs import (
    SOCCAT_DIR,
    SOCCAT_V15_DIR,
    get_spec,
    spec_from_metadata,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

MODELS = {"v1.4": SOCCAT_DIR, "v1.5": SOCCAT_V15_DIR}


def _servo_ids(model_dir: Path) -> dict[str, int]:
    robot = yaml.safe_load((model_dir / "robot.yaml").read_text())
    return {j["name"]: j["id"] for j in robot["joints"]}


@pytest.mark.parametrize("version", MODELS)
def test_spec_matches_the_model(version):
    spec = get_spec("soccat", version)
    assert spec.name == "soccat" and spec.model_version == version
    assert spec.action_len == 16
    m = mujoco.MjModel.from_xml_path(str(MODELS[version] / "scene_soccat.xml"))
    joints = [m.joint(i).name for i in range(m.njnt)
              if m.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE and not m.joint(i).name.startswith("passive_")]
    # Policy order = MuJoCo joint order (what mjlab trains with); passive tail joints excluded.
    assert list(spec.joint_names) == joints
    # Servo ids come from robot.yaml, whatever order the actuators are written in.
    ids = _servo_ids(MODELS[version])
    assert [j.servo_id for j in spec.joints] == [ids[n] for n in spec.joint_names]
    # Default pose = the STAND keyframe's ctrl, by joint name.
    key = m.key("STAND")
    stand = {m.joint(int(m.actuator_trnid[i, 0])).name: key.ctrl[i] for i in range(m.nu)}
    assert np.allclose(spec.default_pose, [stand[n] for n in spec.joint_names])


def test_v15_firmware_gain_and_lookup():
    assert get_spec("soccat").model_version == "v1.4"          # the default model
    assert get_spec("soccat@v1.5") == get_spec("soccat", "v1.5")
    assert get_spec("soccat").kp_fw == 200.0                    # XML kp 0.55
    assert get_spec("soccat@v1.5").kp_fw == 400.0               # XML kp 1.1 = XL330 factory P gain
    assert spec_from_metadata({"robot": "soccat", "robot_model_version": "v1.5"}).model_version == "v1.5"
    assert spec_from_metadata({"robot": "soccat"}).model_version == "v1.4"
    with pytest.raises(KeyError):
        get_spec("soccat@v9.9")


def test_v15_model_carries_its_version():
    from mjlab_microduck.export import _model_version_text

    m15 = mujoco.MjModel.from_xml_path(str(SOCCAT_V15_DIR / "scene_soccat.xml"))
    assert _model_version_text(m15) == "v1.5"
    tags = _robot_metadata_for(m15)
    assert tags == {"robot": "soccat", "robot_model_version": "v1.5"}


def _robot_metadata_for(m):
    from mjlab_microduck.export import _robot_metadata

    names = [m.joint(i).name for i in range(m.njnt) if m.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
    return _robot_metadata(names, m)


def test_v14_actuators_are_in_servo_id_order_not_policy_order():
    """The case the mapping exists for: if this stops holding, the mapping tests below lose their bite."""
    m = mujoco.MjModel.from_xml_path(str(SOCCAT_DIR / "scene_soccat.xml"))
    act = [m.joint(int(m.actuator_trnid[i, 0])).name for i in range(m.nu)]
    ids = _servo_ids(SOCCAT_DIR)
    assert [ids[n] for n in act] == sorted(ids[n] for n in act)
    assert act != list(get_spec("soccat").joint_names)


def dummy_onnx(path: Path, obs_len: int, action_len: int, metadata: dict[str, str] | None = None) -> Path:
    """A zero policy with the given widths (obs -> actions), shaped like an exported one."""
    import onnx
    from onnx import TensorProto, helper

    w = helper.make_tensor("w", TensorProto.FLOAT, [obs_len, action_len], [0.0] * (obs_len * action_len))
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["obs", "w"], ["actions"])], "dummy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs_len])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, action_len])], [w])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    for k, v in (metadata or {}).items():
        model.metadata_props.add(key=k, value=v)
    onnx.save(model, str(path))
    return path


@pytest.fixture(scope="module")
def v14_inference(tmp_path_factory):
    import infer_policy as ip

    spec = get_spec("soccat")
    onnx_path = dummy_onnx(tmp_path_factory.mktemp("onnx") / "walk.onnx", spec.obs_len, spec.action_len)
    m = mujoco.MjModel.from_xml_path(str(SOCCAT_DIR / "scene_soccat.xml"))
    d = mujoco.MjData(m)
    return ip.PolicyInference(m, d, walking_onnx_path=str(onnx_path), robot_spec=spec), m, d


def test_onnx_metadata_picks_the_soccat_model(tmp_path):
    from mjlab_microduck.robot.specs import spec_for_onnx

    names = ",".join(get_spec("soccat").joint_names)
    v15 = dummy_onnx(tmp_path / "a.onnx", 67, 16, {"joint_names": names, "robot": "soccat", "robot_model_version": "v1.5"})
    old = dummy_onnx(tmp_path / "b.onnx", 67, 16, {"joint_names": names})   # an export from before the tag
    assert spec_for_onnx(v15).model_version == "v1.5"
    assert spec_for_onnx(old).model_version == "v1.4"


def test_infer_policy_maps_targets_by_name(v14_inference):
    pol, m, d = v14_inference
    spec = get_spec("soccat")
    action = np.arange(1, 17, dtype=np.float32) * 0.01          # distinct per policy index
    pol.set_position_targets(pol.default_pose + action)
    for i in range(m.nu):
        name = m.joint(int(m.actuator_trnid[i, 0])).name
        k = spec.joint_names.index(name)
        assert d.ctrl[i] == pytest.approx(spec.default_pose[k] + action[k]), name


def test_infer_policy_observes_joints_in_policy_order(v14_inference):
    pol, m, d = v14_inference
    spec = get_spec("soccat")
    for k, name in enumerate(spec.joint_names):
        d.qpos[m.joint(name).qposadr[0]] = spec.default_pose[k] + 0.001 * (k + 1)
    assert np.allclose(pol.get_joint_pos_relative(), 0.001 * np.arange(1, 17), atol=1e-6)


def test_policy_index_of_actuator_is_a_permutation(v14_inference):
    pol, m, _ = v14_inference
    p = pol.policy_index_of_actuator
    assert sorted(p.tolist()) == list(range(m.nu))
    # v1.4: the arms are the only joints that move (policy 13/14 = left_shoulder_roll/right_shoulder_pitch).
    assert [i for i in range(m.nu) if p[i] != i] == [13, 14]


def test_v15_actuators_are_already_in_policy_order():
    m = mujoco.MjModel.from_xml_path(str(SOCCAT_V15_DIR / "scene_soccat.xml"))
    act = [m.joint(int(m.actuator_trnid[i, 0])).name for i in range(m.nu)]
    assert act == list(get_spec("soccat@v1.5").joint_names)
    assert all(re.match(r"passive_tail\d+_(pitch|yaw)$", m.joint(i).name)
               for i in range(m.njnt) if m.joint(i).name.startswith("passive_"))


# -- the joint lookup table (joint_map.yaml) ----------------------------------------------------------


@pytest.mark.parametrize("version", MODELS)
def test_joint_map_is_what_the_builder_writes(version):
    """The committed table is up to date with the committed XML (build_mjcf.py writes both)."""
    import importlib.util

    d = MODELS[version]
    spec_ = importlib.util.spec_from_file_location(f"build_mjcf_{version.replace('.', '')}", d / "build_mjcf.py")
    builder = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(builder)
    assert builder.build_joint_map((d / "robot_soccat.xml").read_text()) == (d / "joint_map.yaml").read_text()


@pytest.mark.parametrize("version", MODELS)
def test_joint_map_rows(version):
    from mjlab_microduck.robot.specs import load_joint_map

    rows = load_joint_map(MODELS[version])
    ids = _servo_ids(MODELS[version])
    assert sorted(r["policy"] for r in rows) == list(range(16))
    assert sorted(r["ctrl"] for r in rows) == list(range(16))
    assert all(r["servo"] == ids[r["name"]] for r in rows)
    m = mujoco.MjModel.from_xml_path(str(MODELS[version] / "scene_soccat.xml"))
    assert all(m.joint(int(m.actuator_trnid[r["ctrl"], 0])).name == r["name"] for r in rows)


@pytest.mark.parametrize("version", MODELS)
def test_to_ctrl_and_back(version):
    spec = get_spec("soccat", version)
    v = np.arange(16) * 1.0
    c = spec.to_ctrl(v)
    assert np.array_equal(spec.from_ctrl(c), v)
    for p, ci in enumerate(spec.ctrl_indices):
        assert c[ci] == v[p]


def test_stale_joint_map_is_refused(tmp_path):
    import shutil

    from mjlab_microduck.robot.specs import load_soccat_spec

    for f in ("robot_soccat.xml", "scene_soccat.xml", "robot.yaml", "joint_map.yaml"):
        shutil.copy(SOCCAT_DIR / f, tmp_path / f)
    text = (tmp_path / "joint_map.yaml").read_text()
    # swap the two arm rows' ctrl indices: the table no longer matches the XML's actuators
    text = text.replace("policy: 13, ctrl: 14", "policy: 13, ctrl: XX").replace(
        "policy: 14, ctrl: 13", "policy: 14, ctrl: 14").replace("ctrl: XX", "ctrl: 13")
    (tmp_path / "joint_map.yaml").write_text(text)
    with pytest.raises(ValueError, match="joint_map.yaml"):
        load_soccat_spec(tmp_path)
    (tmp_path / "joint_map.yaml").unlink()
    with pytest.raises(FileNotFoundError):
        load_soccat_spec(tmp_path)


def test_gears_per_model():
    assert get_spec("soccat").metal_gears is True        # v1.4 trains microduck's default mix
    assert get_spec("soccat@v1.5").metal_gears is False  # stock XL330-M288-T: plastic


# -- the command layout (issue #7): named blocks, docs/obs_contract.md ------------------------------

def test_microduck_layout_is_unchanged():
    """The daemon's 61-D contract: twist 3, head_pose 4, body_pose 6 after 48 proprioception."""
    from mjlab_microduck.robot.specs import MICRODUCK

    assert (MICRODUCK.obs_len, MICRODUCK.action_len, MICRODUCK.command_dim) == (61, 14, 13)
    assert [(b.name, b.size) for b in MICRODUCK.command] == [("twist", 3), ("head_pose", 4), ("body_pose", 6)]
    assert MICRODUCK.obs_slice("twist") == slice(48, 51)
    assert MICRODUCK.obs_slice("body_pose") == slice(55, 61)


@pytest.mark.parametrize("version", MODELS)
def test_soccat_command_blocks(version):
    from mjlab_microduck.robot.specs import SOCCAT_COMMAND_DIM

    spec = get_spec("soccat", version)
    assert spec.command_dim == SOCCAT_COMMAND_DIM and spec.obs_len == 54 + SOCCAT_COMMAND_DIM
    assert spec.obs_slice("joint_pos") == slice(6, 22)
    assert spec.obs_slice("twist") == slice(54, 57)  # every tool drives the twist here
    names = [o["name"] for o in spec.manifest_layout()["obs"]]
    assert names == ["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions",
                     *(b.name for b in spec.command)]
    with pytest.raises(KeyError):
        spec.obs_slice("nope")


def test_every_command_block_mirrors_slot_by_slot():
    from mjlab_microduck.robot.specs import MICRODUCK

    for spec in (MICRODUCK, get_spec("soccat")):
        for b in spec.command:
            assert set(b.mirror_sign) <= {1.0, -1.0}, b.name
            if b.mirror_perm is not None:
                assert sorted(b.mirror_perm) == list(range(b.size)), b.name


def test_soccat_layout_is_the_contract():
    """docs/obs_contract.md, number by number. A change here breaks every trained policy."""
    spec = get_spec("soccat")
    assert spec.obs_len == 68
    at = {b.name: (spec.obs_slice(b.name).start, spec.obs_slice(b.name).stop) for b in spec.command}
    assert at == {"twist": (54, 57), "head_pose": (57, 59), "posture": (59, 60), "body_pose": (60, 66),
                  "gait_clock": (66, 68)}


SOCCAT_TASKS = ("Mjlab-Velocity-Flat-SoCCat", "Mjlab-Velocity-Flat-SoCCat-V15-QuietArms",
                "Mjlab-SitStand-Flat-SoCCat-V15-Crouch", "Mjlab-StandUp-Flat-SoCCat-V15", "Mjlab-Rise-Flat-SoCCat-V15")


def test_every_soccat_task_observes_the_spec_blocks_in_order():
    """Each task's actor command terms are the spec's blocks, in the spec's order, and the gait clock runs.
    If a task and the spec disagree, the mirror table and the exported layout are both wrong."""
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks, load_env_cfg
    from mjlab_microduck.tasks.soccat_commands import OBS_TERMS, GaitClockCommandCfg

    tasks = [t for t in list_tasks() if "SoCCat" in t]
    assert set(SOCCAT_TASKS) <= set(tasks)
    blocks = [b.name for b in get_spec("soccat").command]
    for task in tasks:
        for play in (False, True):
            cfg = load_env_cfg(task, play=play)
            terms = cfg.observations["actor"].terms
            assert [t.params["command_name"] for t in list(terms.values())[5:]] == blocks, task
            assert list(terms)[5:] == [OBS_TERMS[b] for b in blocks], task
            assert set(OBS_TERMS.values()) <= set(cfg.observations["critic"].terms), task
            assert isinstance(cfg.commands["gait_clock"], GaitClockCommandCfg), task
            assert len(cfg.commands["head_pose"].ranges) == 2, task
