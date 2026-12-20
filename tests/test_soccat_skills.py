"""SoCCat v1.5 skill tasks: ground-contact model, task cfgs, microduck -> SoCCat weight transfer."""

from pathlib import Path

import mujoco
import pytest

import mjlab_microduck.tasks  # noqa: F401  (first: registers the tasks once)
from mjlab_microduck.robot import soccat_v15_constants as C


def _ground_model():
    spec = C.get_soccat_v15_spec()
    for c in C.SOCCAT_V15_GROUND_ROBOT_CFG.collisions:
        c.edit_spec(spec)
    return spec.compile()


def test_ground_model_has_no_self_contact_at_rest_poses():
    m = _ground_model(); d = mujoco.MjData(m)
    assert abs(mujoco.mj_getTotalmass(m) - C.SOCCAT_V15_MASS_KG) < 1e-4  # enabling hulls adds no mass
    n = sum(1 for i in range(m.ngeom) if m.geom_contype[i] or m.geom_conaffinity[i])
    assert 60 <= n <= 90
    act = [int(m.actuator_trnid[i, 0]) for i in range(m.nu)]
    for pose, q in C.SOCCAT_V15_POSES.items():
        mujoco.mj_resetData(m, d); d.qpos[2] = 1.0  # in the air: only self contacts
        for j, v in zip(act, list(q) + [0.0] * (m.nu - len(q))):
            d.qpos[m.jnt_qposadr[j]] = v
        mujoco.mj_forward(m, d)
        assert d.ncon == 0, f"{pose}: {d.ncon} self contacts"


def test_skill_cfgs_use_soccat_layout():
    from mjlab_microduck.tasks import soccat_skills_env_cfg as S
    for cfg in (S.make_soccat_sitstand_env_cfg("crouch_sit"), S.make_soccat_sitstand_env_cfg("rump_sit"),
                S.make_soccat_standup_env_cfg()):
        assert cfg.scene.entities["robot"] is C.SOCCAT_V15_GROUND_ROBOT_CFG
        for name, term in cfg.rewards.items():
            idx = term.params.get("joint_indices")
            assert idx is None or max(idx) < 16, name
            assert "head_pose" not in name, name
    rump = S.make_soccat_sitstand_env_cfg("rump_sit")
    assert rump.commands["posture"].sit_z == C.SOCCAT_V15_POSE_Z["rump_sit"]
    assert rump.rewards["posture_composite"].params["sit_pitch"] < 0  # leans back onto the shell


def test_the_sit_flag_is_in_the_posture_block():
    """Every posture term follows `posture`; none is left on the twist, which is padding here."""
    from mjlab_microduck.tasks import mdp, soccat_skills_env_cfg as S
    cfg = S.make_soccat_sitstand_env_cfg("crouch_sit")
    assert isinstance(cfg.commands["posture"], mdp.SoccatPostureCommandCfg)
    assert not isinstance(cfg.commands["twist"], mdp.SitStandCommandCfg)
    assert cfg.commands["twist"].ranges.lin_vel_x == mdp.PAD_TWIST["lin_vel_x"]
    names = {n: t.params["command_name"] for n, t in cfg.rewards.items() if "command_name" in t.params}
    assert len(names) >= 9 and set(names.values()) == {"posture"}, names
    assert cfg.events["seated_tip"].params["posture_command_name"] == "posture"
    # Microduck's own task is untouched
    from mjlab_microduck.tasks.microduck_sitstand_env_cfg import make_microduck_sitstand_env_cfg
    assert type(make_microduck_sitstand_env_cfg().commands["twist"]) is mdp.SitStandCommandCfg


def test_export_names_the_sit_flag_only_for_policies_trained_on_it():
    from mjlab_microduck.export import _posture_metadata
    from mjlab_microduck.tasks import soccat_skills_env_cfg as S
    assert _posture_metadata(S.make_soccat_sitstand_env_cfg("crouch_sit")) == {"sit_flag_obs": "59"}
    assert _posture_metadata(S.make_soccat_standup_env_cfg()) == {}


ONNX = Path(__file__).resolve().parents[2] / "policies/.cache/microduck-baseline/alpha_stand.onnx"


@pytest.mark.skipif(not ONNX.exists(), reason="microduck-baseline pack not fetched")
def test_microduck_weight_transfer_is_exact(tmp_path):
    import sys
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import soccat_init_from_microduck as conv
    g = torch.Generator().manual_seed(0)
    lin = lambda o, i: {"weight": torch.randn(o, i, generator=g), "bias": torch.zeros(o)}
    actor = {"obs_normalizer._mean": torch.zeros(1, 68), "obs_normalizer._var": torch.ones(1, 68),
             "obs_normalizer._std": torch.ones(1, 68), "obs_normalizer.count": torch.tensor(1.0),
             "distribution.std_param": torch.ones(16)}
    for k, (o, i) in {0: (512, 68), 2: (256, 512), 4: (128, 256), 6: (16, 128)}.items():
        for p, v in lin(o, i).items():
            actor[f"mlp.{k}.{p}"] = v
    tpl = tmp_path / "tpl.pt"
    torch.save({"actor_state_dict": actor, "critic_state_dict": {}, "optimizer_state_dict": {"state": {1: 0}, "param_groups": []},
                "iter": 7, "infos": {}}, tpl)
    conv.convert(str(ONNX), str(tpl), str(tmp_path / "out.pt"), 0.5)  # asserts exactness itself
    out = torch.load(tmp_path / "out.pt", weights_only=False)
    assert out["iter"] == 0 and out["optimizer_state_dict"]["state"] == {}
