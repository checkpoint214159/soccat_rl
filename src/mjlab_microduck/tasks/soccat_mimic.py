"""SoCCat DeepMimic-style walking.

The stock velocity task at the real 995 g, plus imitation of a kinematic reference gait
(scripts/soccat_ref_gait.py -> robot/soccat/ref_gait.npz):

- gait_clock command: a phase in [0, 1) that advances at 1/period per second, random at reset.
  Observed as [sin 2*pi*phase, cos 2*pi*phase], appended LAST to the actor obs (67 -> 69) and to the
  critic obs. This changes the obs contract (prototype only; a runtime would need the same clock).
- Reference: leg joint angles from the table, trilinear in the twist command (vx, vy, wz, clamped to
  the table range) and linear in phase. Under a near-zero twist the reference is the crouched stand
  pose with both feet down.
- mimic_joint_pos: exp(-sum over the 10 leg joints (q - q_ref)^2 / std2).
- mimic_contact: fraction of feet whose ground contact matches the reference schedule.
- The leg part of the stock pose reward is dropped (it pulls toward STAND, the reference does not);
  the head keeps its pose term, the arms stay free.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mjlab.envs.mdp import generated_commands
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.robot.soccat_constants import SOCCAT_XML
from mjlab_microduck.tasks.soccat_velocity_env_cfg import make_soccat_velocity_env_cfg

REF_GAIT_PATH = Path(SOCCAT_XML).parent / "ref_gait.npz"
CLOCK = "gait_clock"
STAND_LIN, STAND_ANG = 0.03, 0.05  # |v| and |wz| below which the reference stands


class _RefGait:
    def __init__(self, path: Path = REF_GAIT_PATH):
        z = np.load(path)
        self.table_np = z["table"]  # [nvx, nvy, nwz, nphase, 10]
        self.q_stand_np = z["q_stand"]
        self.axes = (z["vx"], z["vy"], z["wz"])
        self.period = float(z["period"])
        self.swing = float(z["swing"])
        self.swing_starts = (float(z["left_swing_start"]), float(z["left_swing_start"]) + 0.5)
        self.joints = [str(j) for j in z["joints"]]
        self.n_phase = self.table_np.shape[3]
        self._dev = {}

    def on(self, device):
        if device not in self._dev:
            nvx, nvy, nwz, npz, nj = self.table_np.shape
            # grid_sample 5-D input: (N, C, D, H, W) = (1, phase*joint, vx, vy, wz)
            t = torch.tensor(self.table_np, device=device).permute(3, 4, 0, 1, 2).reshape(1, npz * nj, nvx, nvy, nwz)
            lo = torch.tensor([a[0] for a in self.axes], device=device, dtype=torch.float32)
            hi = torch.tensor([a[-1] for a in self.axes], device=device, dtype=torch.float32)
            self._dev[device] = (t, lo, hi, torch.tensor(self.q_stand_np, device=device))
        return self._dev[device]

    def joint_ref(self, cmd: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        """cmd [N, 3] (vx, vy, wz), phase [N] -> leg joint reference [N, 10]."""
        t, lo, hi, q_stand = self.on(cmd.device)
        c = torch.maximum(torch.minimum(cmd[:, :3], hi), lo)
        u = (c - lo) / (hi - lo) * 2 - 1  # [-1, 1] per axis (vx, vy, wz)
        grid = torch.stack([u[:, 2], u[:, 1], u[:, 0]], dim=-1).view(1, -1, 1, 1, 3)  # (x=W=wz, y=H=vy, z=D=vx)
        out = F.grid_sample(t, grid, mode="bilinear", padding_mode="border", align_corners=True)
        out = out.view(self.n_phase, len(self.joints), -1).permute(2, 0, 1)  # [N, nphase, 10]
        p = phase * self.n_phase
        i0 = torch.floor(p).long() % self.n_phase
        i1 = (i0 + 1) % self.n_phase
        f = (p - torch.floor(p)).unsqueeze(-1)
        ar = torch.arange(len(phase), device=phase.device)
        q = out[ar, i0] * (1 - f) + out[ar, i1] * f
        moving = (cmd[:, :2].norm(dim=1) > STAND_LIN) | (cmd[:, 2].abs() > STAND_ANG)
        return torch.where(moving.unsqueeze(-1), q, q_stand.expand_as(q))

    def stance(self, cmd: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        """[N, 2] bool: reference says the foot (left, right) is on the ground."""
        st = torch.stack([((phase - s) % 1.0) >= self.swing for s in self.swing_starts], dim=-1)
        moving = (cmd[:, :2].norm(dim=1) > STAND_LIN) | (cmd[:, 2].abs() > STAND_ANG)
        return st | ~moving.unsqueeze(-1)


REF = _RefGait()  # v1
REFS = {"v1": REF, "v2": _RefGait(REF_GAIT_PATH.with_name("ref_gait_v2.npz"))}  # v2: side steps to ~0.15 m/s
assert all(r.period == REF.period and r.joints == REF.joints for r in REFS.values())


# ---------------------------------------------------------------------------------------------
# Gait clock command
# ---------------------------------------------------------------------------------------------
class GaitClockCommand(CommandTerm):
    cfg: "GaitClockCommandCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.phase = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        a = 2 * torch.pi * self.phase
        return torch.stack([torch.sin(a), torch.cos(a)], dim=-1)

    def _update_metrics(self) -> None:
        pass

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self.phase[env_ids] = torch.rand(len(env_ids), device=self.device)

    def _update_command(self) -> None:
        self.phase = (self.phase + self._env.step_dt / self.cfg.period) % 1.0


@dataclass(kw_only=True)
class GaitClockCommandCfg(CommandTermCfg):
    period: float = REF.period
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)  # phase is only drawn at reset

    def build(self, env) -> GaitClockCommand:
        return GaitClockCommand(self, env)


# ---------------------------------------------------------------------------------------------
# Rewards
# ---------------------------------------------------------------------------------------------
def _leg_ids(env, asset):
    key = "_soccat_mimic_leg_ids"
    if not hasattr(env, key):
        names = list(asset.joint_names)
        setattr(env, key, torch.tensor([names.index(j) for j in REF.joints], device=env.device))
    return getattr(env, key)


def _phase(env) -> torch.Tensor:
    return env.command_manager.get_term(CLOCK).phase


def mimic_joint_pos(env, std2: float, command_name: str = "twist", ref: str = "v1",
                    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, _leg_ids(env, asset)]
    q_ref = REFS[ref].joint_ref(env.command_manager.get_command(command_name), _phase(env))
    return torch.exp(-torch.sum(torch.square(q - q_ref), dim=1) / std2)


def mimic_contact(env, sensor_name: str, command_name: str = "twist", ref: str = "v1") -> torch.Tensor:
    found = env.scene[sensor_name].data.found > 0  # [N, 2] left, right
    want = REFS[ref].stance(env.command_manager.get_command(command_name), _phase(env))
    return (found == want).float().mean(dim=1)


def arm_off_rest(env, free: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """How far the arm joints are outside +-free rad of their rest pose, summed (rad). L1: same pull at any distance."""
    d = env.scene[asset_cfg.name].data
    off = (d.joint_pos - d.default_joint_pos)[:, asset_cfg.joint_ids].abs()
    return (off - free).clamp(min=0.0).sum(dim=1)


def arm_speed(env, free: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Arm joint speed above `free` rad/s, summed."""
    v = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids].abs()
    return (v - free).clamp(min=0.0).sum(dim=1)


def ramp_weights(env, env_ids, terms: dict[str, float], start: int, steps: int):
    """Fade reward weights in from 0 between common steps `start` and `start + steps` (live RewardManager cfg)."""
    del env_ids
    f = min(max((env.common_step_counter - start) / steps, 0.0), 1.0)
    for name, w in terms.items():
        env.reward_manager.get_term_cfg(name).weight = f * w
    return torch.tensor(f)


# ---------------------------------------------------------------------------------------------
# Env cfg
# ---------------------------------------------------------------------------------------------
MIMIC_JOINT_WEIGHT, MIMIC_JOINT_STD2 = 2.0, 0.15
MIMIC_CONTACT_WEIGHT = 1.0
ARM_OFF_REST, ARM_SPEED = -0.8, -0.03   # quiet arms: per rad beyond 0.10 rad, per rad/s beyond 0.5 rad/s
QUIET_FROM = 3000                       # fine-tuned from a 3000-iteration walker: its counter starts here


def make_soccat_mimic_env_cfg(play: bool = False, variant: str = "base",
                              mass_kg: tuple[float, float] | None = None, ref: str = "v1",
                              quiet_arms: bool = False):
    """mass_kg: whole-body mass drawn per env at each reset from U(lo, hi) (equal = fixed weight),
    replacing the trunk-only mass DR. None = the model's own mass with the stock DR."""
    cfg = make_soccat_velocity_env_cfg(play=play, variant=variant)
    if mass_kg is not None:
        from mjlab_microduck.tasks.soccat_velocity_env_cfg import SOCCAT_V14_MASS_KG, scale_robot_mass
        from mjlab_microduck.robot.soccat_constants import SOCCAT_VARIANT_MASS_KG
        from mjlab.managers.event_manager import EventTermCfg
        base_kg = SOCCAT_VARIANT_MASS_KG.get(variant, SOCCAT_V14_MASS_KG)
        cfg.events.pop("randomize_mass_inertia", None)
        cfg.events["mass_scale"] = EventTermCfg(
            func=scale_robot_mass, mode="reset",
            params={"scale_range": (mass_kg[0] / base_kg, mass_kg[1] / base_kg),
                    "asset_cfg": SceneEntityCfg("robot", body_names=(".*",))})
    cfg.commands[CLOCK] = GaitClockCommandCfg()
    clock_obs = ObservationTermCfg(func=generated_commands, params={"command_name": CLOCK})
    cfg.observations["actor"].terms[CLOCK] = clock_obs  # LAST: actor dims 67, 68
    cfg.observations["critic"].terms[CLOCK] = clock_obs

    pose = cfg.rewards["pose"]  # head only: the reference owns the legs
    pose.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(r"neck_yaw|head_pitch",))
    for k in ("std_standing", "std_walking", "std_running"):
        pose.params[k] = {r"neck_yaw|head_pitch": pose.params[k][r"neck_yaw|head_pitch"]}

    cfg.rewards["mimic_joint_pos"] = RewardTermCfg(
        func=mimic_joint_pos, weight=MIMIC_JOINT_WEIGHT, params={"std2": MIMIC_JOINT_STD2, "ref": ref})
    cfg.rewards["mimic_contact"] = RewardTermCfg(
        func=mimic_contact, weight=MIMIC_CONTACT_WEIGHT, params={"sensor_name": "feet_ground_contact", "ref": ref})
    if quiet_arms:   # the free-arm walkers swing the arms ~50 deg per step and hold them 45-80 deg off rest
        arms = {"asset_cfg": SceneEntityCfg("robot", joint_names=(r".*shoulder.*",))}
        cfg.rewards["arm_off_rest"] = RewardTermCfg(func=arm_off_rest, weight=ARM_OFF_REST, params={"free": 0.10, **arms})
        cfg.rewards["arm_speed"] = RewardTermCfg(
            func=arm_speed, weight=ARM_SPEED, params={"free": 0.5, **{"asset_cfg": SceneEntityCfg("robot", joint_names=(r".*shoulder.*",))}})
        if not play:
            cfg.curriculum["quiet_arms"] = CurriculumTermCfg(func=ramp_weights, params={
                "terms": {"arm_off_rest": ARM_OFF_REST, "arm_speed": ARM_SPEED},
                "start": QUIET_FROM * 24, "steps": 300 * 24})
    return cfg
