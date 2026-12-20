"""SoCCat's command block in the envs (docs/obs_contract.md): every SoCCat task observes the blocks of
`robot/specs.py: SOCCAT_COMMAND`, in that order.

    twist 3 | head_pose 2 | posture 1 (sit flag) | body_pose 6 | gait_clock 2

`apply_soccat_commands` turns a Microduck env cfg's command terms (twist 3, head 4, body 6) into these. A
block the task doesn't use is sampled in a tiny range around zero, so its inputs stay alive and
deployment can feed zeros. The gait clock is the exception: it runs in EVERY task, used or not, so a
runtime runs one clock for all policies and never has to know which of them listen to it. (A policy
trained on near-zero clock values would be thrown far off by a running clock.)
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from mjlab.envs.mdp import generated_commands
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg

from mjlab_microduck.robot.soccat_constants import SOCCAT_XML
from mjlab_microduck.tasks import mdp as microduck_mdp

# One gait period for every SoCCat policy: the reference gaits' (soccat_mimic.py checks they all share it).
GAIT_PERIOD_S = float(np.load(Path(SOCCAT_XML).parent / "ref_gait.npz")["period"])

# Tiny sampling ranges (rad / m / flag) of the blocks a task doesn't use.
PAD_HEAD, PAD_FLAG, PAD_BODY = 0.05, 0.01, 0.01
PAD_RESAMPLE_S = (2.0, 5.0)

# Observation term name of each command block (exported as the ONNX's `observation_names`).
OBS_TERMS = {"twist": "command", "head_pose": "head_command", "posture": "posture",
             "body_pose": "body_command", "gait_clock": "gait_clock"}


class GaitClockCommand(CommandTerm):
    """[sin, cos] of a phase that advances at 1/period per second, random at reset."""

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
    period: float = GAIT_PERIOD_S
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)  # phase is only drawn at reset

    def build(self, env) -> GaitClockCommand:
        return GaitClockCommand(self, env)


def pad_command(size: int, half_range: float) -> microduck_mdp.UniformPoseCommandCfg:
    """An unused block: `size` values drawn from +-half_range, never exactly zero."""
    return microduck_mdp.UniformPoseCommandCfg(
        resampling_time_range=PAD_RESAMPLE_S, ranges=((-half_range, half_range),) * size)


def apply_soccat_commands(cfg) -> None:
    """Replace a Microduck-style cfg's command terms by SoCCat's blocks, in both observation groups.
    `twist` (and `body_pose`, if the cfg has it) keep the task's own command."""
    cfg.commands["head_pose"] = pad_command(2, PAD_HEAD)  # neck_yaw, head_pitch
    cfg.commands["posture"] = pad_command(1, PAD_FLAG)
    cfg.commands.setdefault("body_pose", pad_command(6, PAD_BODY))
    cfg.commands["gait_clock"] = GaitClockCommandCfg()

    def term(block: str) -> ObservationTermCfg:
        return ObservationTermCfg(func=generated_commands, params={"command_name": block})

    for group in ("actor", "critic"):
        old, new = cfg.observations[group].terms, {}
        for name, t in old.items():
            if name == OBS_TERMS["body_pose"]:
                new[OBS_TERMS["posture"]] = term("posture")
                new[name] = term("body_pose")
            elif name == OBS_TERMS["head_pose"]:
                new[name] = term("head_pose")
            elif name not in (OBS_TERMS["posture"], OBS_TERMS["gait_clock"]):
                new[name] = t
        new[OBS_TERMS["gait_clock"]] = term("gait_clock")
        cfg.observations[group].terms = new


def use_posture_command(cfg) -> None:
    """Sit/stand tasks: move Microduck's sit flag (the twist's vx) to the `posture` block and pad the twist."""
    old = cfg.commands["twist"]
    if not isinstance(old, microduck_mdp.SitStandCommandCfg):
        raise TypeError(f"expected Microduck's SitStandCommandCfg in commands['twist'], got {type(old).__name__}")
    cfg.commands["posture"] = microduck_mdp.SoccatPostureCommandCfg(**vars(old))
    sit_only = ("sit_prob", "ramp_s", "sit_z", "stand_z", "class_type")
    twist = microduck_mdp.VelocityCommandCommandOnlyCfg(**{k: v for k, v in vars(old).items() if k not in sit_only})
    microduck_mdp.pad_twist(twist)
    cfg.commands["twist"] = twist
    for t in cfg.rewards.values():
        if t.params.get("command_name") == "twist":
            t.params["command_name"] = "posture"
    if "seated_tip" in cfg.events:
        cfg.events["seated_tip"].params["posture_command_name"] = "posture"
