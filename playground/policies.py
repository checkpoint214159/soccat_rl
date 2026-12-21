"""Swappable walking policies for the playground.

A policy turns robot signals + a (vx, vy, wz) command into 16 joint-position offsets from the
STAND pose, once per 50 Hz control step. Anything with this interface can be plugged in:

    class MyPolicy:
        name = "my-policy"
        description = "what it is, what it is good at"
        limits = {"vx": (-0.2, 0.3), "vy": (-0.15, 0.15), "wz": (-1.0, 1.0)}   # sensible command range
        def reset(self) -> None: ...                       # called on load, robot reset and switch
        def act(self, s: Signals, cmd: np.ndarray) -> np.ndarray: ...   # -> (16,) offsets

Register it in playground/policies.json as {"name": ..., "python": "module.path:ClassName"} (the
module must be importable, e.g. put it in playground/), or drop an ONNX in a --policy-dir.
ONNX policies have SoCCat's 68 inputs (docs/obs_contract.md). Older ones with 67, or 69 with the gait clock,
still run as they are.
"""

from __future__ import annotations

import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mjlab_microduck.robot.specs import SOCCAT_LEGACY_OBS_LENS, get_spec  # noqa: E402

SPEC = get_spec("soccat")   # the observation layout is the same for every SoCCat model
ARM_INPUTS = 4
REF_GAIT = ROOT / "src/mjlab_microduck/robot/soccat/ref_gait.npz"
DEFAULT_LIMITS = {"vx": (-0.2, 0.3), "vy": (-0.15, 0.15), "wz": (-1.0, 1.0)}


@dataclass
class Signals:
    """What a robot runtime can measure, in the training observation's units."""
    gyro: np.ndarray            # (3,) IMU angular velocity, trunk frame, rad/s
    gravity: np.ndarray         # (3,) gravity direction in the trunk frame (projected gravity)
    joint_pos: np.ndarray       # (16,) joint positions minus the STAND pose, rad
    joint_vel: np.ndarray       # (16,) rad/s
    dt: float                   # control period, s


def mirror_tables(model, joints) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(obs order, obs signs, joint order, joint signs) of a left-right mirror, for the 68 inputs. The same tables as
    training's symmetry.py (a test compares them), without loading torch."""
    import mujoco
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    root = d.xmat[model.body_rootid[model.jnt_bodyid[model.joint(joints[0]).id]]].reshape(3, 3)
    other = [n.replace("left_", "right_") if n.startswith("left_") else n.replace("right_", "left_") for n in joints]
    axis = {n: root.T @ d.xaxis[model.joint(n).id] for n in joints}
    jp = [joints.index(o) for o in other]
    js = [1.0 if -(axis[n] * [1, -1, 1]) @ axis[o] > 0 else -1.0 for n, o in zip(joints, other)]
    order, sign = list(range(6)), [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]     # turn rates, gravity
    for _ in range(3):                                                  # positions, speeds, last action
        order += [len(order) + j for j in jp]
        sign += js
    for block in SPEC.command:
        assert block.mirror_perm is None
        order += range(len(order), len(order) + block.size)
        sign += block.mirror_sign
    return np.array(order), np.array(sign, np.float32), np.array(jp), np.array(js, np.float32)


class OnnxVelocityPolicy:
    """An exported SoCCat velocity policy (obs normalizer baked in): 68-D, or the older 67-D / 69-D (gait clock)."""

    def __init__(self, path: str | Path, name: str | None = None, description: str = "",
                 limits: dict | None = None, clock_period: float | None = None):
        import onnxruntime as ort
        self.path = Path(path)
        self.name = name or self.path.stem
        self.sess = ort.InferenceSession(str(self.path), providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.obs_dim = int(self.sess.get_inputs()[0].shape[-1])
        # --arm-inputs (scripts/soccat_combine_skills.py): 4 more at the end, where the arms are being sent from outside
        self.arm_inputs = self.obs_dim == SPEC.obs_len + ARM_INPUTS
        self.arm_goal = np.zeros(ARM_INPUTS, np.float32)     # shoulder pitch, roll, left then right, minus the rest pose
        if self.obs_dim not in (SPEC.obs_len, SPEC.obs_len + ARM_INPUTS, *SOCCAT_LEGACY_OBS_LENS):
            raise ValueError(f"{self.path}: expected a {SPEC.obs_len}-D SoCCat policy (or an older 67-D / 69-D one), "
                             f"got {self.obs_dim}-D")
        self.clock_period = None
        if self.obs_dim != 67:   # the clock is the last block; today's layout always has it
            self.clock_period = clock_period or float(np.load(REF_GAIT)["period"])
        # a combined walk-and-sit policy says which input its sit flag is (scripts/soccat_combine_walk_sit.py)
        # (and, with the get-up learnt too, its get-up flag: scripts/soccat_combine_skills.py)
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.sit_obs, self.getup_obs = (int(meta[k]) if meta.get(k) else None for k in ("sit_flag_obs", "getup_flag_obs"))
        self.gets_up_unasked = meta.get("gets_up_unasked") == "1"   # no flag, no settling: it just keeps running
        self.description = description or (
            f"{self.obs_dim}-D ONNX velocity policy" + (" with gait clock" if self.clock_period else ""))
        self.limits = {k: tuple(v) for k, v in (limits or DEFAULT_LIMITS).items()}
        self.one_sided = False       # better on one side: the playground may run it as its own mirror image
        self.mirror = None           # mirror_tables(), set by the playground
        self.mirrored = False
        self.reset()

    def reset(self) -> None:
        self.mirrored = False
        self.last_action = np.zeros(16, dtype=np.float32)
        self.phase = 0.0

    def act(self, s: Signals, cmd: np.ndarray, sit: bool = False, getup: bool = False) -> np.ndarray:
        parts = [s.gyro, s.gravity, s.joint_pos, s.joint_vel, self.last_action,
                 np.asarray(cmd, dtype=np.float32)]
        n_clock = 2 if self.clock_period else 0
        base = self.obs_dim - (ARM_INPUTS if self.arm_inputs else 0)
        parts.append(np.zeros(base - sum(map(len, parts)) - n_clock, dtype=np.float32))   # head, sit flag, body
        if self.clock_period:
            a = 2 * np.pi * self.phase
            parts.append(np.array([np.sin(a), np.cos(a)], dtype=np.float32))
            self.phase = (self.phase + s.dt / self.clock_period) % 1.0
        if self.arm_inputs:
            parts.append(self.arm_goal)
        obs = np.concatenate(parts).astype(np.float32)[None]
        if self.sit_obs is not None:
            obs[0, self.sit_obs] = float(sit)
        if self.getup_obs is not None:
            obs[0, self.getup_obs] = float(getup)
        flip = self.mirrored and self.mirror is not None
        if flip:
            order, sign, joints, joint_sign = self.mirror
            obs = obs[:, order] * sign
        act = self.sess.run(None, {self.in_name: obs})[0][0].astype(np.float32)
        self.last_action = act[joints] * joint_sign if flip else act     # always the robot's own left and right
        return self.last_action

    def info(self) -> dict:
        return {"name": self.name, "kind": "onnx", "path": str(self.path), "obs_dim": self.obs_dim,
                "gait_clock_period_s": self.clock_period, "description": self.description,
                "limits": self.limits}


class PolicyRegistry:
    """Named policy specs from policies.json plus any ONNX found in extra directories. Policies are
    loaded lazily on first use and cached."""

    def __init__(self, config: Path | None = None, extra_dirs: list[Path] = ()):
        self.specs: dict[str, dict] = {}
        self._cache: dict[str, object] = {}
        self.default: str | None = None
        if config and config.exists():
            cfg = json.loads(config.read_text())
            for spec in cfg.get("policies", []):
                if "onnx" in spec:
                    p = Path(spec["onnx"])
                    spec["onnx"] = str(p if p.is_absolute() else (config.parent / p).resolve())
                    if not Path(spec["onnx"]).exists():
                        continue  # listed but not on this machine
                self.specs[spec["name"]] = spec
            self.default = cfg.get("default")
        for d in extra_dirs:
            for p in sorted(Path(d).glob("*.onnx")):
                self.specs.setdefault(p.stem, {"name": p.stem, "onnx": str(p.resolve())})
        if self.default not in self.specs:
            # the default entry is missing (e.g. its ONNX path does not resolve): prefer a walking policy
            self.default = next((n for n in self.specs if "walk" in n), next(iter(self.specs), None))

    def names(self) -> list[str]:
        return list(self.specs)

    def get(self, name: str):
        if name not in self.specs:
            raise KeyError(f"unknown policy {name!r}; known: {', '.join(self.specs)}")
        if name not in self._cache:
            spec = dict(self.specs[name])
            if "onnx" in spec:
                self._cache[name] = OnnxVelocityPolicy(
                    spec["onnx"], name=name, description=spec.get("description", ""),
                    limits=spec.get("limits"), clock_period=spec.get("clock_period"))
                self._cache[name].one_sided = bool(spec.get("one_sided")) and self._cache[name].obs_dim == SPEC.obs_len
            else:
                mod, cls = spec["python"].split(":")
                obj = getattr(importlib.import_module(mod), cls)(**spec.get("kwargs", {}))
                obj.name = name
                self._cache[name] = obj
        pol = self._cache[name]
        pol.reset()
        return pol

    def describe(self) -> list[dict]:
        out = []
        for n, spec in self.specs.items():
            d = {"name": n, "description": spec.get("description", ""), "default": n == self.default}
            d["source"] = spec.get("onnx") or spec.get("python")
            out.append(d)
        return out
