"""What each robot looks like to its policies: joints, observation, actions.

One `RobotSpec` per robot. The export / publish / CPU-rehearsal tools read their joint count,
observation and action widths, joint names and default pose from here instead of from
Microduck's 61 / 14 constants.

- Microduck's spec is fixed: it is the contract Pollen's daemon enforces (`duck_ipc_proto`), so
  its numbers are written out and must not drift.
- SoCCat's spec is read from the generated model in `robot/soccat/` (`robot_soccat.xml`,
  `scene_soccat.xml`, `robot.yaml`), so a model change carries through without code edits.

Standard library only (no mujoco, yaml, torch): `publish.manifest` imports this and has to stay
fast and GPU-free.

Joint order: `RobotSpec.joints` is in POLICY order, the order mjlab gives the policy's actions and
joint observations (the MuJoCo joint order, i.e. the body tree). Each joint also carries its servo
ID; actuators (ctrl) are in servo-ID order. On Microduck the two orders are the same. On SoCCat
they differ at policy indices 13 and 14 (left_shoulder_roll / right_shoulder_pitch), so map by
name, never by position.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

ROBOT_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROBOT_DIR.parents[2]



@dataclass(frozen=True)
class CommandBlock:
    """One named block of the policy's command input (docs/obs_contract.md).

    `mirror_sign` says how each slot changes under a left-right mirror of the robot and its world
    (+1 stays, -1 flips: sideways and turning quantities). `mirror_perm` swaps slots within the
    block (local indices, e.g. a left and a right arm target), None = no swap. The mirror loss
    (tasks/symmetry.py) builds the command part of its table from these.
    """

    name: str
    mirror_sign: tuple[float, ...]
    mirror_perm: tuple[int, ...] | None = None

    @property
    def size(self) -> int:
        return len(self.mirror_sign)


# twist = [lin_vel_x, lin_vel_y, ang_vel_z]; head_pose = [neck_pitch, head_pitch, head_yaw, head_roll]
# (Microduck's head joints); body_pose = [x, y, z, roll, pitch, yaw].
TWIST = CommandBlock("twist", (1.0, -1.0, -1.0))
HEAD_POSE_4 = CommandBlock("head_pose", (1.0, 1.0, -1.0, -1.0))
BODY_POSE = CommandBlock("body_pose", (1.0, -1.0, 1.0, -1.0, 1.0, -1.0))
# SoCCat only: its 2 head joints [neck_yaw, head_pitch]; posture = [sit flag] (1 = sit and stay seated, 0 = stand
# up / walk); the gait clock [sin 2 pi phase, cos 2 pi phase]. Under the mirror the other foot leads, i.e. the
# phase moves half a cycle, which negates both clock values.
HEAD_POSE_2 = CommandBlock("head_pose", (-1.0, 1.0))
POSTURE = CommandBlock("posture", (1.0,))
GAIT_CLOCK = CommandBlock("gait_clock", (-1.0, -1.0))

# Microduck: fixed, part of the daemon's 61-D contract.
MICRODUCK_COMMAND: tuple[CommandBlock, ...] = (TWIST, HEAD_POSE_4, BODY_POSE)
# SoCCat (docs/obs_contract.md): 14 values, 68 inputs in all. The envs build the same blocks in
# tasks/soccat_commands.py (tests/test_soccat_specs.py checks that they agree).
SOCCAT_COMMAND: tuple[CommandBlock, ...] = (TWIST, HEAD_POSE_2, POSTURE, BODY_POSE, GAIT_CLOCK)
SOCCAT_COMMAND_DIM = sum(b.size for b in SOCCAT_COMMAND)
# Before issue #7, SoCCat policies used Microduck's blocks (67 inputs), the Mimic walkers with the gait clock
# after them (69). Their widths differ from today's 68, so the width alone tells them apart.
# scripts/soccat_convert_layout.py converts such a policy.
SOCCAT_LEGACY_OBS_LENS = (67, 69)


@dataclass(frozen=True)
class JointSpec:
    name: str
    default: float
    """Default (HOME / STAND) angle, rad. Actions are offsets from it, joint obs are relative to it."""
    servo_id: int | None = None
    """Dynamixel ID (SoCCat: from the model's joint_map.yaml). None where the spec does not record it."""
    range: tuple[float, float] | None = None
    """Soft limits, rad (collision-free range on SoCCat). None where the spec does not record it."""
    ctrl_index: int | None = None
    """Index in MuJoCo ctrl / the STAND keyframe (actuator order; SoCCat: joint_map.yaml). None = the
    joint's policy index (Microduck: ctrl idx = joint idx)."""


@dataclass(frozen=True)
class RobotSpec:
    name: str
    """`robot.model` in the manifest: "microduck" or "soccat"."""
    joints: tuple[JointSpec, ...]
    """Actuated joints in policy order."""
    command: tuple[CommandBlock, ...]
    """The command input's blocks, in order (after the proprioception)."""
    model_version: str | None = None
    hw_rev: int | None = None
    servos: str = "xl330"
    control_hz: int = 50
    metal_gears: bool = False
    """True: Microduck's production servo mix (metal-gear XL330 on hip pitches, knees, neck pitch;
    the joint table lives in `infer_policy.BAM_PER_JOINT_MOTORS`). False: plastic XL330 everywhere."""
    scene_xml: Path | None = None
    """Default scene for the CPU rehearsal (`scripts/infer_policy.py`)."""
    spawn_height: float = 0.125
    """Trunk height (m) the CPU rehearsal places the robot at, in the default pose."""
    kp_fw: float = 200.0
    """XL330 firmware Position P Gain the policies are trained with (BAM kp_fw). Microduck 200;
    a SoCCat model's comes from its XML position kp (0.55 = 200, microduck's mapping)."""

    # -- derived sizes -----------------------------------------------------------------------
    @property
    def action_len(self) -> int:
        return len(self.joints)

    @property
    def proprio_len(self) -> int:
        return 3 + 3 + 3 * self.action_len

    @property
    def command_dim(self) -> int:
        return sum(b.size for b in self.command)

    @property
    def obs_len(self) -> int:
        return self.proprio_len + self.command_dim

    @property
    def obs_layout(self) -> tuple[tuple[str, int], ...]:
        """(term, width) in the order the actor observation concatenates them."""
        n = self.action_len
        return (
            ("base_ang_vel", 3),
            ("projected_gravity", 3),
            ("joint_pos", n),
            ("joint_vel", n),
            ("actions", n),
            *((b.name, b.size) for b in self.command),
        )

    def obs_slice(self, name: str) -> slice:
        """Where an `obs_layout` term (a proprioception term or a command block) sits in the actor
        observation, e.g. `obs[spec.obs_slice("twist")]`."""
        start = 0
        for term, width in self.obs_layout:
            if term == name:
                return slice(start, start + width)
            start += width
        raise KeyError(f"{self.name} observation has no term {name!r}; terms: {[t for t, _ in self.obs_layout]}")

    # -- joints ------------------------------------------------------------------------------
    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(j.name for j in self.joints)

    @property
    def default_pose(self) -> tuple[float, ...]:
        """Default angles in policy order."""
        return tuple(j.default for j in self.joints)

    # -- the joint lookup table: policy order <-> ctrl (actuator) order <-> servo ID ---------------
    @property
    def ctrl_indices(self) -> tuple[int, ...]:
        """ctrl index of each policy joint (policy order)."""
        return tuple(i if j.ctrl_index is None else j.ctrl_index for i, j in enumerate(self.joints))

    @property
    def policy_index_of_ctrl(self) -> tuple[int, ...]:
        """Policy index driving each ctrl slot (ctrl order): `to_ctrl(v) == v[policy_index_of_ctrl]`."""
        out = [0] * self.action_len
        for p, c in enumerate(self.ctrl_indices):
            out[c] = p
        return tuple(out)

    def to_ctrl(self, policy_vec):
        """A per-joint vector in policy order -> ctrl (actuator) order."""
        import numpy as np

        return np.asarray(policy_vec)[list(self.policy_index_of_ctrl)]

    def from_ctrl(self, ctrl_vec):
        """A per-joint vector in ctrl (actuator) order -> policy order."""
        import numpy as np

        return np.asarray(ctrl_vec)[list(self.ctrl_indices)]

    def check_actuators(self, actuator_joint_names) -> None:
        """Raise unless a model's actuators (ctrl order) are where the lookup table says."""
        expected = [self.joint_names[p] for p in self.policy_index_of_ctrl]
        if list(actuator_joint_names) != expected:
            raise ValueError(f"{self.name} {self.model_version or ''}: the model's actuators "
                             f"{list(actuator_joint_names)} do not match its joint lookup table {expected}")

    def default_pose_for(self, names: list[str] | tuple[str, ...]) -> list[float]:
        """Default angles in the order of `names` (e.g. a model's actuator order)."""
        by_name = {j.name: j.default for j in self.joints}
        missing = [n for n in names if n not in by_name]
        if missing:
            raise KeyError(f"{self.name} spec has no joint(s) {missing}")
        return [by_name[n] for n in names]

    # -- manifest ----------------------------------------------------------------------------
    def manifest_robot(self) -> dict[str, Any]:
        """The manifest's `robot` block."""
        out: dict[str, Any] = {"model": self.name}
        if self.model_version is not None:
            out["model_version"] = self.model_version
        if self.hw_rev is not None:
            out["hw_rev"] = self.hw_rev
        out["servos"] = self.servos
        out["control_hz"] = self.control_hz
        return out

    def manifest_layout(self) -> dict[str, Any]:
        """The manifest's `layout` block: what the network's input and output slots mean."""
        return {
            "joints": list(self.joint_names),
            "obs": [{"name": n, "size": s} for n, s in self.obs_layout],
        }


# ---------------------------------------------------------------------------------------------
# Microduck: fixed, the daemon's contract. Default pose = HOME_FRAME in microduck_constants.py.

MICRODUCK = RobotSpec(
    name="microduck",
    hw_rev=1,
    command=MICRODUCK_COMMAND,
    metal_gears=True,
    scene_xml=ROBOT_DIR / "microduck" / "scene.xml",
    spawn_height=0.125,
    joints=tuple(
        JointSpec(name, default)
        for name, default in (
            ("left_hip_yaw", 0.0),
            ("left_hip_roll", -0.0873),
            ("left_hip_pitch", -0.4579),
            ("left_knee", -0.0049),
            ("left_ankle", 0.4530),
            ("neck_pitch", 0.3491),
            ("head_pitch", 0.3491),
            ("head_yaw", 0.0),
            ("head_roll", 0.0),
            ("right_hip_yaw", 0.0),
            ("right_hip_roll", 0.0873),
            ("right_hip_pitch", 0.4579),
            ("right_knee", 0.0049),
            ("right_ankle", -0.4530),
        )
    ),
)


# ---------------------------------------------------------------------------------------------
# SoCCat: read from the generated model.

SOCCAT_DIR = ROBOT_DIR / "soccat"
SOCCAT_V15_DIR = ROBOT_DIR / "soccat_v15"
# SoCCat model versions in this repo. Both have the same 16 joint names, so the version is told apart by
# the ONNX's `robot_model_version` metadata (export reads it from the model's custom text
# `robot_model_version`, which build_mjcf.py writes) or named explicitly ("soccat@v1.5").
SOCCAT_MODELS: dict[str, Path] = {"v1.4": SOCCAT_DIR, "v1.5": SOCCAT_V15_DIR}
SOCCAT_DEFAULT_VERSION = "v1.4"
# Servo gears each model's tasks train with: v1.4 uses microduck's default actuator (metal-gear hip pitches and
# knees, MICRODUCK_PLASTIC_GEARS unset); v1.5 trains stock XL330-M288-T, plastic on all 16 joints.
SOCCAT_METAL_GEARS: dict[str, bool] = {"v1.4": True, "v1.5": False}


def load_joint_map(model_dir: Path) -> list[dict[str, Any]]:
    """A SoCCat model's joint lookup table (joint_map.yaml): rows {name, policy, ctrl, servo}."""
    import yaml  # PyYAML: installed with huggingface_hub (a direct dependency)

    path = model_dir / "joint_map.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{path}: no joint lookup table; run build_mjcf.py in {model_dir}")
    return list(yaml.safe_load(path.read_text(encoding="utf-8"))["joints"])


def load_soccat_spec(model_dir: Path = SOCCAT_DIR,
                     command: tuple[CommandBlock, ...] = SOCCAT_COMMAND) -> RobotSpec:
    """SoCCat's spec from `robot_soccat.xml` (joints, ranges, actuators), `scene_soccat.xml`
    (STAND keyframe = default pose and spawn height) and `robot.yaml` (model version)."""
    robot = ET.parse(model_dir / "robot_soccat.xml").getroot()
    scene_path = model_dir / "scene_soccat.xml"
    scene = ET.parse(scene_path).getroot()

    # Policy order = MuJoCo joint order = document order of the <joint> elements in <worldbody>
    # (the freejoint is a <freejoint> element, `passive_*` joints are unactuated).
    worldbody = robot.find("worldbody")
    if worldbody is None:
        raise ValueError(f"{model_dir / 'robot_soccat.xml'}: no <worldbody>")
    joints = [
        j for j in worldbody.iter("joint")
        if j.get("name") and not j.get("name", "").startswith("passive_") and j.get("type", "hinge") != "free"
    ]

    # The joint lookup table (build_mjcf.py writes it with the XML): policy index, ctrl index and servo ID per
    # joint. Checked against the XML here, so a stale table is an error rather than a silent swap.
    actuator = robot.find("actuator")
    act_joints = [a.get("joint") for a in (actuator if actuator is not None else [])]
    table = load_joint_map(model_dir)
    servo_id = {row["name"]: int(row["servo"]) for row in table}
    ctrl_index = {row["name"]: int(row["ctrl"]) for row in table}
    if [r["name"] for r in sorted(table, key=lambda r: r["policy"])] != [j.get("name") for j in joints] or \
            [r["name"] for r in sorted(table, key=lambda r: r["ctrl"])] != act_joints:
        raise ValueError(f"{model_dir / 'joint_map.yaml'} does not match robot_soccat.xml; rerun build_mjcf.py")

    stand = next((k for k in scene.iter("key") if k.get("name") == "STAND"), None)
    if stand is None or stand.get("ctrl") is None:
        raise ValueError(f"{scene_path}: no STAND keyframe with ctrl")
    ctrl = [float(v) for v in stand.get("ctrl", "").split()]
    if len(ctrl) != len(act_joints):
        raise ValueError(f"{scene_path}: STAND ctrl has {len(ctrl)} values for {len(act_joints)} actuators")
    stand_ctrl = dict(zip(act_joints, ctrl))
    stand_qpos = [float(v) for v in (stand.get("qpos") or "0 0 0.12").split()]

    specs = []
    for j in joints:
        name = j.get("name", "")
        if name not in servo_id:
            raise ValueError(f"joint {name} has no actuator in robot_soccat.xml")
        rng = j.get("range")
        lo_hi = tuple(float(v) for v in rng.split()) if rng else None
        specs.append(JointSpec(name, stand_ctrl[name], servo_id[name], lo_hi,  # type: ignore[arg-type]
                               ctrl_index=ctrl_index[name]))
    if len(specs) != len(act_joints):
        raise ValueError(f"{len(specs)} actuated joints but {len(act_joints)} actuators in robot_soccat.xml")

    # Firmware P gain from the XML's default <position kp> (microduck's mapping: kp 0.55 = P gain 200).
    kp_xml = next((float(p.get("kp")) for p in robot.iter("position") if p.get("kp") and not p.get("joint")), 0.55)
    kp_fw = round(kp_xml * 200.0 / 0.55)

    version = None
    yaml_path = model_dir / "robot.yaml"
    if yaml_path.exists():
        match = re.search(r"^model:\s*(\S+)", yaml_path.read_text(encoding="utf-8"), re.MULTILINE)
        version = match.group(1) if match else None

    return RobotSpec(
        name="soccat",
        model_version=version,
        command=command,
        metal_gears=SOCCAT_METAL_GEARS.get(version or "", False),
        scene_xml=scene_path,
        spawn_height=stand_qpos[2],
        kp_fw=float(kp_fw),
        joints=tuple(specs),
    )


# ---------------------------------------------------------------------------------------------
# Lookup.

ROBOT_NAMES: tuple[str, ...] = ("microduck", "soccat")
# Names a CLI accepts: a robot, or a SoCCat model version ("soccat" = SOCCAT_DEFAULT_VERSION).
ROBOT_CHOICES: tuple[str, ...] = ROBOT_NAMES + tuple(f"soccat@{v}" for v in SOCCAT_MODELS)


@lru_cache(maxsize=None)
def get_spec(name: str, version: str | None = None) -> RobotSpec:
    """`name` is a robot ("microduck", "soccat") or "soccat@<version>"; `version` picks the SoCCat model
    (default SOCCAT_DEFAULT_VERSION). Microduck has one model and ignores it."""
    key = name.lower()
    if "@" in key:
        key, _, at = key.partition("@")
        version = version or at
    if key == "microduck":
        return MICRODUCK
    if key == "soccat":
        v = version or SOCCAT_DEFAULT_VERSION
        if v not in SOCCAT_MODELS:
            raise KeyError(f"unknown SoCCat model {v!r}; known: {', '.join(SOCCAT_MODELS)}")
        return load_soccat_spec(SOCCAT_MODELS[v])
    raise KeyError(f"unknown robot {name!r}; known: {', '.join(ROBOT_CHOICES)}")


def spec_from_metadata(metadata: Mapping[str, str]) -> RobotSpec | None:
    """The robot an exported ONNX is for, from its metadata: the `robot` key (written by
    `export.py`), else its `joint_names` (written by mjlab for every export). None if neither says."""
    if metadata.get("robot"):
        return get_spec(metadata["robot"], metadata.get("robot_model_version") or None)
    names = metadata.get("joint_names")
    if names:
        # Unactuated `passive_*` joints (backlash hinges, wheels) are listed too; ignore them.
        found = {n.strip() for n in names.split(",") if not n.strip().startswith("passive_")}
        for robot in ROBOT_NAMES:
            if set(get_spec(robot).joint_names) == found:
                return get_spec(robot)
    return None


def read_onnx_metadata(path: str | Path) -> dict[str, str]:
    """An ONNX file's metadata_props as a dict."""
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    return {p.key: p.value for p in model.metadata_props}


def spec_for_onnx(path: str | Path, default: str = "microduck") -> RobotSpec:
    """The robot an ONNX file is for (see `spec_from_metadata`), or `default` if it does not say."""
    return spec_from_metadata(read_onnx_metadata(path)) or get_spec(default)
