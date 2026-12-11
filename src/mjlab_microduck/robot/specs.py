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

# SoCCat's command block size. Placeholder until the SoCCat obs/command layout is agreed
# (issue #7); every tool reads it from here, so changing it is a one-line edit.
SOCCAT_COMMAND_DIM = 13


@dataclass(frozen=True)
class JointSpec:
    name: str
    default: float
    """Default (HOME / STAND) angle, rad. Actions are offsets from it, joint obs are relative to it."""
    servo_id: int | None = None
    """Dynamixel ID; actuator (ctrl) index = servo_id - 1. None where the spec does not record it."""
    range: tuple[float, float] | None = None
    """Soft limits, rad (collision-free range on SoCCat). None where the spec does not record it."""


@dataclass(frozen=True)
class RobotSpec:
    name: str
    """`robot.model` in the manifest: "microduck" or "soccat"."""
    joints: tuple[JointSpec, ...]
    """Actuated joints in policy order."""
    command_dim: int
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

    # -- derived sizes -----------------------------------------------------------------------
    @property
    def action_len(self) -> int:
        return len(self.joints)

    @property
    def proprio_len(self) -> int:
        return 3 + 3 + 3 * self.action_len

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
            ("command", self.command_dim),
        )

    # -- joints ------------------------------------------------------------------------------
    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(j.name for j in self.joints)

    @property
    def default_pose(self) -> tuple[float, ...]:
        """Default angles in policy order."""
        return tuple(j.default for j in self.joints)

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
    command_dim=13,  # twist(3) + head_pose(4) + body_pose(6)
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


def load_soccat_spec(model_dir: Path = SOCCAT_DIR, command_dim: int = SOCCAT_COMMAND_DIM) -> RobotSpec:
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

    # Actuator order = servo-ID order (build_mjcf.py writes them by robot.yaml id).
    actuator = robot.find("actuator")
    act_joints = [a.get("joint") for a in (actuator if actuator is not None else [])]
    servo_id = {name: i + 1 for i, name in enumerate(act_joints)}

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
        specs.append(JointSpec(name, stand_ctrl[name], servo_id[name], lo_hi))  # type: ignore[arg-type]
    if len(specs) != len(act_joints):
        raise ValueError(f"{len(specs)} actuated joints but {len(act_joints)} actuators in robot_soccat.xml")

    version = None
    yaml_path = model_dir / "robot.yaml"
    if yaml_path.exists():
        match = re.search(r"^model:\s*(\S+)", yaml_path.read_text(encoding="utf-8"), re.MULTILINE)
        version = match.group(1) if match else None

    return RobotSpec(
        name="soccat",
        model_version=version,
        command_dim=command_dim,
        metal_gears=False,
        scene_xml=scene_path,
        spawn_height=stand_qpos[2],
        joints=tuple(specs),
    )


# ---------------------------------------------------------------------------------------------
# Lookup.

ROBOT_NAMES: tuple[str, ...] = ("microduck", "soccat")


@lru_cache(maxsize=None)
def get_spec(name: str) -> RobotSpec:
    key = name.lower()
    if key == "microduck":
        return MICRODUCK
    if key == "soccat":
        return load_soccat_spec()
    raise KeyError(f"unknown robot {name!r}; known: {', '.join(ROBOT_NAMES)}")


def spec_from_metadata(metadata: Mapping[str, str]) -> RobotSpec | None:
    """The robot an exported ONNX is for, from its metadata: the `robot` key (written by
    `export.py`), else its `joint_names` (written by mjlab for every export). None if neither says."""
    if metadata.get("robot"):
        return get_spec(metadata["robot"])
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
