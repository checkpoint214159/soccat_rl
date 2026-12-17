"""Bilateral (left-right) symmetry: the mirror tables PPO's mirror loss uses.

Switching it on for a task: set the PPO cfg's `symmetry_cfg` to a `SymmetryCfg` naming the task's
mirror function (`microduck_vel_symmetry` for Microduck's 61-D envs, `soccat_symmetry` /
`soccat_clock_symmetry` for SoCCat). It is a dataclass, so `uv run train` accepts it and the CLI can
tune it (`--agent.algorithm.symmetry-cfg.mirror-loss-coeff 0.2`). Keep it off for one-sided skills.

Two tables live here:

- Microduck (below): hand-written for the fixed 61-D contract.
- SoCCat (end of file): built, not written. Joint signs come from the loaded model's joint axes
  (`joint_mirror`), command signs from the command blocks in `robot/specs.py`, so a model or layout
  change carries through. tests/test_symmetry.py checks both against the hand-verified tables.

Microduck
---------

Migrated 2026-08-13 from the old 51-D layout to the current 61-D family
(velocity/velstand/standup/roulade — twist + head_command + body_command obs
slots), and the augmented-obs output key fixed "policy" → "actor" (mjlab
1.3.0 group naming; the old key would KeyError in rsl_rl 5.0.1's mirror-loss
path — dead code until now since no env had symmetry enabled).

Actor observation layout (61-dim flat tensor, concatenated in term insertion order):
    [0:3]   base_ang_vel      (roll, pitch, yaw  — body-frame IMU)
    [3:6]   projected_gravity (gx, gy, gz         — body-frame)
    [6:20]  joint_pos_rel     (14 joints, relative to default pose)
    [20:34] joint_vel_rel     (14 joints)
    [34:48] last_action       (14 joints)
    [48:51] twist command     (lin_vel_x, lin_vel_y, ang_vel_z)
    [51:55] head command      (neck_pitch, head_pitch, head_yaw, head_roll deltas)
    [55:61] body command      (x, y, z, roll, pitch, yaw deltas)

Joint ordering within each 14-dim block (from robot_walk.xml body tree):
    0: left_hip_yaw    5: neck_pitch    9:  right_hip_yaw
    1: left_hip_roll   6: head_pitch    10: right_hip_roll
    2: left_hip_pitch  7: head_yaw      11: right_hip_pitch
    3: left_knee       8: head_roll     12: right_knee
    4: left_ankle                       13: right_ankle

Mirroring rules (left-right reflection about the sagittal plane):
- Swap left legs (0-4) with right legs (9-13); midline joints (5-8) stay.
- Negate after swap:
    - hip_yaw, hip_roll: yaw/roll axes reverse under L-R reflection
    - hip_pitch, knee, ankle: home frame uses opposite-sign conventions for
      left vs right (e.g., left_hip_pitch = +0.6, right_hip_pitch = -0.6),
      so relative deviations also negate
    - head_yaw, head_roll: same yaw/roll reasoning
    - neck_pitch, head_pitch: sagittal-plane joints, no sign change
- base_ang_vel: negate roll ([0]) and yaw ([2]); pitch stays
- projected_gravity: negate gy ([4]); gx and gz stay
- twist command: negate lin_vel_y ([49]) and ang_vel_z ([50]); lin_vel_x stays
- head command: negate head_yaw ([53]) and head_roll ([54]); pitches stay
- body command: negate y ([56]), roll ([58]), yaw ([60]); x, z, pitch stay
"""

from dataclasses import dataclass

import numpy as np
import torch
from tensordict import TensorDict
from mjlab.rl import RslRlPpoAlgorithmCfg

from mjlab_microduck.robot.specs import CommandBlock, RobotSpec, get_spec


@dataclass
class SymmetryCfg:
    """rsl_rl's `symmetry_cfg`, typed. mjlab's train script turns the agent cfg into a dict with
    `dataclasses.asdict`, so rsl_rl receives the plain dict it expects. (A dict default here crashed
    `uv run train`: tyro cannot parse a mixed-type dict field.)"""

    data_augmentation_func: str
    """Import path of the mirror function, e.g. "mjlab_microduck.tasks.symmetry.soccat_symmetry"."""
    use_data_augmentation: bool = False
    """Also train on mirrored copies of every sample (doubles the batch). Off: the mirror loss only."""
    use_mirror_loss: bool = True
    """Penalise the policy when a mirrored observation does not give the mirrored action."""
    mirror_loss_coeff: float = 0.5


@dataclass
class PpoWithSymmetryCfg(RslRlPpoAlgorithmCfg):
    """PPO algorithm config extended with an optional symmetry_cfg field."""

    symmetry_cfg: SymmetryCfg | None = None


SYMMETRY_CFG = SymmetryCfg(data_augmentation_func="mjlab_microduck.tasks.symmetry.microduck_vel_symmetry")


def with_symmetry(rl_cfg, func: str, **kwargs):
    """A copy of a runner cfg (whose algorithm is a PpoWithSymmetryCfg) with the mirror loss on.
    `func`: the mirror function's import path; kwargs: other SymmetryCfg fields."""
    from dataclasses import replace

    return replace(rl_cfg, algorithm=replace(rl_cfg.algorithm, symmetry_cfg=SymmetryCfg(func, **kwargs)))

# ---------------------------------------------------------------------------
# Permutation and sign tables
# ---------------------------------------------------------------------------

# Within a 14-joint block: left (0-4) <-> right (9-13), midline (5-8) fixed
_JOINT_PERM: list[int] = [9, 10, 11, 12, 13, 5, 6, 7, 8, 0, 1, 2, 3, 4]

# Signs applied AFTER permutation for each joint position
_JOINT_SIGN: list[float] = [-1, -1, -1, -1, -1, 1, 1, -1, -1, -1, -1, -1, -1, -1]

# Full 61-dim actor obs permutation (all command slots mirror in place)
_OBS_PERM: list[int] = (
    [0, 1, 2]                           # base_ang_vel (indices unchanged)
    + [3, 4, 5]                         # projected_gravity
    + [6 + j for j in _JOINT_PERM]     # joint_pos
    + [20 + j for j in _JOINT_PERM]    # joint_vel
    + [34 + j for j in _JOINT_PERM]    # last_action
    + [48, 49, 50]                      # twist command
    + [51, 52, 53, 54]                  # head command
    + [55, 56, 57, 58, 59, 60]          # body command
)

# Full 61-dim sign vector
_OBS_SIGN: list[float] = (
    [-1.0, 1.0, -1.0]   # base_ang_vel: negate roll, yaw
    + [1.0, -1.0, 1.0]  # projected_gravity: negate gy
    + _JOINT_SIGN       # joint_pos
    + _JOINT_SIGN       # joint_vel
    + _JOINT_SIGN       # last_action
    + [1.0, -1.0, -1.0] # twist: negate lin_vel_y, ang_vel_z
    + [1.0, 1.0, -1.0, -1.0]  # head: negate head_yaw, head_roll
    + [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]  # body: negate y, roll, yaw
)

# Cache tensors per device to avoid reallocating on every call
_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_tensors(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if device not in _cache:
        obs_perm = torch.tensor(_OBS_PERM, dtype=torch.long, device=device)
        obs_sign = torch.tensor(_OBS_SIGN, dtype=torch.float32, device=device)
        act_perm = torch.tensor(_JOINT_PERM, dtype=torch.long, device=device)
        act_sign = torch.tensor(_JOINT_SIGN, dtype=torch.float32, device=device)
        _cache[device] = (obs_perm, obs_sign, act_perm, act_sign)
    return _cache[device]


# ---------------------------------------------------------------------------
# Public augmentation function
# ---------------------------------------------------------------------------


def microduck_vel_symmetry(
    env,
    obs: TensorDict | None,
    actions: torch.Tensor | None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Bilateral symmetry augmentation / mirror function for the microduck vel env.

    Returns [original, mirrored] concatenated along the batch dimension.
    Compatible with the rsl_rl PPO ``symmetry_cfg`` interface (use_data_augmentation
    and/or use_mirror_loss).

    Args:
        env: The vectorised environment (unused, present for interface compatibility).
        obs: TensorDict with keys ``"policy"`` and ``"critic"``, shape ``[B, obs_dim]``.
             Pass ``None`` when only actions need to be mirrored.
        actions: Float tensor of shape ``[B, 14]``.
                 Pass ``None`` when only obs need to be mirrored.

    Returns:
        Tuple ``(aug_obs, aug_actions)`` where each non-None input is doubled
        along the batch axis as ``[original; mirrored]``.
    """
    aug_obs: TensorDict | None = None
    aug_actions: torch.Tensor | None = None

    if obs is not None:
        actor_orig: torch.Tensor = obs["actor"]  # [B, 51]
        obs_perm, obs_sign, _, _ = _get_tensors(actor_orig.device)
        actor_sym = actor_orig[:, obs_perm] * obs_sign

        critic_orig: torch.Tensor = obs["critic"]
        # Critic obs mirroring is not implemented (not needed for use_mirror_loss).
        # For use_data_augmentation the critic sees a repeated unmirrored obs,
        # which is a harmless approximation since the critic uses privileged info
        # not present in the actor obs.
        critic_repeated = torch.cat([critic_orig, critic_orig], dim=0)

        aug_obs = TensorDict(
            {
                "actor": torch.cat([actor_orig, actor_sym], dim=0),
                "critic": critic_repeated,
            },
            batch_size=[actor_orig.shape[0] * 2],
            device=actor_orig.device,
        )

    if actions is not None:
        _, _, act_perm, act_sign = _get_tensors(actions.device)
        actions_sym = actions[:, act_perm] * act_sign
        aug_actions = torch.cat([actions, actions_sym], dim=0)

    return aug_obs, aug_actions


# ---------------------------------------------------------------------------------------------
# SoCCat (and any robot with a spec): tables built from the model and the command blocks.
# ---------------------------------------------------------------------------------------------

# A mirror swaps "left_*" and "right_*" joints; any other joint is on the midline and maps to itself.
_SIDES = (("left_", "right_"), ("right_", "left_"))

# Reflection through the sagittal (x-z) plane. A joint's rotation is a pseudovector: under a
# reflection M it maps to det(M) * M = -M, so rotating by q about axis a mirrors to rotating by q
# about -M a.
_M = np.diag([1.0, -1.0, 1.0])

# The gait clock [sin 2 pi phase, cos 2 pi phase] (soccat_mimic.py). Under the mirror the other foot
# leads, i.e. the phase moves half a cycle, which negates both values.
GAIT_CLOCK = CommandBlock("gait_clock", (-1.0, -1.0))


def mirror_name(name: str) -> str:
    for a, b in _SIDES:
        if name.startswith(a):
            return b + name[len(a):]
    return name


def joint_mirror(mj_model, joint_names, tol: float = 0.003) -> tuple[list[int], list[float]]:
    """(perm, sign) of a per-joint vector in `joint_names` order: mirrored[i] = sign[i] * v[perm[i]].

    Computed from the model at its zero pose, in the frame of the robot's root body: each joint is
    paired with its mirror-named partner, and the sign is the projection of its mirrored rotation
    axis on the partner's axis. The mirror plane is the root body's x-z plane, shifted sideways to
    the joints' own centreline (a CAD origin need not sit on it). Raises if a pair is not mirror
    images (axes not parallel, or axis lines more than `tol` m apart once reflected).

    `mj_model` may prefix names ("robot/left_knee", as mjlab's scene does); `joint_names` are bare.
    """
    import mujoco

    ids = {mj_model.joint(j).name.split("/")[-1]: j for j in range(mj_model.njnt)}
    data = mujoco.MjData(mj_model)
    mujoco.mj_kinematics(mj_model, data)

    index = {n: i for i, n in enumerate(joint_names)}
    js = [ids[n] for n in joint_names]
    root = int(mj_model.body_rootid[mj_model.jnt_bodyid[js[0]]])
    rot, origin = data.xmat[root].reshape(3, 3), data.xpos[root]
    axis = {n: rot.T @ data.xaxis[ids[n]] for n in joint_names}
    anchor = {n: rot.T @ (data.xanchor[ids[n]] - origin) for n in joint_names}
    # Sideways position of the centreline: the midpoint of the left/right pairs (0 if there are none).
    sided = [n for n in joint_names if mirror_name(n) != n]
    centre = np.array([0.0, np.mean([anchor[n][1] for n in sided]) if sided else 0.0, 0.0])

    perm, sign = [], []
    for name in joint_names:
        partner = mirror_name(name)
        if partner not in index:
            raise ValueError(f"joint {name}: its mirror {partner} is not among the joints")
        dot = float(-(_M @ axis[name]) @ axis[partner])
        if abs(abs(dot) - 1.0) > 0.02:
            raise ValueError(f"joints {name} / {partner} are not mirror images: axis projection {dot:.3f}")
        # The reflected axis line must coincide with the partner's (an anchor may sit anywhere along it).
        diff = _M @ (anchor[name] - centre) - (anchor[partner] - centre)
        gap = np.linalg.norm(diff - (diff @ axis[partner]) * axis[partner])
        if gap > tol:
            raise ValueError(f"joints {name} / {partner} are not mirror images: axis lines {gap * 1000:.1f} mm apart")
        perm.append(index[partner])
        sign.append(1.0 if dot > 0 else -1.0)
    return perm, sign


def obs_mirror(n_joints: int, joint_perm, joint_sign,
               blocks: tuple[CommandBlock, ...]) -> tuple[list[int], list[float]]:
    """(perm, sign) of the whole actor observation: [base_ang_vel 3, projected_gravity 3,
    joint_pos, joint_vel, last_action (n_joints each), then `blocks` in order]."""
    perm = [0, 1, 2, 3, 4, 5]
    sign = [-1.0, 1.0, -1.0,   # angular velocity: roll and yaw rates flip
            1.0, -1.0, 1.0]    # gravity in the body frame: the sideways component flips
    for _ in range(3):
        base = len(perm)
        perm += [base + p for p in joint_perm]
        sign += list(joint_sign)
    for block in blocks:
        base = len(perm)
        local = block.mirror_perm or tuple(range(block.size))
        perm += [base + p for p in local]
        sign += list(block.mirror_sign)
    return perm, sign


def make_mirror_fn(robot: str, extra_blocks: tuple[CommandBlock, ...] = ()):
    """An rsl_rl mirror function for `robot`'s spec layout (+ `extra_blocks` appended after the
    command, such as the gait clock). Joint tables come from the env's own model on first call,
    so it serves every model version; a mismatch between table and observation width is an error.
    """
    spec: RobotSpec = get_spec(robot)
    blocks = spec.command + tuple(extra_blocks)
    cache: dict = {}

    def tables(env, device):
        key = (id(env), device)
        if key not in cache:
            u = env.unwrapped
            names = [n for n in u.scene["robot"].joint_names if not n.startswith("passive_")]
            jp, js = joint_mirror(u.sim.mj_model, names)
            op, os_ = obs_mirror(len(names), jp, js, blocks)
            cache[key] = tuple(torch.tensor(v, device=device) for v in (op, os_, jp, js))
        return cache[key]

    def fn(env, obs: TensorDict | None, actions: torch.Tensor | None):
        aug_obs = aug_act = None
        if obs is not None:
            a = obs["actor"]
            op, os_, _, _ = tables(env, a.device)
            if a.shape[-1] != len(op):
                raise ValueError(f"mirror table is {len(op)}-D ({robot} spec + {[b.name for b in extra_blocks]}) "
                                 f"but the actor observation is {a.shape[-1]}-D")
            c = obs["critic"]  # not mirrored: the mirror loss only uses the actor
            aug_obs = TensorDict({"actor": torch.cat([a, a[:, op] * os_]), "critic": torch.cat([c, c])},
                                 batch_size=[a.shape[0] * 2], device=a.device)
        if actions is not None:
            _, _, jp, js = tables(env, actions.device)
            aug_act = torch.cat([actions, actions[:, jp] * js])
        return aug_obs, aug_act

    return fn


soccat_symmetry = make_mirror_fn("soccat")
soccat_clock_symmetry = make_mirror_fn("soccat", (GAIT_CLOCK,))
