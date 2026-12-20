from mjlab_microduck.train_hook import maybe_init_checkpoint, maybe_submit_to_hf_jobs

# `train <task> ... --hf-jobs` submits to HF Jobs and exits here, before any
# of the cfg imports below: this module is what mjlab's plugin loader pulls
# in, and it is the only train path no install order can take from us (see
# train_hook.py). A no-op without the flag.
maybe_submit_to_hf_jobs()
# `--init-checkpoint <path | hf://bundle>`: resume/warm-start from a shared training bundle
# (checkpoints.py, docs/training_checkpoints.md). A no-op without the flag.
maybe_init_checkpoint()

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner


class MicroduckOnPolicyRunner(VelocityOnPolicyRunner):
    def __init__(self, env, train_cfg: dict, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        # resolve_symmetry_config injects _env into train_cfg["algorithm"]["symmetry_cfg"]
        # in-place, sharing the same dict object with self.alg.symmetry.  Replace the
        # train_cfg reference with a copy that omits _env so dump_yaml can serialize the
        # config (MjSpec is not picklable), without touching the PPO's internal reference.
        alg = train_cfg.get("algorithm", {})
        sym = alg.get("symmetry_cfg") if isinstance(alg, dict) else None
        if isinstance(sym, dict) and "_env" in sym:
            alg["symmetry_cfg"] = {k: v for k, v in sym.items() if k != "_env"}


from .microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckRlCfg,
)
from .microduck_standup_env_cfg import (
    make_microduck_standup_env_cfg,
    MicroduckStandUpRlCfg,
)
from .microduck_velstand_env_cfg import (
    make_microduck_velstand_env_cfg,
    MicroduckVelStandRlCfg,
)
from .microduck_ground_pick_env_cfg import (
    make_microduck_ground_pick_env_cfg,
    MicroduckGroundPickRlCfg,
)
from .microduck_ball_kick_env_cfg import (
    make_microduck_ball_kick_env_cfg,
    MicroduckBallKickRlCfg,
)
from .microduck_sitstand_env_cfg import (
    make_microduck_sitstand_env_cfg,
    MicroduckSitStandRlCfg,
)
from .microduck_velocity_rollers_env_cfg import (
    make_microduck_velocity_rollers_env_cfg,
    MicroduckRollersRlCfg,
)
from .microduck_velocity_swizzle_env_cfg import (
    make_microduck_velocity_swizzle_env_cfg,
    MicroduckSwizzleRlCfg,
)
from .microduck_roller_crouch_env_cfg import (
    make_microduck_roller_crouch_env_cfg,
    MicroduckRollerCrouchRlCfg,
)
from .microduck_roller_slope_env_cfg import (
    make_microduck_roller_slope_env_cfg,
    MicroduckRollerSlopeRlCfg,
)
from .microduck_roller_standup_env_cfg import (
    make_microduck_roller_standup_env_cfg,
    MicroduckRollerStandUpRlCfg,
)
from .microduck_spin_env_cfg import (
    make_microduck_spin_env_cfg,
    MicroduckSpinRlCfg,
)
from .microduck_roulade_env_cfg import (
    make_microduck_roulade_env_cfg,
    MicroduckRouladeRlCfg,
)
from .microduck_crouch_env_cfg import (
    make_microduck_crouch_env_cfg,
    MicroduckCrouchRlCfg,
)
from .backlash import make_backlash_variant

# Standard velocity task
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-MicroDuck",
    env_cfg=make_microduck_velocity_env_cfg(),
    play_env_cfg=make_microduck_velocity_env_cfg(play=True),
    rl_cfg=MicroduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Rough-MicroDuck",
    env_cfg=make_microduck_velocity_env_cfg(rough=True),
    play_env_cfg=make_microduck_velocity_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# VelStand — walking + fall recovery + body pose control in one policy.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-MicroDuck",
    env_cfg=make_microduck_velstand_env_cfg(),
    play_env_cfg=make_microduck_velstand_env_cfg(play=True),
    rl_cfg=MicroduckVelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-VelStand-Rough-MicroDuck",
    env_cfg=make_microduck_velstand_env_cfg(rough=True),
    play_env_cfg=make_microduck_velstand_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckVelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Stand-up task — robot starts inverted (lying on back) and must stand up
register_mjlab_task(
    task_id="Mjlab-StandUp-Flat-MicroDuck",
    env_cfg=make_microduck_standup_env_cfg(),
    play_env_cfg=make_microduck_standup_env_cfg(play=True),
    rl_cfg=MicroduckStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-StandUp-Rough-MicroDuck",
    env_cfg=make_microduck_standup_env_cfg(rough=True),
    play_env_cfg=make_microduck_standup_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# SitStand task — commanded sit ↔ stand in one policy, gently, head commandable
register_mjlab_task(
    task_id="Mjlab-SitStand-Flat-MicroDuck",
    env_cfg=make_microduck_sitstand_env_cfg(),
    play_env_cfg=make_microduck_sitstand_env_cfg(play=True),
    rl_cfg=MicroduckSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-SitStand-Rough-MicroDuck",
    env_cfg=make_microduck_sitstand_env_cfg(rough=True),
    play_env_cfg=make_microduck_sitstand_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Ground-pick task — crouch, touch the ground with the mouth tip, return to stand
register_mjlab_task(
    task_id="Mjlab-GroundPick-Flat-MicroDuck",
    env_cfg=make_microduck_ground_pick_env_cfg(),
    play_env_cfg=make_microduck_ground_pick_env_cfg(play=True),
    rl_cfg=MicroduckGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# BallKick task — kick a 70mm/15g ball forward hard with the right foot from a
# standing start (flat terrain only — a ball on rough terrain is another task).
register_mjlab_task(
    task_id="Mjlab-BallKick-Flat-MicroDuck",
    env_cfg=make_microduck_ball_kick_env_cfg(),
    play_env_cfg=make_microduck_ball_kick_env_cfg(play=True),
    rl_cfg=MicroduckBallKickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-GroundPick-Rough-MicroDuck",
    env_cfg=make_microduck_ground_pick_env_cfg(rough=True),
    play_env_cfg=make_microduck_ground_pick_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller skate velocity task (passive-wheel model; historical task id kept)
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-MicroDuck-Rollers",
    env_cfg=make_microduck_velocity_rollers_env_cfg(),
    play_env_cfg=make_microduck_velocity_rollers_env_cfg(play=True),
    rl_cfg=MicroduckRollersRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller SWIZZLE task — clean classic swizzle (symmetric, feet grounded).
register_mjlab_task(
    task_id="Mjlab-Velocity-Swizzle-MicroDuck",
    env_cfg=make_microduck_velocity_swizzle_env_cfg(),
    play_env_cfg=make_microduck_velocity_swizzle_env_cfg(play=True),
    rl_cfg=MicroduckSwizzleRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-RollerCrouch-Flat-MicroDuck",
    env_cfg=make_microduck_roller_crouch_env_cfg(),
    play_env_cfg=make_microduck_roller_crouch_env_cfg(play=True),
    rl_cfg=MicroduckRollerCrouchRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-RollerSlope-Flat-MicroDuck",
    env_cfg=make_microduck_roller_slope_env_cfg(),
    play_env_cfg=make_microduck_roller_slope_env_cfg(play=True),
    rl_cfg=MicroduckRollerSlopeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller STANDUP — se relever sur rollers (policy dédiée, départ au sol).
register_mjlab_task(
    task_id="Mjlab-RollerStandUp-Flat-MicroDuck",
    env_cfg=make_microduck_roller_standup_env_cfg(),
    play_env_cfg=make_microduck_roller_standup_env_cfg(play=True),
    rl_cfg=MicroduckRollerStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Spin task — rotation rapide sur place, sur rollers (slot ground-pick).
register_mjlab_task(
    task_id="Mjlab-Spin-Flat-MicroDuck",
    env_cfg=make_microduck_spin_env_cfg(),
    play_env_cfg=make_microduck_spin_env_cfg(play=True),
    rl_cfg=MicroduckSpinRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roulade — forward roll over the flat head top, land back on the feet.
register_mjlab_task(
    task_id="Mjlab-Roulade-Flat-MicroDuck",
    env_cfg=make_microduck_roulade_env_cfg(),
    play_env_cfg=make_microduck_roulade_env_cfg(play=True),
    rl_cfg=MicroduckRouladeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Crouch — the skill framework's worked example (skill_base.py, docs/adding_a_skill.md).
register_mjlab_task(
    task_id="Mjlab-Crouch-Flat-MicroDuck",
    env_cfg=make_microduck_crouch_env_cfg(),
    play_env_cfg=make_microduck_crouch_env_cfg(play=True),
    rl_cfg=MicroduckCrouchRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Backlash variants — ±1° serial gear play per servo + encoder-through-backlash
# actuator feedback and joint obs (see tasks/backlash.py). Each family keeps its
# base task's collision model: Velocity → robot_walk_backlash.xml,
# VelStand → robot_allcollisions_backlash.xml, StandUp → robot_groundcontact_backlash.xml. Obs/action dims are
# unchanged vs the base tasks.
from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG,
    MICRODUCK_BACKLASH_ROBOT_CFG,
    MICRODUCK_ROLLERS_BACKLASH_ROBOT_CFG,
    MICRODUCK_WALK_BACKLASH_ROBOT_CFG,
)

# (task_id, make_fn, make_kwargs, rl_cfg, backlash robot cfg). Task ids mirror
# the base ids with "-Backlash" inserted. Walk-model tasks get the walk
# backlash robot, roller tasks the wheels+backlash robot, the rest the
# groundcontact backlash robot — same model as their base task in each case.
_BL_GROUNDCONTACT = MICRODUCK_BACKLASH_ROBOT_CFG
_BL_WALK = MICRODUCK_WALK_BACKLASH_ROBOT_CFG
_BL_ROLLERS = MICRODUCK_ROLLERS_BACKLASH_ROBOT_CFG
_BL_ALLCOLLISIONS = MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG
_BACKLASH_TASKS = (
    ("Mjlab-Velocity-Flat-Backlash-MicroDuck", make_microduck_velocity_env_cfg, {}, MicroduckRlCfg, _BL_WALK),
    ("Mjlab-Velocity-Rough-Backlash-MicroDuck", make_microduck_velocity_env_cfg, {"rough": True}, MicroduckRlCfg, _BL_WALK),
    ("Mjlab-VelStand-Flat-Backlash-MicroDuck", make_microduck_velstand_env_cfg, {}, MicroduckVelStandRlCfg, _BL_ALLCOLLISIONS),
    ("Mjlab-VelStand-Rough-Backlash-MicroDuck", make_microduck_velstand_env_cfg, {"rough": True}, MicroduckVelStandRlCfg, _BL_ALLCOLLISIONS),
    ("Mjlab-StandUp-Flat-Backlash-MicroDuck", make_microduck_standup_env_cfg, {}, MicroduckStandUpRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-StandUp-Rough-Backlash-MicroDuck", make_microduck_standup_env_cfg, {"rough": True}, MicroduckStandUpRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-SitStand-Flat-Backlash-MicroDuck", make_microduck_sitstand_env_cfg, {}, MicroduckSitStandRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-SitStand-Rough-Backlash-MicroDuck", make_microduck_sitstand_env_cfg, {"rough": True}, MicroduckSitStandRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-GroundPick-Flat-Backlash-MicroDuck", make_microduck_ground_pick_env_cfg, {}, MicroduckGroundPickRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-GroundPick-Rough-Backlash-MicroDuck", make_microduck_ground_pick_env_cfg, {"rough": True}, MicroduckGroundPickRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-BallKick-Flat-Backlash-MicroDuck", make_microduck_ball_kick_env_cfg, {}, MicroduckBallKickRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Flat-Backlash-MicroDuck-Rollers", make_microduck_velocity_rollers_env_cfg, {}, MicroduckRollersRlCfg, _BL_ROLLERS),
    ("Mjlab-Velocity-Swizzle-Backlash-MicroDuck", make_microduck_velocity_swizzle_env_cfg, {}, MicroduckSwizzleRlCfg, _BL_ROLLERS),
    ("Mjlab-RollerCrouch-Flat-Backlash-MicroDuck", make_microduck_roller_crouch_env_cfg, {}, MicroduckRollerCrouchRlCfg, _BL_ROLLERS),
    ("Mjlab-RollerSlope-Flat-Backlash-MicroDuck", make_microduck_roller_slope_env_cfg, {}, MicroduckRollerSlopeRlCfg, _BL_ROLLERS),
)
for _task_id, _make_cfg, _kw, _rl_cfg, _robot_cfg in _BACKLASH_TASKS:
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=make_backlash_variant(_make_cfg(**_kw), _robot_cfg),
        play_env_cfg=make_backlash_variant(_make_cfg(play=True, **_kw), _robot_cfg),
        rl_cfg=_rl_cfg,
        runner_cls=MicroduckOnPolicyRunner,
    )

# SoCCat v1.4: the microduck velocity recipe on the SoCCat model.
from .soccat_velocity_env_cfg import SoccatRlCfg, make_soccat_velocity_env_cfg

register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-SoCCat",
    env_cfg=make_soccat_velocity_env_cfg(),
    play_env_cfg=make_soccat_velocity_env_cfg(play=True),
    rl_cfg=SoccatRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Experiment variants, all with free arms: why the v1.4 policy stands still.
for _suffix, _variant in (("MetalLegs", "metal_legs"), ("Light", "light"), ("Crouch", "crouch")):
    register_mjlab_task(
        task_id=f"Mjlab-Velocity-Flat-SoCCat-{_suffix}",
        env_cfg=make_soccat_velocity_env_cfg(variant=_variant),
        play_env_cfg=make_soccat_velocity_env_cfg(play=True, variant=_variant),
        rl_cfg=SoccatRlCfg,
        runner_cls=MicroduckOnPolicyRunner,
    )

# Mass curriculum: 737 g -> 1069 g, plus fixed-weight twins for evaluation.
from .soccat_velocity_env_cfg import make_soccat_mass_curriculum_env_cfg

register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-SoCCat-MassCurriculum",
    env_cfg=make_soccat_mass_curriculum_env_cfg(),
    play_env_cfg=make_soccat_mass_curriculum_env_cfg(play=True),
    rl_cfg=SoccatRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
for _g in (737, 995, 1069):
    register_mjlab_task(
        task_id=f"Mjlab-Velocity-Flat-SoCCat-Mass{_g}",
        env_cfg=make_soccat_mass_curriculum_env_cfg(fixed_mass_kg=_g / 1000),
        play_env_cfg=make_soccat_mass_curriculum_env_cfg(play=True, fixed_mass_kg=_g / 1000),
        rl_cfg=SoccatRlCfg,
        runner_cls=MicroduckOnPolicyRunner,
    )

# Exploration experiments: 995 g from scratch, one change each (soccat_experiments.py).
from .soccat_experiments import (
    SoccatExploreRlCfg,
    make_soccat_antifreeze_env_cfg,
)
from .symmetry import with_symmetry

# Mirror loss on (tasks/symmetry.py). Both names are the same function: every SoCCat task has the gait clock.
_SOCCAT_SYM = "mjlab_microduck.tasks.symmetry.soccat_symmetry"
_SOCCAT_CLOCK_SYM = "mjlab_microduck.tasks.symmetry.soccat_clock_symmetry"
for _suffix, _mk, _rl in (
    ("Explore", make_soccat_velocity_env_cfg, SoccatExploreRlCfg),
    ("Sym", make_soccat_velocity_env_cfg, with_symmetry(SoccatRlCfg, _SOCCAT_SYM)),
    ("AntiFreeze", make_soccat_antifreeze_env_cfg, SoccatRlCfg),
):
    register_mjlab_task(
        task_id=f"Mjlab-Velocity-Flat-SoCCat-{_suffix}",
        env_cfg=_mk(),
        play_env_cfg=_mk(play=True),
        rl_cfg=_rl,
        runner_cls=MicroduckOnPolicyRunner,
    )

# DeepMimic-style walking: imitation of a kinematic reference gait + gait clock obs (69-D actor).
from .soccat_mimic import make_soccat_mimic_env_cfg

SoccatClockSymRlCfg = with_symmetry(SoccatRlCfg, _SOCCAT_CLOCK_SYM)
for _suffix, _rl in (("Mimic", SoccatRlCfg), ("MimicSym", SoccatClockSymRlCfg)):
    register_mjlab_task(
        task_id=f"Mjlab-Velocity-Flat-SoCCat-{_suffix}",
        env_cfg=make_soccat_mimic_env_cfg(),
        play_env_cfg=make_soccat_mimic_env_cfg(play=True),
        rl_cfg=_rl,
        runner_cls=MicroduckOnPolicyRunner,
    )

# Hat: MimicSym with a random whole-body weight 995-1069 g per reset, plus fixed-weight eval twins.
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-SoCCat-MimicSymHat",
    env_cfg=make_soccat_mimic_env_cfg(mass_kg=(0.9954, 1.069)),
    play_env_cfg=make_soccat_mimic_env_cfg(play=True, mass_kg=(0.9954, 1.069)),
    rl_cfg=SoccatClockSymRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
for _g in (995, 1069, 1150):
    register_mjlab_task(
        task_id=f"Mjlab-Velocity-Flat-SoCCat-Mimic-Mass{_g}",
        env_cfg=make_soccat_mimic_env_cfg(mass_kg=(_g / 1000, _g / 1000)),
        play_env_cfg=make_soccat_mimic_env_cfg(play=True, mass_kg=(_g / 1000, _g / 1000)),
        rl_cfg=SoccatRlCfg,
        runner_cls=MicroduckOnPolicyRunner,
    )

# Mimic v2 reference (side steps to ~0.15 m/s), no mirror loss (Mimic matched MimicSym without it).
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-SoCCat-MimicV2",
    env_cfg=make_soccat_mimic_env_cfg(ref="v2"),
    play_env_cfg=make_soccat_mimic_env_cfg(play=True, ref="v2"),
    rl_cfg=SoccatRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

from dataclasses import replace as _dc_replace

# SoCCat v1.5: flexible tail, infill masses, 1.2 mm shells, BAM XL330 at P gain 400.
#   -V15            : the microduck velocity recipe (v1.4 froze with it at 995 g; kept as a baseline).
#   -V15-MimicV2SymHat: the v1.4 winner (v2 reference gait, mirror loss) with the same +15 % weight margin:
#                       942 g (the model) to 1085 g per reset.
#   -V15-Mimic-Mass<g>: fixed-weight evaluation twins.
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-SoCCat-V15",
    env_cfg=make_soccat_velocity_env_cfg(variant="v15"),
    play_env_cfg=make_soccat_velocity_env_cfg(play=True, variant="v15"),
    rl_cfg=_dc_replace(SoccatRlCfg, experiment_name="soccat_v15_velocity", run_name="soccat_v15_velocity"),
    runner_cls=MicroduckOnPolicyRunner,
)
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-SoCCat-V15-MimicV2SymHat",
    env_cfg=make_soccat_mimic_env_cfg(variant="v15", mass_kg=(0.9416, 1.085), ref="v2"),
    play_env_cfg=make_soccat_mimic_env_cfg(play=True, variant="v15", mass_kg=(0.9416, 1.085), ref="v2"),
    rl_cfg=_dc_replace(SoccatClockSymRlCfg, experiment_name="soccat_v15_mimic", run_name="soccat_v15_mimic"),
    runner_cls=MicroduckOnPolicyRunner,
)
# Arms within ~6 deg of rest instead of swinging; continue a finished MimicV2SymHat run (model_2999.pt) with it.
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-SoCCat-V15-QuietArms",
    env_cfg=make_soccat_mimic_env_cfg(variant="v15", mass_kg=(0.9416, 1.085), ref="v2", quiet_arms=True),
    play_env_cfg=make_soccat_mimic_env_cfg(play=True, variant="v15", mass_kg=(0.9416, 1.085), ref="v2", quiet_arms=True),
    rl_cfg=_dc_replace(SoccatClockSymRlCfg, experiment_name="soccat_v15_mimic", run_name="soccat_v15_quiet"),
    runner_cls=MicroduckOnPolicyRunner,
)
# Stairs and bumps; continue a quiet-arms run (model_5498.pt) with it.
register_mjlab_task(
    task_id="Mjlab-Velocity-Stairs-SoCCat-V15",
    env_cfg=make_soccat_mimic_env_cfg(variant="v15", mass_kg=(0.9416, 1.085), ref="v3", quiet_arms=True, stairs=True),
    play_env_cfg=make_soccat_mimic_env_cfg(play=True, variant="v15", mass_kg=(0.9416, 1.085), ref="v3", quiet_arms=True, stairs=True),
    rl_cfg=_dc_replace(SoccatClockSymRlCfg, experiment_name="soccat_v15_stairs", run_name="soccat_v15_stairs"),
    runner_cls=MicroduckOnPolicyRunner,
)
for _g in (942, 1015, 1085):
    register_mjlab_task(
        task_id=f"Mjlab-Velocity-Flat-SoCCat-V15-Mimic-Mass{_g}",
        env_cfg=make_soccat_mimic_env_cfg(variant="v15", mass_kg=(_g / 1000, _g / 1000), ref="v2"),
        play_env_cfg=make_soccat_mimic_env_cfg(play=True, variant="v15", mass_kg=(_g / 1000, _g / 1000), ref="v2"),
        rl_cfg=_dc_replace(SoccatRlCfg, experiment_name="soccat_v15_mimic", run_name="soccat_v15_mimic"),
        runner_cls=MicroduckOnPolicyRunner,
    )

# Combined candidate: v2 reference + mirror loss + random whole-body weight 995-1150 g per reset.
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-SoCCat-MimicV2SymHat",
    env_cfg=make_soccat_mimic_env_cfg(mass_kg=(0.9954, 1.15), ref="v2"),
    play_env_cfg=make_soccat_mimic_env_cfg(play=True, mass_kg=(0.9954, 1.15), ref="v2"),
    rl_cfg=SoccatClockSymRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# SoCCat v1.5 skills (tasks/soccat_skills_env_cfg.py): microduck's SitStand and StandUp tasks adapted to SoCCat.
#   -SitStand-...-V15-Crouch / -Rump: posture flag 0 = stand, 1 = sit (robot.yaml's crouch_sit / rump_sit).
#   -StandUp-...-V15: get up from face-down / face-up / side / crouch sit, then hold the stand.
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import MicroduckSitStandRlCfg as _MdSitRl
from mjlab_microduck.tasks.microduck_standup_env_cfg import MicroduckStandUpRlCfg as _MdUpRl
from mjlab_microduck.tasks.soccat_skills_env_cfg import make_soccat_sitstand_env_cfg, make_soccat_standup_env_cfg

for _pose, _suffix in (("crouch_sit", "Crouch"), ("rump_sit", "Rump")):
    register_mjlab_task(
        task_id=f"Mjlab-SitStand-Flat-SoCCat-V15-{_suffix}",
        env_cfg=make_soccat_sitstand_env_cfg(_pose),
        play_env_cfg=make_soccat_sitstand_env_cfg(_pose, play=True),
        rl_cfg=_dc_replace(_MdSitRl, wandb_project="soccat", experiment_name=f"soccat_v15_sit_{_suffix.lower()}",
                           run_name=f"soccat_v15_sit_{_suffix.lower()}"),
        runner_cls=MicroduckOnPolicyRunner,
    )
register_mjlab_task(
    task_id="Mjlab-StandUp-Flat-SoCCat-V15",
    env_cfg=make_soccat_standup_env_cfg(),
    play_env_cfg=make_soccat_standup_env_cfg(play=True),
    rl_cfg=_dc_replace(_MdUpRl, wandb_project="soccat", experiment_name="soccat_v15_standup",
                       run_name="soccat_v15_standup"),
    runner_cls=MicroduckOnPolicyRunner,
)

# SoCCat v1.5 Rise (tasks/soccat_rise_env_cfg.py): rock onto the feet with momentum, then stand. -NoAssist is the A/B
# without the fading lift. Same observations / actions as StandUp-V15, so soccat_skills_eval.py getup evaluates both.
from mjlab_microduck.tasks.soccat_rise_env_cfg import make_soccat_rise_env_cfg, stabilise_ppo


class SoccatRiseRunner(MicroduckOnPolicyRunner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        stabilise_ppo(self.alg)


# -Firm: firm floor and body contacts (the default soft ones were exploited, see firm_contacts).
# -Strict: -Firm plus the self-collision pairs the ground set lacks (SOCCAT_V15_STRICT_COLLISION).
# -Gentle: -Strict plus penalties on hard head / arm / trunk landings.
for _assist, _firm, _strict, _suffix in ((True, False, False, ""), (False, False, False, "-NoAssist"),
                                         (True, True, False, "-Firm"), (True, True, True, "-Strict"),
                                         (True, True, True, "-Gentle")):
    _g = _suffix == "-Gentle"
    _n = "soccat_v15_rise" + ("" if _assist else "_noassist") + ("_gentle" if _g else "_strict" if _strict else "_firm" if _firm else "")
    register_mjlab_task(
        task_id=f"Mjlab-Rise-Flat-SoCCat-V15{_suffix}",
        env_cfg=make_soccat_rise_env_cfg(assist=_assist, firm=_firm, strict=_strict, gentle=_g),
        play_env_cfg=make_soccat_rise_env_cfg(play=True, firm=_firm, strict=_strict, gentle=_g),
        rl_cfg=_dc_replace(_MdUpRl, wandb_project="soccat", experiment_name=_n, run_name=_n,
                           algorithm=_dc_replace(_MdUpRl.algorithm, entropy_coef=0.002)),
        runner_cls=SoccatRiseRunner,
    )

# SoCCat v1.5 kick (tasks/soccat_kick_env_cfg.py): microduck's BallKick on SoCCat, right foot, gear-load penalty.
from mjlab_microduck.tasks.soccat_kick_env_cfg import make_soccat_kick_env_cfg

register_mjlab_task(
    task_id="Mjlab-BallKick-Flat-SoCCat-V15",
    env_cfg=make_soccat_kick_env_cfg(),
    play_env_cfg=make_soccat_kick_env_cfg(play=True),
    rl_cfg=_dc_replace(MicroduckBallKickRlCfg, wandb_project="soccat", experiment_name="soccat_v15_kick",
                       run_name="soccat_v15_kick", max_iterations=3000,
                       algorithm=_dc_replace(MicroduckBallKickRlCfg.algorithm, entropy_coef=0.005)),
    runner_cls=SoccatRiseRunner,
)
