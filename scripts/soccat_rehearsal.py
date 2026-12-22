#!/usr/bin/env python3
"""SoCCat deployment rehearsal on CPU MuJoCo.

Runs an exported SoCCat ONNX policy the way a robot runtime would: plain MuJoCo (not the warp
training env), the BAM XL330 actuator with the training command delay (reused from
infer_policy.py), and the observation assembled by hand from sensors:

    base_ang_vel (imu gyro, 3) | projected_gravity (3) | joint_pos - STAND (16) | joint_vel (16)
    | last_action (16) | twist (3) | head 2 = 0, sit flag 0, body 6 = 0 | gait clock (2)

(docs/obs_contract.md). The gait clock is something the runtime makes up itself:
phase += control_dt / period every 50 Hz step (wrapped to [0, 1)), observed as
[sin 2*pi*phase, cos 2*pi*phase]. The period comes from the reference gait table (0.4 s).
Older policies (67-D without the clock, 69-D with it, 4 head slots and no sit flag) still run as they are.

Headless: scripted command segments, per-segment achieved velocity / falls / foot lift, optional
video. Example:
    uv run scripts/soccat_rehearsal.py ../eval/soccat-mimic/soccat-mimic-1499.onnx \
        --segments "0,0,0:2 0.2,0,0:4 0,0.15,0:3 0,0,0.8:3 0.2,0,0.5:3 0,0,0:2" --video out.mp4
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mujoco  # noqa: E402
import onnxruntime as ort  # noqa: E402

import infer_policy as ip  # noqa: E402  (BAM loader + command delay, the training actuator)
from mjlab_microduck.robot.specs import ROBOT_CHOICES, SOCCAT_LEGACY_OBS_LENS, get_spec, spec_for_onnx  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REF_GAIT = ROOT / "src/mjlab_microduck/robot/soccat/ref_gait.npz"
DECIMATION, PHYS_DT = 4, 0.005
CONTROL_DT = DECIMATION * PHYS_DT


class GaitClock:
    """The runtime side of the gait clock: a free-running phase at a fixed period."""

    def __init__(self, period: float, phase0: float = 0.0):
        self.period, self.phase = period, phase0

    def obs(self) -> np.ndarray:
        a = 2 * np.pi * self.phase
        return np.array([np.sin(a), np.cos(a)], dtype=np.float32)

    def step(self, dt: float) -> None:
        self.phase = (self.phase + dt / self.period) % 1.0


def parse_segments(s: str):
    out = []
    for seg in s.split():
        cmd, dur = seg.split(":")
        out.append((np.array([float(v) for v in cmd.split(",")], dtype=np.float32), float(dur)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx")
    ap.add_argument("--segments", default="0,0,0:2 0.2,0,0:4 -0.2,0,0:3 0,0.15,0:3 0,0,0.8:3 0.2,0,0.5:3 0,0,0:2",
                    help='"vx,vy,wz:seconds ..." (default: stand, fwd, back, side, turn, curve, stand)')
    ap.add_argument("--clock-period", type=float, default=None,
                    help="gait clock period (s); default: the reference gait's, not used for an old 67-D policy")
    ap.add_argument("--clock-phase0", type=float, default=0.0)
    ap.add_argument("--robot", choices=[r for r in ROBOT_CHOICES if r.startswith("soccat")], default=None,
                    help="SoCCat model (default: the ONNX's robot_model_version tag, else v1.4)")
    ap.add_argument("--plastic-gears", action="store_true",
                    help="all-plastic XL330 (default: the gears the model's tasks train with)")
    ap.add_argument("--kp-fw", type=float, default=None, help="XL330 P gain (default: the model's, v1.4 200 / v1.5 400)")
    ap.add_argument("--vin", type=float, default=7.4, help="servo supply (V); the robot's is 5, policies up to 2026-12-22 trained at 6.5-8.2")
    ap.add_argument("--no-delay", action="store_true", help="drop the 15-30 ms BAM command delay (NOT as trained)")
    ap.add_argument("--mass-kg", type=float, default=None, help="scale every body's mass/inertia to this total")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", default=None)
    args = ap.parse_args()

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    in_name, out_name = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    obs_dim = sess.get_inputs()[0].shape[-1]
    if obs_dim not in (get_spec("soccat").obs_len, *SOCCAT_LEGACY_OBS_LENS):
        sys.exit(f"expected a {get_spec('soccat').obs_len}-D SoCCat policy (or an older 67-D / 69-D one), got {obs_dim}")
    clock = None
    if obs_dim != 67:
        period = args.clock_period or float(np.load(REF_GAIT)["period"])
        clock = GaitClock(period, args.clock_phase0)
    print(f"policy {args.onnx}: obs {obs_dim}-D, gait clock {'period %.3f s' % clock.period if clock else 'none'}")

    spec = get_spec(args.robot) if args.robot else spec_for_onnx(args.onnx, default="soccat")
    if spec.name != "soccat":
        sys.exit(f"{args.onnx} is a {spec.name} policy")
    metal = spec.metal_gears and not args.plastic_gears
    kp_fw = args.kp_fw or spec.kp_fw
    print(f"SoCCat {spec.model_version}: P gain {kp_fw:g}, {'metal-gear hip pitch/knee' if metal else 'all-plastic'} XL330")
    bam_model = ip.load_bam_model(kp_fw, args.vin, ip.BAM_MAX_CURRENT)
    model, data, bam, _ = ip.load_mujoco_with_bam(
        str(spec.scene_xml), bam_model, PHYS_DT, None, ip.BAM_VIN_MIN,
        per_joint_motors=ip.BAM_PER_JOINT_MOTORS if metal else ())
    if args.mass_kg:
        s = args.mass_kg / model.body_mass[1:].sum()
        model.body_mass[1:] *= s
        model.body_inertia[1:] *= s
    print(f"mass {model.body_mass[1:].sum() * 1000:.0f} g")

    nu = model.nu
    # The policy sees joints in MuJoCo joint order (as mjlab trains it); ctrl and the STAND keyframe's ctrl are
    # in actuator order, which differs at the arms on v1.4. The model's joint lookup table (joint_map.yaml, via
    # the spec) maps between them: observe in policy order, send targets in ctrl order.
    spec.check_actuators([model.joint(int(model.actuator_trnid[i, 0])).name for i in range(nu)])
    to_act = np.array(spec.policy_index_of_ctrl)               # policy index of each ctrl slot
    qadr = [int(model.joint(n).qposadr[0]) for n in spec.joint_names]
    dadr = [int(model.joint(n).dofadr[0]) for n in spec.joint_names]
    key = model.key("STAND")
    default_act = np.array(key.ctrl, dtype=np.float32)
    default = spec.from_ctrl(default_act).astype(np.float32)  # policy order
    trunk = model.body("trunk_base").id
    gyro_adr = model.sensor_adr[model.sensor("imu_ang_vel").id]
    feet = [model.site("left_foot").id, model.site("right_foot").id]

    mujoco.mj_resetDataKeyframe(model, data, key.id)
    data.qpos[2] += 0.005
    mujoco.mj_forward(model, data)
    bam.reset(data.qpos)
    delay = None
    if not args.no_delay:
        delay = ip.BamCommandDelay(ip.BAM_DELAY_MIN_LAG, ip.BAM_DELAY_MAX_LAG, seed=args.seed)
        delay.reset(default_act)
    last_action = np.zeros(nu, dtype=np.float32)

    def observe(cmd):
        q = data.xquat[trunk]
        g = ip.PolicyInference.quat_rotate_inverse(None, q, np.array([0.0, 0.0, -1.0]))
        parts = [data.sensordata[gyro_adr:gyro_adr + 3], g, data.qpos[qadr] - default, data.qvel[dadr],
                 last_action, cmd]
        parts.append(np.zeros(obs_dim - sum(map(len, parts)) - (2 if clock is not None else 0)))   # head, sit flag, body
        if clock is not None:
            parts.append(clock.obs())
        return np.concatenate(parts).astype(np.float32)[None]

    renderer = cam = frames = None
    if args.video:
        os.environ.setdefault("MUJOCO_GL", "egl")
        renderer = mujoco.Renderer(model, 360, 480)
        cam = mujoco.MjvCamera()
        cam.type, cam.trackbodyid, cam.distance, cam.azimuth, cam.elevation = (
            mujoco.mjtCamera.mjCAMERA_TRACKING, trunk, 0.6, 150, -20)
        frames = []

    print(f"{'command (vx,vy,wz)':>22} | {'vx':>6} {'vy':>6} {'wz':>6} | {'lift mm':>7} | fell")
    fell_any = False
    for cmd, dur in parse_segments(args.segments):
        n = int(round(dur / CONTROL_DT))
        v, lift, fell = [], [], False
        zmin = [data.site_xpos[f][2] for f in feet]
        for k in range(n):
            action = sess.run([out_name], {in_name: observe(cmd)})[0][0].astype(np.float32)
            last_action = action
            target = (default + action)[to_act]
            if delay is not None:
                delay.command = np.array(target, dtype=float)
            else:
                bam.q_target[:] = target
            for _ in range(DECIMATION):
                if delay is not None:
                    delay.apply(bam)
                bam.update()
                mujoco.mj_step(model, data)
            if clock is not None:
                clock.step(CONTROL_DT)
            R = data.xmat[trunk].reshape(3, 3)
            if k >= n // 3:  # skip the transient after a command change
                lin = R.T @ data.qvel[0:3]
                ang = R.T @ data.qvel[3:6]
                v.append([lin[0], lin[1], ang[2]])
                lift.append([data.site_xpos[f][2] for f in feet])
            if R[2, 2] < 0.5 or data.xpos[trunk][2] < 0.06:
                fell = True
            if frames is not None and k % 2 == 0:
                renderer.update_scene(data, cam)
                frames.append(renderer.render().copy())
        v = np.mean(v, axis=0)
        lift_mm = (np.max(lift, axis=0) - np.min(lift, axis=0)).mean() * 1000
        fell_any |= fell
        print(f"{np.array2string(cmd, precision=2, separator=','):>22} | {v[0]:+6.3f} {v[1]:+6.3f} {v[2]:+6.3f} | "
              f"{lift_mm:7.1f} | {'YES' if fell else 'no'}")

    if frames:
        import subprocess
        p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                              "-s", "480x360", "-r", str(round(1 / (2 * CONTROL_DT))), "-i", "-",
                              "-pix_fmt", "yuv420p", args.video], stdin=subprocess.PIPE)
        for f in frames:
            p.stdin.write(f.tobytes())
        p.stdin.close()
        p.wait()
        print("video:", args.video)
    sys.exit(1 if fell_any else 0)


if __name__ == "__main__":
    main()
