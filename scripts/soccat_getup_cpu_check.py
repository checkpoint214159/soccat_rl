"""Independent plain-MuJoCo check: settle 1.5 s motionless in each start, then hand over to the policy for 6 s."""
import sys, math, json, numpy as np, mujoco
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ('playground', 'scripts', 'src')]
import sim as P
from policies import OnnxVelocityPolicy, PolicyRegistry
onnx, N, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
reg = PolicyRegistry(ROOT / 'playground/policies_v15.json')
core = P.SimCore(reg, seed=int(sys.argv[4]) if len(sys.argv) > 4 else 0)
pol = OnnxVelocityPolicy(onnx); m, d = core.model, core.data; rng = np.random.default_rng(core and 1)
core.log = lambda *_: None
import os, collections
print('floor solref', m.geom_solref[0], 'robot solref', np.unique(m.geom_solref[list({g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]]==core.trunk and m.geom_contype[g]})],axis=0).tolist(), 'solimp', np.unique(m.geom_solimp,axis=0).tolist(), 'dt', m.opt.timestep, 'o_solref', m.opt.o_solref, 'pairs', m.npair)
if os.environ.get('STIFF'):
    tc=float(os.environ['STIFF']); sub=int(os.environ.get("SUB") or max(1,round(m.opt.timestep/(tc/2.5))))
    m.geom_solref[:]=[tc,1.0]; m.geom_solimp[:]=[.95,.99,.001,.5,2]; m.pair_solref[:]=[tc,1.0] 
    SUB=sub; m.opt.timestep/=sub; print('stiff: timeconst',tc,'substeps',sub,'dt',m.opt.timestep)
else: SUB=1
robot = {g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == core.trunk}
if os.environ.get('TRAIN_MODEL'):   # .mjb of the training env: use its reduced collision set / friction / solver budget
    A = mujoco.MjModel.from_binary_path(os.environ['TRAIN_MODEL']); what = os.environ.get('MATCH', 'coll,fric,iter').split(',')
    ia = {A.geom(i).name.split('/')[-1]: i for i in range(A.ngeom)}
    for g in robot:
        i = ia.get(m.geom(g).name)
        if i is None: continue
        if 'coll' in what: m.geom_contype[g], m.geom_conaffinity[g], m.geom_priority[g] = A.geom_contype[i], A.geom_conaffinity[i], A.geom_priority[i]
        if 'fric' in what: m.geom_friction[g] = A.geom_friction[i]
    if 'coll' in what:
        f = m.geom('floor').id; t = A.geom('terrain').id; m.geom_contype[f], m.geom_conaffinity[f] = A.geom_contype[t], A.geom_conaffinity[t]
        for b in range(m.nbody):   # the broad phase uses masks cached per body
            gs = np.where(m.geom_bodyid == b)[0]
            m.body_contype[b], m.body_conaffinity[b] = (int(np.bitwise_or.reduce(x[gs])) if len(gs) else 0 for x in (m.geom_contype, m.geom_conaffinity))
    if 'iter' in what: m.opt.iterations, m.opt.ls_iterations, m.opt.integrator = A.opt.iterations, A.opt.ls_iterations, A.opt.integrator
gn=lambda g:(m.geom(g).name or m.body(m.geom_bodyid[g]).name)
deep=collections.defaultdict(float); deepset=collections.defaultdict(float)
RUMP = np.zeros(16); RUMP[:10] = [0, 0, -1.5051, -.0049, .8021, 0, 0, 1.5051, .0049, -.8021]
home = core.default_policy.copy()
STARTS = {'rump': (-.40, .0653, RUMP), 'face_down': (math.pi/2, .10, home), 'face_up': (-math.pi/2, .10, home), 'side': (0, .10, home)}
core.delay.min_lag, core.delay.max_lag = core.delay.min_lag * SUB, core.delay.max_lag * SUB   # same milliseconds
if os.environ.get('START'): STARTS = {os.environ['START']: STARTS[os.environ['START']]}
def ctl(target):
    core.delay.command = np.array(target[core.policy_index_of_actuator], float)
    for _ in range(P.DECIMATION * SUB):   # motor model and delay run every physics step, as in training
        core.delay.apply(core.bam); core.bam.update(); mujoco.mj_step(m, d)
NOISE = float(os.environ.get('NOISE', 0))   # action noise std: training samples with ~0.17, deployment does not
VLAG = int(os.environ.get('VLAG', 1))   # policy steps of joint-velocity delay: training always delays it by 1 (20 ms)
def signals():
    sg = core._signals(); q = core.__dict__.setdefault('_vq', []); q.append(sg.joint_vel); del q[:-1 - VLAG]
    sg.joint_vel = q[0]; return sg
res, trace = {}, {}
for name, (pitch, z, q) in STARTS.items():
    rows = []
    for k in range(N):
        core.reset_robot(0., 0., 0.)
        p, roll = pitch + rng.normal(0, .08), rng.normal(0, .04) + (math.pi/2*rng.choice([-1, 1]) if name == 'side' else 0)
        cr, sr, cp, sp = math.cos(roll/2), math.sin(roll/2), math.cos(p/2), math.sin(p/2)
        d.qpos[2] = z; d.qpos[3:7] = [cr*cp, sr*cp, cr*sp, -sr*sp]
        tgt = np.clip(q + rng.normal(0, .05, 16), *m.jnt_range[[m.joint(n).id for n in core.spec.joint_names]].T)
        for i in range(1, 5):   # tail bent clear of the floor, as in training (TAIL_BEND)
            d.qpos[m.joint(f'passive_tail{i}_pitch').qposadr[0]] = {'rump': .8, 'face_up': -.6}.get(name, .2)
        d.qpos[core.qadr] = tgt; d.qvel[:] = 0; mujoco.mj_forward(m, d); core.bam.reset(d.qpos)
        for _ in range(75): ctl(tgt)
        R = lambda: d.xmat[core.trunk].reshape(3, 3)
        tilt0, z0, v0 = math.degrees(math.acos(np.clip(R()[2, 2], -1, 1))), d.xpos[core.trunk][2], abs(d.qvel[:6]).max()
        rest=min([c.dist for c in d.contact[:d.ncon]]+[0])*1000; core._vq = []; pol.reset(); tl, zs, jv, wmax, pen, spen, en, tr = [], [], 0, 0, 0, 0, 0, []
        for t in range(300):
            ctl(home + pol.act(signals(), np.zeros(3, np.float32)) + NOISE * rng.normal(size=16))
            assert not d.xfrc_applied.any()
            tl.append(math.degrees(math.acos(np.clip(R()[2, 2], -1, 1)))); zs.append(float(d.xpos[core.trunk][2]))
            jv = max(jv, abs(d.qvel[core.dadr]).max()); wmax = max(wmax, np.linalg.norm(d.qvel[3:6]))
            for c in d.contact[:d.ncon]:
                a, b = c.geom1 in robot, c.geom2 in robot
                key=name+':'+' | '.join(sorted((gn(c.geom1),gn(c.geom2)))); deep[key]=min(deep[key],c.dist*1000)
                if a and b: spen = min(spen, c.dist)
                elif a or b: pen = min(pen, c.dist)
            if k == 0: tr.append(d.qpos[:core.nq_robot].copy())
        up = (np.array(tl) < 30) & (np.array(zs) > .8*.1168); ok = bool(up[-50:].all())
        rows.append(dict(ok=ok, rest=rest, t=(0.02*(np.where(~up)[0][-1]+1) if ok and (~up).any() else None), tilt0=tilt0, z0=z0*1000, v0=v0,
                         end_tilt=tl[-1], end_z=zs[-1]*1000, zmax=max(zs)*1000, jv=float(jv), w=float(wmax), pen=pen*1000, spen=spen*1000))
        if k == 0: trace[name] = np.array(tr)
    f = lambda k, fn=np.median: round(float(fn([r[k] for r in rows if r[k] is not None] or [np.nan])), 2)
    res[name] = dict(up_pct=100*np.mean([r['ok'] for r in rows]), n=N, t_up_s=f('t'), start_tilt=f('tilt0'), start_z=f('z0'), start_speed=f('v0', np.max),
        end_tilt=f('end_tilt'), end_z=f('end_z'), peak_z=f('zmax', np.max), peak_joint_vel=f('jv', np.max), peak_spin=f('w', np.max), rest_pen_mm=f('rest', np.min), floor_pen_med=f('pen'), floor_penetration_mm=f('pen', np.min), self_overlap_mm=f('spen', np.min))
    print(name, json.dumps(res[name]), flush=True)
if not os.environ.get('STIFF'): print(sorted(((round(v,1),k) for k,v in deep.items()))[:14])
np.savez(out, **trace)
