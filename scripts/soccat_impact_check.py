"""Peak floor force per body part in a fall and in the get-up after it (plain MuJoCo, playground sim). Run from the
playground worktree: python soccat_impact_check.py <seed> [getup.onnx]"""
import sys,math,collections,numpy as np,mujoco
from pathlib import Path
sys.path[:0]=['playground','scripts','src']
import sim as P
from policies import PolicyRegistry,OnnxVelocityPolicy
c=P.SimCore(PolicyRegistry(Path('playground/policies_v15.json')),seed=int(sys.argv[1]),firm_floor=True); c.log=lambda *_:None
if len(sys.argv)>2: c.getup_policy=OnnxVelocityPolicy(sys.argv[2])
m,d=c.model,c.data; fl=m.geom('floor').id; B=lambda g:m.body(m.geom_bodyid[g]).name
part=lambda n:'head' if n in('head_pitch','neck_yaw') else 'arms' if 'shoulder' in n else 'trunk' if n=='trunk_base' else 'feet/legs' if any(k in n for k in('hip','knee','ankle')) else None
tot=None; orig=mujoco.mj_step; ff=np.zeros(6)
def step(M,D):   # net normal force per body part, every physics step (the same measure training uses)
    orig(M,D); s=collections.Counter()
    for i in range(D.ncon):
        k=D.contact[i]
        if fl in(k.geom1,k.geom2):
            p=part(B(k.geom2 if k.geom1==fl else k.geom1))
            if p: mujoco.mj_contactForce(M,D,i,ff); s[p]+=ff[0]
    for p,v in s.items(): cur[p]=max(cur[p],v)
P.mujoco.mj_step=step; res={'fall':[],'getup':[]}
for k in range(8):
    a=2*math.pi*k/8+.2; cur=collections.Counter(); c.reset_robot(0.,0.,0.)
    for t in range(75): c.cmd[:]=(.15,0,0); c.step()
    cur=collections.Counter(); c.push(11*math.cos(a),11*math.sin(a),0,duration=.12)
    while not c.fallen and t<400: c.step(); t+=1
    while c.fallen and c.getup is None and t<600: c.step(); t+=1
    res['fall'].append(cur); cur=collections.Counter()
    while c.fallen and t<1500: c.step(); t+=1
    res['getup'].append(cur)
for k,v in res.items(): print(sys.argv[1],Path(sys.argv[2]).stem if len(sys.argv)>2 else 'default',k,{p:(round(float(np.median([x[p] for x in v]))),round(max(x[p] for x in v))) for p in('head','arms','trunk','feet/legs')},'(median,max N)',flush=True)
