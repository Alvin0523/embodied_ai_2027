from wipe_anchor import *
from geometry import encode
from wipe_tilt import Pivot
from pathlib import Path
import json
p=next(Path('out/wipe/assisted').glob('w10-0-*/summary.json'))
s=json.load(open(p));z=np.load(p.parent/'robot.npz');cmd=np.load(p.parent/'trace.npz')['cmd']
ctrl=Anchor('onpolicy',s['seed'],clearance=s['clearance'],zone=s['zone'])
ctrl.pivot=Pivot(s['zone']);ctrl.local_low=True;ctrl.dwell=True;ctrl.unload_enabled=True
for t in range(0,2556,4):
    obs=dict(joint_pos=z['q'][t//4],eef_pos=z['p'][t//4],eef_quat=z['r'][t//4],gripper_pos=z['g'][t//4])
    ctrl.observe(obs,cmd[t:t+4])
    if t<s['cut']:continue
    ref=encode(torch.tensor(cmd[t-1:t]),None,'absolute6')[:,:18]
    y=ref.repeat(4,1);vel=torch.ones(4,3)*.008
    ctrl.correct(obs,ref,torch.ones(18)*.04,y,vel)
    if t<2520:assert not hasattr(ctrl,'seat')
    elif t<2548:assert not vel.any() and torch.allclose(y[:,3:6],ctrl.seat)
    else:assert not vel.any() and 0.<float(y[0,5]-ref[0,5])<ctrl.rate+.00001
print(s['cut']+4*ctrl.contact_index,ctrl.seat)
assert s['cut']+4*ctrl.contact_index==2520

assert s['cut']+4*ctrl.withdraw==2548
print('pressure-based withdrawal',s['cut']+4*ctrl.withdraw)
del ctrl.withdraw
ctrl.count=0
for step in range(12):
    ctrl.unload(ref,torch.ones(18)*.04,y,.013 if step!=6 else 0.,.01,.926)
assert not hasattr(ctrl,'withdraw')
