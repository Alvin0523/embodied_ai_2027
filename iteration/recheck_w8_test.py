from wipe_anchor import *
from geometry import encode
from pathlib import Path
for p in sorted(Path('out/wipe/assisted').glob('w7-*/summary.json')):
    import json
    spec=json.load(open(p));z=np.load(p.parent/'robot.npz');cmd=np.load(p.parent/'trace.npz')['cmd']
    ctrl=Anchor('onpolicy',spec['seed'],clearance=spec['clearance'],zone=spec['zone'])
    change=[]
    for t in range(0,2416,4):
        obs=dict(joint_pos=z['q'][t//4],eef_pos=z['p'][t//4],eef_quat=z['r'][t//4],gripper_pos=z['g'][t//4])
        ctrl.observe(obs,cmd[t:t+4])
        if t<spec['cut']:continue
        ref=encode(torch.tensor(cmd[t-1:t]),None,'absolute6')[:,:18]
        y=ref.repeat(4,1);vel=torch.zeros(4,3)
        ctrl.correct(obs,ref,torch.ones(18)*.04,y,vel)
        if ctrl.log[-1][4]>ctrl.log[-1][5]+.02:change.append(float(y[0,5]-ref[0,5]))
    print(p.parent.name,len(change),min(change),max(change),flush=True)
    assert len(change)>35 and min(change)>=-ctrl.rate-1e-6 and max(change)<=1e-6 and min(change)<-.005
