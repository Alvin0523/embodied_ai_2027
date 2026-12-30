"""Verify changing the first grip reference and enforcing descent limits on recorded observations."""
from wipe_anchor import *
from geometry import encode
from pathlib import Path
p=next(Path('out/wipe/assisted').glob('w6-0-*'))
z=np.load(p/'robot.npz');cmd=np.load(p/'trace.npz')['cmd']
for k in [0,1]:
    for zone in [None,'left','right']:
        a=Anchor('onpolicy',k,clearance=1.38974,zone=zone)
        for t in range(0,2104,4):
            obs=dict(joint_pos=z['q'][t//4],eef_pos=z['p'][t//4],eef_quat=z['r'][t//4],gripper_pos=z['g'][t//4])
            a.observe(obs,cmd[t:t+4])
            if t<1568:continue
            ref=encode(torch.tensor(cmd[t-1:t]),None,'absolute6')[:,:18]
            y=ref.repeat(4,1);vel=torch.zeros(4,3)
            a.correct(obs,ref,torch.ones(18)*.04,y,vel)
            assert torch.isfinite(y).all() and torch.isfinite(vel).all()
            if not zone and k==0 and t==1568:original=a.first
        if zone:
            assert abs(np.linalg.norm(a.first-original)-np.linalg.norm(a.offset))<.002
            a.first=a.pose(obs)[0].copy()
            a.correct(obs,ref,torch.ones(18)*.04,y,vel)
            assert ref[0,5]-a.rate-1.e-5 <= y[0,5]<=ref[0,5]
        print('passed',k,zone)
