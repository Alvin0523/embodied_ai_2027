from wipe_anchor import *
from geometry import encode
from pathlib import Path
for j in [0,2]:
    p=next(Path('out/wipe/assisted').glob('w1-'+str(j)+'-*'))
    z=np.load(p/'robot.npz');cmd=np.load(p/'trace.npz')['cmd']
    for s in [0,1]:
        for key in ['demo','aggregate','disagree']:
            anchor=Anchor(key,s)
            for t in np.arange(0,len(cmd)-4,4):
                obs=dict(joint_pos=z['q'][t//4],eef_pos=z['p'][t//4],eef_quat=z['r'][t//4])
                anchor.observe(obs,cmd[t:t+4])
                if anchor.grips==2:
                    ref=encode(torch.tensor(cmd[t-1:t]),None,'absolute6')[:,:18]
                    y=ref.repeat(4,1);vel=torch.zeros(4,3)
                    anchor.correct(obs,ref,torch.ones(18)*.02,y,vel)
                    assert torch.isfinite(y).all() and vel.norm(dim=1).max()<.65
                    if len(anchor.log)>2:break
            assert len(anchor.log)==3
            print(j,key,s,np.round(anchor.log[0],3),flush=True)
