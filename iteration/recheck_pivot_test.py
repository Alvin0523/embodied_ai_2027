from wipe_anchor import *
from geometry import encode,decode
from wipe_tilt import Pivot
from pathlib import Path
import json
cap=torch.load('out/wipe/models/0.pt',weights_only=True,map_location='cpu')['cap']
def test():
    print('limits',cap[3:6])
    for p in sorted(Path('out/wipe/assisted').glob('w8-*/summary.json')):
        s=json.load(open(p));z=np.load(p.parent/'robot.npz');cmd=np.load(p.parent/'trace.npz')['cmd']
        ctrl=Anchor('onpolicy',s['seed'],clearance=s['clearance'],zone=s['zone'])
        ctrl.pivot=Pivot(s['zone']);ctrl.local_low=True
        out=None;gaps=[]
        for t in range(0,min(s['lost'] or s['steps'],s['steps']),4):
            obs=dict(joint_pos=z['q'][t//4],eef_pos=z['p'][t//4],eef_quat=z['r'][t//4],gripper_pos=z['g'][t//4])
            ctrl.observe(obs,cmd[t:t+4])
            if t<s['cut']:continue
            ref=encode(torch.tensor(cmd[t-1:t]),None,'absolute6')[:,:18]
            if out is not None:ref[:,12:18]=out
            backup=ref[:,12:18].clone()
            y=ref.repeat(4,1);vel=torch.zeros(4,3)
            ctrl.correct(obs,ref,cap,y,vel)
            out=y[0,12:18]
            assert torch.all((y[:,3:6]-ref[:,3:6]).abs()<=cap[3:6]+1e-5)
            a=decode(torch.cat((y,torch.ones(4,6)),1),None,'absolute6')
            r=mat(a[0,10:14])
            assert torch.isfinite(a).all() and abs(float(torch.det(r))-1)<1.e-4
            gaps.append(np.degrees(np.arccos(np.clip(r[:,0].numpy()@ctrl.pivot.axis,-1.,1.))))
        print(p.parent.name,len(gaps),gaps[0],gaps[-1],flush=True)
        assert gaps[-1]<1 and np.diff(gaps).max()<.06
if __name__=='__main__':test()
