from wipe_anchor import *
from wipe_tilt import Pivot
from geometry import encode
from pathlib import Path
import json
for p in sorted(Path('out/wipe/assisted').glob('w11-*/summary.json')):
    s=json.load(open(p));z=np.load(p.parent/'robot.npz');cmd=np.load(p.parent/'trace.npz')['cmd']
    ctrl=Anchor('onpolicy',s['seed'],clearance=s['clearance'],zone=s['zone'])
    ctrl.pivot=Pivot(s['zone']);ctrl.local_low=True;ctrl.dwell=True;ctrl.unload_enabled=True;ctrl.min_samples=6
    for t in range(0,s['lost'],4):
        obs=dict(joint_pos=z['q'][t//4],eef_pos=z['p'][t//4],eef_quat=z['r'][t//4],gripper_pos=z['g'][t//4])
        ctrl.observe(obs,cmd[t:t+4])
        if t<s['cut']:continue
        ref=encode(torch.tensor(cmd[t-1:t]),None,'absolute6')[:,:18]
        y=ref.repeat(4,1);vel=torch.ones(4,3)*.008
        ctrl.correct(obs,ref,torch.ones(18)*.04,y,vel)
        if hasattr(ctrl,'withdraw'):
            assert not vel.any() and 0.<float(y[0,5]-ref[0,5])<ctrl.rate+.00001
            break
    print(p.parent.name,t/50,s['scores']['4b_wipe_floor'],(s['lost']-12)/50)
    assert t<s['lost']-12 and ctrl.withdraw==s['contact_index']+5
