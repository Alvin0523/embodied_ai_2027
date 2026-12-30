"""Counterfactual check of servo inputs and local correction signs. No new physics."""
from pathlib import Path
from types import SimpleNamespace as NS
import json
import numpy as np
import torch
from feedback_memory import install
from feedback_seat_cache import video,cv2
from rim_follow import VisualFinish
from geometry import encode
from g1_world_codec import observe
from scipy.spatial.transform import Rotation

def check(f):
    s=json.loads(f.read_text())
    t=s['release'] or 968
    a=np.load(f.with_name('trace.npz'))['cmd']
    first=np.flatnonzero((a[:t,15]<0)&np.r_[True,a[:t-1,15]>=0])[-1]
    z=np.load(f.with_name('robot.npz'))
    modes=('initial','calibrated','map','axis')
    models={}
    def make(key):
        p=NS(rim=VisualFinish(True,False),predict=None,pack=None,pack_mode='original',
            drop_gate=NS(dropped=False),cmd=[],grasp_tick=first)
        h=install(p,'calibrated') if key!='initial' else None
        if key in ('map','axis'):
            from feedback_occlusion import install as extra
            p.m=extra(p,key=='axis')
        return p,h
    for key in modes:models[key]=make(key)
    start=s['carry']
    v=video(f.parent,start,'first_person')
    entries=[]
    for tick in range(first,t+1,4):
        j=tick//4
        raw=z['q'][j];g=z['g'][j]
        obs=dict(joint_pos=raw,eef_pos=z['p'][j],eef_quat=z['r'][j],gripper_pos=g)
        if tick>=start:
            assert v.grab()
            rgb=cv2.cvtColor(v.retrieve()[1],cv2.COLOR_BGR2RGB)
            if tick<t:
                for _ in range(3):assert v.grab()
            _,B=observe(raw,z['p'][j],z['r'][j])
            cmd=torch.from_numpy(a[first:tick].copy())
        outputs={}
        for mode,(p,h) in models.items():
            if tick<s['carry']:
                if h:h.remember(obs,tick)
                p.rim.observe(raw,float(g[1]))
                continue
            if h:h.update(p,obs)
            if tick<start:continue
            p.cmd.append(1)
            y=encode(cmd[-1:],None,'absolute6')[:,:18].clone()
            vel=torch.zeros(1,3)
            if hasattr(p,'m'):
                from ground_data import CAMS
                p.m.sensor.observe({**obs,CAMS[0]:rgb})
            prob=p.rim.correct(rgb,raw,cmd,y,vel,0.)
            moved=B[:3,:3]@(y[0,3:6].numpy()-a[tick-1,7:10])
            base=B[:2,:2]@vel[0,:2].numpy()
            hgap=float(p.rim.log[-1][14]) if p.rim.log else None
            outputs[mode]=dict(arm_mm=(moved*1000).round(3).tolist(),base_mps=base.round(4).tolist(),
                    predicted_err_mm=round(1000*hgap,2) if hgap is not None else None,
                    release_signal=round(float(prob),4))
        if tick>=start:entries.append(dict(tick=tick,changes=outputs))
    v.release()
    assert all((a['predicted_err_mm'] is None and a['release_signal']==0.) or 0<=a['predicted_err_mm']<1000 for a in outputs.values())
    if s.get('release') is None:assert outputs['map']['predicted_err_mm'] is not None and outputs['axis']['predicted_err_mm'] is not None
    print(s['scene'],[(m,x['predicted_err_mm'],x['release_signal']) for m,x in outputs.items()],flush=True)
    return dict(source=str(f),scope='recorded observations, fresh proposals only',entries=entries)
if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p=Path('out/recheck/hybrid/field-left/100626')
    rows=[check(f) for f in sorted(p.glob('*/summary.json'))]
    Path('out/recheck/field/shadow.json').write_text(json.dumps(rows,indent=2))
