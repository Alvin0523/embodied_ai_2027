"""Validate a measured close-frame compensation on actual shoulder-limited poses."""
from types import SimpleNamespace as S
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation as R
from feedback_contact_control import stable_load
from feedback_settle import compensate, pocket_target
from g1_world_codec import observe

def check():
    samples=[dict(angle=1.165+.0001*i,tick=i*4,state='held',fresh=True,aligned=True)for i in range(5)]
    assert stable_load(samples)
    samples[-1]['angle']+=.005
    assert not stable_load(samples) and not stable_load(samples[:4])
    samples[-1]['angle']=1.165
    samples[1]['fresh']=False
    assert not stable_load(samples)
    for k in (0,2,5):
        path=Path('out/recheck/hybrid/whole-client/101426')/str(k)
        info=json.loads((path/'summary.json').read_text())
        h=json.loads((path/'handoff.json').read_text())
        i=next(v['tick']//4 for v in h['wiped']if v['phase']=='settle')
        with np.load(path/'robot.npz',allow_pickle=False) as z:
            q,p,r=(z[k][i]for k in ('q','p','r'))
            close=z['r'][info['sponge_close']//4,1]
        _,base=observe(q,p,r)
        frame=base[:3,:3]
        anchor=S(closure_orientation=close,closure_pitch=.08)
        with np.load(path/'trace.npz',allow_pickle=False)as z:
            prior=R.from_quat(z['cmd'][4*i-1,10:14])
        mode=pocket_target(S(anchor=anchor),dict(joint_pos=q),frame,R.from_quat(r[1]).as_matrix(),prior)
        if k==2:
            assert mode is None
            continue
        assert mode is not None
        normal,actual,before,pitch=mode
        nextq,delta=compensate(prior,pitch)
        after=float((frame@nextq.as_matrix()@(normal*[1.,-1.,-1.]))[2])
        assert .62<after<.7 and after>before+.04
        np.testing.assert_allclose(delta-.21*nextq.as_matrix()[:,0],-.21*prior.as_matrix()[:,0],atol=1.e-9)
        anchor.closure_pitch=0.
        assert pocket_target(S(anchor=anchor),dict(joint_pos=q),frame,R.from_quat(r[1]).as_matrix(),prior) is None
        print(info['scene'],'projection',round(before,3),round(after,3))
if __name__=='__main__':check()
