from feedback_contact_control import ReachReserve,request_room
from types import SimpleNamespace as S
from collections import deque
import numpy as np

def check():
    def request(q=.288,age=288,load=.014,x=.45,shift=-.17):
        return request_room(q,np.array([shift,.03]),np.array([-.16,.155]),np.array([x,.08,1.]),age,load)
    assert np.allclose(request(),[-.047,0])
    assert np.allclose(request(-2.853),[-.047,0])
    for args in (dict(q=.144),dict(q=float('nan')),dict(age=408),dict(load=.027),dict(x=.760),dict(shift=-.493)):
        assert request(**args) is None
    x=ReachReserve.__new__(ReachReserve)
    x.phase='align'
    x.stage=1232
    x.halt=None
    x.goal_axis=np.array([0.,0.,1.])
    x.faces=[dict(face='y_pos')]
    x.ready=True
    x.proximity=x.discrepancy=.035
    x.obs_joint=-2.853
    x.switched=x.changed=x.braked=False
    x.v=np.zeros(2)
    x.base0=np.r_[.20,.65,0.]
    x.root=np.r_[.02,.66,0.]
    x.origin=np.array([0.,1.3,1.])
    x.base_target=x.root[:2].copy()
    x.entry=np.array([-.152,1.455])
    x.height=1.06
    x.movement=deque(maxlen=8)
    x.load=1.32
    x.body_step=.0005
    x.good=4
    x.gate=S(samples=[dict(fresh=True,aligned=True,state='held',angle=1.319)],retained=lambda:True)
    pt=np.r_[x.entry,1.06]
    local=np.array([.46,.02,.90])
    a=x.align(1524,pt,local,local)
    assert x.phase=='align' and x.changed and x.stage==1232 and x.good==0 and x.faces[-1]['approach'] is None
    assert np.allclose(x.align_tip,x.entry) and np.allclose(a,local)
    x.root[:2]=x.base_target
    x.good=4
    x.align(1656,pt,local,local)
    assert x.phase=='approach' and x.faces[-1]['approach']==1656
    print('Arm margin and single extra far-wall alignment OK')
if __name__=='__main__':check()
