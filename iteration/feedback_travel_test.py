"""Exercise the measured free-travel option without any simulator state."""
import numpy as np
from types import SimpleNamespace as S


def check():
    from hybrid_launch import plan_for
    from feedback_contact_control import CenterPath,Travel
    from feedback_wipe import install
    cases=plan_for('travel-press')
    ref={x['scene']:x for x in plan_for('whole-system')}
    assert len(cases)==len({x['scene']for x in cases})==8
    for r in cases:
        assert r==dict(ref[r['scene']],wallctl='travel')
    w=install(S(_command=lambda *a:None),'travel')
    assert w.side_factory is Travel and not w.side_factory.deep_margin
    assert w.flat_pad.adaptive and not w.flat_pad.pivot
    class End:
        def start(self,t,p):pass
        def advance(self,t,p,*args):
            self.last=p.copy()
    class Trial(CenterPath,End):
        moving=Travel.moving
        def __init__(self):
            self.origin=np.zeros(3)
            self.center=np.array([-.152,0.])
            self.frame=np.eye(3)
            self.normal=np.array([0.,1.])
            self.tangent=np.array([1.,0.])
            self.phase='approach'
            self.faces=[dict(face='y_pos')]
            self.side_load=1.14
            self.halt=None
            self.missing=False
            self.gate=S(retained=lambda:True)
            self.start(0,None)
    def sample(d,forward=.002,normal=.0083,load=.001,drift=.001,fresh=True,held=True,p=None):
        if p is None:p=Trial()
        point=np.array([p.center[0]+drift,d,1.3])
        p.last=point-p.frame[1]*forward
        s=dict(fresh=fresh,aligned=True,state='held' if held else 'uncertain',angle=p.side_load+load)
        old=p.center.copy()
        p.advance(0,point,p.origin,p.origin+p.frame[1]*normal,s)
        assert 0.<=p.center[0]-old[0]<=.0020001 and p.center[1]==0.
        return p.lateral_bias
    for kwargs in (dict(normal=.0086),dict(forward=.00099),dict(forward=-.002),
             dict(load=.0021),dict(drift=.0105),dict(fresh=False),dict(held=False)):
        assert sample(.195,**kwargs)==0.
    for depth in (.174,.218,.221,.260):
        assert sample(depth)==0.
    p=Trial()
    for d in np.arange(.17,.24,.002):
        sample(d,p=p)
    assert abs(p.lateral_bias-.016)<1e-6
    for face,phase in (('x_neg','approach'),('y_pos','contact'),('y_pos','retreat')):
        a=Trial()
        a.faces[0]['face']=face
        a.phase=phase
        assert sample(.195,p=a)==0.
    print('Travel gate passed. Matched profile, held only, progressing only, max step 2 mm, total 16 mm.')

if __name__=='__main__':check()
