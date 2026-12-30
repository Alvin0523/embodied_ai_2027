"""Geometry, entry and pressure checks using synthetic public telemetry."""
from types import SimpleNamespace as S
import numpy as np

def check():
    from feedback_contact_control import CenterPath,free_trim
    from feedback_wipe import install,free_moving
    from hybrid_launch import plan_for
    for v in ('center','balance'):
        x=install(S(_command=lambda *a:None),v)
        assert x.flat_pad.adaptive and not x.flat_pad.pivot
        assert getattr(x.side_factory,'wait_both',False)==(v=='balance')
        assert all(r['wallctl']==v for r in plan_for('shift-'+v))
    from feedback_wipe import steady_surface
    fast=np.array([(4*i,.247,.005,1.12,.0066,.001) for i in range(8)])
    assert steady_surface(fast)
    assert not steady_surface(fast[1:])
    for idx,delta in [(0,4),(1,.0016),(2,.0031),(3,.0052),(4,.002),(5,.0021),(4,-.0045),(1,np.nan)]:
        altered=fast.copy()
        altered[4,idx]+=delta
        assert not steady_surface(altered)
    table=np.array([[.002,.0033,.00254]]*5)
    assert free_moving('y_neg',table,.002,.002,.003,.0025)
    table[2,2]+=.0014
    assert not free_moving('y_neg',table,.002,.002,.003,.0025)
    assert not free_moving('y_neg',table[:3],.002,.002,.003,.0025)
    class End:
        def start(self,t,p):pass
        def advance(self,t,p,*args):return p
    class Trial(CenterPath,End):
        center=np.array([-.152,0.])
        origin=np.zeros(3)
        normal=np.array([0.,1.])
        tangent=np.array([1.,0.])
        phase='approach'
        faces=[dict(face='y_pos')]
        halt=None
        missing=False
        gate=S(retained=lambda:True)
        frame=np.eye(3)
        side_load=1.52
    p=Trial()
    p.start(0,None)
    assert free_trim(.10)==0. and free_trim(.26)==.016
    def step(d,extra=0.,load=0.):
        old=p.center.copy()
        sample=dict(fresh=True,aligned=True,state='held',angle=p.side_load+load)
        p.advance(0,np.array([old[0]+extra,d,0.]),p.origin,p.origin,sample)
        assert 0.<=p.center[0]-old[0]<=.0020001 and p.center[1]==0.
    step(.197,load=.007)
    step(.197,extra=.012)
    step(.220)
    assert p.lateral_bias==0.
    for d in np.arange(.13,.235,.002):step(d)
    assert abs(p.lateral_bias-.016)<1.e-6
    assert abs(p.center[0]+.136)<1.e-6
    p.phase='contact'
    step(.252)
    print('Free approach shifted by 16 mm. Load, drift, late motion and jaw checks passed.')

if __name__=='__main__':check()
