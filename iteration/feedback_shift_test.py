"""Test the learned last-wall shift with the verified contact policy."""
from types import SimpleNamespace
import numpy as np
from feedback_contact_control import Travel,CenterPath,Coordinated
from feedback_wipe import install
from feedback_wrist_response import bind,WristCheck
from feedback_pair_worker import cases
from hybrid_launch import plan_for,read,H
from galbot_client.hybrid_backend import Profile


def plan():
    base=plan_for('whole-verified')
    r=plan_for('whole-shift')
    assert len(base)==len(r)==20
    assert all(s==dict(t,shift_approach=True) for s,t in zip(r,base))
    for j in range(10):assert cases(r,j)==(2*j,2*j+1)
    opts=dict(wall='verified',wrist_response=True,surface_checks=True,shift_approach=True)
    Profile(**opts)
    for other in (dict(wall='travel'),dict(shift_approach=1),dict(wrist_response=False)):
        try:Profile(**{**opts,**other})
        except ValueError:continue
        raise AssertionError(other)
    plan=read(H/'rl-wall-eval'/'plan.json')
    weights={tuple(x['probe_weights'])for x in plan if x.get('probe_arm')}
    w,=weights
    assert w[0]-sum(map(abs,w[1:]))>0


def install_checks():
    for move in (False,True):
        body=SimpleNamespace(sides=None,_command=lambda *args:None)
        install(body,'verified',shift_approach=move)
        bind(body)
        cls=body.side_factory
        assert issubclass(cls,Coordinated) and issubclass(cls,WristCheck)
        assert body.press_retry.protect_retry and cls.link_check and cls.load_only
        assert issubclass(cls,Travel)==move and getattr(cls,'first_pass_only',False)==move
        assert not cls.soft_contact and not cls.motion_check


class Sink:
    def start(self,t,p):
        self.last=p
    def advance(self,t,p,local,target,sample):
        self.last=p
        return self.center.copy()


class Probe(CenterPath,Sink):
    first_pass_only=True
    moving=Travel.moving

    def __init__(self,face='y_pos',retry=False,held=True):
        self.normal=np.array([1.,0.])
        self.tangent=np.array([0.,1.])
        self.center=np.zeros(2)
        self.origin=np.zeros(2)
        self.frame=np.eye(3)
        self.phase='approach'
        self.side_load=1.5
        self.halt=None
        self.missing=False
        self.faces=[dict(face=face,prior_press={'contact':0} if retry else None)]
        self.gate=SimpleNamespace(retained=lambda:held)
        self.start(0,np.array([.173,0.,0.]))

    def apply(self,x,normal=0.,**kwargs):
        sample=dict(fresh=True,aligned=True,state='held',angle=self.side_load)
        sample.update(kwargs)
        return self.advance(0,np.r_[x,self.center[1],0.],np.zeros(3),np.r_[normal,0.,0.],sample)


def lateral():
    for probe in (Probe('x_neg'),Probe('y_neg'),Probe(retry=True),Probe(held=False)):
        assert not probe.apply(.206).any()
    for kwargs in (dict(fresh=False),dict(aligned=False),dict(state='unknown'),dict(angle=1.503),
                   dict(normal=.009)):
        assert not Probe().apply(.206,**kwargs).any()
    for bound in (.174,.218,.219):
        assert not Probe().apply(bound).any()
    probe=Probe()
    for x in np.arange(.175,.218,.002):
        prev=probe.center.copy()
        step=probe.apply(x)-prev
        assert step[0]==0 and 0<=step[1]<=.00200001
        same=probe.center.copy()
        assert np.array_equal(probe.apply(x),same)
    assert abs(probe.lateral_bias-.016)<1.e-7
    assert abs(probe.faces[0]['lateral_adjustment']-.016)<1.e-7
    before=probe.center.copy()
    probe.start(200,np.array([.165,.016,0.]))
    probe.faces[-1]['prior_press']=dict(contact=3)
    assert np.array_equal(before,probe.apply(.21))


if __name__=='__main__':
    plan()
    install_checks()
    lateral()
    print('Same 20 starts, constant actor choice, first unloaded approach only and pressure gates passed')
