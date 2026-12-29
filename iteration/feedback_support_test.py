"""Exercise the public feedback paths without stepping a simulator or using labels."""
import json
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from feedback_wipe import install
from feedback_downstroke import bind as down
from feedback_wrist_response import bind as sense,response
from feedback_pressure_window import plateau
from feedback_press_retry import persistent_at_40
from galbot_client.hybrid_backend import Profile
from hybrid_launch import plan_for


def run():
    prior={r['scene']:r for r in plan_for('whole-sensing')}
    plan=plan_for('whole-support')
    assert len(plan)==20 and len(prior)==20 and len({r['scene']for r in plan})==20
    assert len({json.dumps({k:v for k,v in r.items() if k!='scene'},sort_keys=True)for r in plan})==1
    from feedback_pair_worker import cases
    for k in range(10):assert cases(plan,k)==(2*k,2*k+1)
    for bad in (dict(plan[0],scene=plan[1]['scene']),dict(plan[0],probe_arm=0),dict(plan[0],steps=14000)):
        try:cases([bad]+plan[1:],0)
        except AssertionError:pass
        else:raise AssertionError('invalid pilot accepted')
    for r in plan:
        assert r==dict(prior[r['scene']],wallctl='supported',release_guard='probe_clear')
        Profile(wall=r['wallctl'],insertion=r['insertion'],release_guard=r['release_guard'],
                surface_checks=r['surface_checks'],wrist_response=r['wrist_response'],early_descent=r['early_descent'])
    def make(mode):
        w=install(NS(_command=lambda *a:None,sides=None),mode)
        sense(w);down(w)
        return w
    w=make('supported')
    baseline=make('repress')
    assert w.side_factory.load_only and w.press_retry.protect_retry and w.side_factory.far_only
    assert not getattr(baseline.side_factory,'load_only',False) and not baseline.press_retry.protect_retry
    def request(w,d):
        b=w.side_factory.__new__(w.side_factory)
        return b.needs_retest(dict(deflection=d))
    def sample(offset):
        return [[t,-.72+offset*(0<=t<=56),.2485,1] for t in range(-48,101,4)]
    strong=response(sample(.006),0,56)
    weak=response(sample(.0005),0,56)
    assert strong and weak and request(baseline,strong) and not request(w,strong) and request(w,weak)
    assert not request(w,None)
    v=sample(.006);v[4][3]=0
    assert response(v,0,56) is None
    near=w.near
    held=dict(tick=1234,fresh=True,aligned=True,state='held',angle=1.352)
    p=NS(load=1.35,side_load=1.35,phase='wall',still=1,halt=None)
    w.pressure=p;w.gate=NS(retained=lambda:True);w.diag=held['tick'];w.failed=None
    obs={'eef_quat':np.array([[0,0,0,1]]*2)}
    a=np.zeros(20);a[13]=1
    def tilt():
        return near.apply(w,obs,a,a.copy(),held)
    near.desired=-.1
    with patch('hybrid_wipe._measured',return_value=(None,np.zeros(3),None,np.eye(3))):
        assert not np.array_equal(a,tilt())
        near.hold_on_load=True
        amount=near.total
        assert np.array_equal(a,tilt()) and near.loaded_retry and near.total==amount
        held['angle']=1.35;p.phase='dwell'
        assert np.array_equal(a,tilt())
        p.phase='exit';p.age=36;p.wall_touch=0
        assert not np.array_equal(a,tilt()) and near.total==0.
    def late(early):
        seq=[[4*i,0.,(-.00045 if early else -.00005)*min(i,6)-.00058*max(0,i-6),
                   1.352,1,1,1] for i in range(11)]
        assert persistent_at_40(seq,1.35)
        a=w.press_retry
        a.folded=True;a.samples=list(seq[:-1]);a.first=np.zeros(3);a.flag=False
        p.phase='dwell';p.age=44;p.wall_touch=0
        w.done=False
        with patch('feedback_press_retry.observation',return_value=seq[-1]),patch('feedback_press_retry._measured',return_value=(np.zeros((2,3)),None,None,None)):
            a.apply(w,obs,None,None,held)
        return a.late
    assert late(True) and not late(False)
    hist=[[4*i,.25,.007,.7,.003,.001+.0005*i]for i in range(8)]
    assert plateau(hist,16) and not plateau(hist,4)
    hist[2][0]+=4
    assert not plateau(hist,16)
    print('Support checks passed. Starts',len(plan),'first six',[row['scene']for row in plan[:6]])


if __name__=='__main__':run()
