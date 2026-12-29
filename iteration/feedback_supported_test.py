"""Check the independent far-wall handoff on recorded wrist and grip observations."""
from types import SimpleNamespace,MethodType
import numpy as np
from feedback_transit_test import replay,stationary_window
from feedback_wrist_response import WristCheck
from hybrid_launch import plan_for
from feedback_pair_worker import cases
from galbot_client.hybrid_backend import Profile


def check_plan():
    base={r['scene']:r for r in plan_for('whole-cleaning')}
    rows=plan_for('whole-supported')
    assert len(rows)==len(base)==len({r['scene'] for r in rows})==20
    for j in range(10):assert cases(rows,j)==(2*j,2*j+1)
    for row in rows:assert row==dict(base[row['scene']],supported_clearance=True)
    opts=dict(wall='verified',wrist_response=True,surface_checks=True,supported_clearance=True)
    assert not Profile(**opts).settle_entry
    for change in ({'supported_clearance':1},{'wall':'repress'},
                   {'wrist_response':False},{'surface_checks':False}):
        try:Profile(**{**opts,**change})
        except ValueError:continue
        raise AssertionError(change)


def check(path,expected,allowed):
    pose,g,h,b,org=replay(path)
    f=next(x for x in h['sides']if x['face']=='x_neg')
    assert f['reason']=='pressure limit'
    r=f['retreat']
    n=np.array([-1.,0.])
    a=[]
    load=g[f['approach']]['angle']
    for t in range(r-72,r+1,4):
        p,l,root,B,cmd=pose(t)
        fresh=g[t]['fresh'] and g[t]['aligned']and g[t]['state']=='held'
        a.append((t,float((p[:2]-org[:2])@n),p[1],p[2],
                  float((B@(cmd-l))[:2]@n),g[t]['angle']-load,int(fresh)))
    assert (stationary_window(a,r)is not None)==expected
    assert stationary_window(a[-7:],r)is None
    t=f['clear']
    p,l,root,B,cmd=pose(t)
    gate=SimpleNamespace(samples=[g[i]for i in range(t-20,t+1,4)],retained=lambda:True)
    w=SimpleNamespace(faces=[f],far_load_samples=a,phase='retreat',good=6,missing=0,
                      halt=None,gate=gate,_finger_tick=g[t]['tick'],side_load=load,
                      load=g[-4]['angle'],body_step=np.linalg.norm(root-pose(t-4)[2]),
                      origin=org,normal=n,tangent=np.array([0,1]),
                      center=np.array(f['target_tip']),floor=p[2]-.1,height=f['height'])
    def new_start(t,p):w.phase='align'
    w.start=new_start
    lag=B@(cmd-l)
    w.verify_far_support=MethodType(WristCheck.verify_far_support,w)
    # With both switches off the pressure stop is unchanged.
    def attempt():return WristCheck.retry_cleared(w,t,p,lag,g[t])
    assert not attempt()
    w.supported_clearance=True
    w.good=5
    assert not attempt()
    w.good=6
    w.missing=1
    assert not attempt()
    w.missing=0
    assert bool(attempt())==allowed
    assert (w.phase=='align')==allowed
    assert f['reason']=='pressure limit'
    if allowed:assert f['cleared_after_pressure']==t


if __name__=='__main__':
    check_plan()
    check('whole-feedback/103919/5',True,True)
    check('whole-pivot/103697/9',False,False)
    check('whole-intent/102917/1',False,False)
    check('whole-cleaning/104503/2',True,False)
    check('whole-recontact/104579/2',True,True)
    check('whole-touch/104701/2',True,True)
    print('Independent handoff checks passed on six recorded pressure stops')
