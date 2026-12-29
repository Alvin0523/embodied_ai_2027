"""Offline controls for a new approach after a fully unloaded short press."""
from collections import deque
from types import SimpleNamespace
from pathlib import Path
import json
import numpy as np
from feedback_wrist_response import WristCheck,align_unload
from feedback_pair_worker import cases
from galbot_client.hybrid_backend import Profile
from hybrid_launch import plan_for,H
from hybrid_wipe import _Sides,_measured


class Probe(WristCheck,_Sides):
    pass


def setup():
    w=Probe.__new__(Probe)
    w.retry_after_pressure=True
    w.link_check=w.load_only=True
    w.phase='retreat'
    w.gate=SimpleNamespace(samples=[dict(tick=t,fresh=True,aligned=True,
        state='held',angle=1.15) for t in range(180,201,4)],retained=lambda:True)
    w._finger_tick=200
    w.halt=w.lost=w.shaft=w.linkage=None
    w.missing=w.still=w.max_body=w.disagree=w.body_step=0
    w.load=w.side_load=1.15
    w.floor=.800
    w.rate=.00789
    w.height=1.068
    w.frame=w.frame0=np.eye(3)
    w.root=w.last_body=w.base0=np.array([0.,-.6,0.])
    w.v=np.zeros(2)
    w.left=w.left0=np.array([.4,0.,1.4])
    w.center=np.array([-.15,0.])
    w.origin=np.zeros(3)
    w.normal=np.array([0.,1.])
    w.tangent=np.array([1.,0.])
    w.last=np.array([-.15,.17,1.036])
    w.inner=w.last[:2].copy()
    w.back=w.inner+.09*w.normal
    w.stage=104
    w.good=5
    w.faces=[dict(face='y_pos',approach=4,contact=80,retreat=104,clear=None,
                  reason='pressure limit',height=w.height,depth=.26)]
    w.far_samples,w.contact_motion,w.contact_history,w._finger_trace=(deque()for _ in range(4))
    w.order=['y_pos']
    return w


def simulate():
    local=np.array([.6,.0,.123])
    requested=local+np.array([0.,.003,.009])
    for change in ('normal','disabled','missing','lost','stale','gaps','other','long',
                   'slip','second','far','lateral','vibration','base','lag','not_clear','halt'):
        w=setup()
        if change=='disabled':w.retry_after_pressure=False
        if change=='missing':w.gate.samples[-2]['aligned']=False
        if change=='lost':w.gate.samples[-1]['state']='lost'
        if change=='stale':w.gate.samples[-3]['fresh']=False
        if change=='gaps':w.gate.samples[-3]['tick']-=4
        if change=='long':w.faces[-1]['contact']=72
        if change=='other':w.faces[-1]['face']='y_neg'
        if change=='slip':w.side_load+=.010
        if change=='second':w.faces[-1]['prior_press']=dict(reason='pressure limit')
        if change=='far':w.faces[-1]['depth']=.335
        if change=='lateral':w.center[0]+=.03
        if change=='vibration':w.gate.samples[-4]['angle']+=.003
        if change=='base':w.last_body=w.root+[.003,0.,0.]
        if change=='not_clear':w.back=w.inner+.065*w.normal
        if change=='halt':w.halt=196
        goal=requested.copy()
        if change=='lag':goal[2]+=.013
        out=w.advance(200,w.last,local,goal,w.gate.samples[-1])
        if change=='normal':
            assert np.allclose(out,goal) and w.phase=='align' and w.retry_align
            assert w.faces[-1]['prior_press']['reason']=='pressure limit'
            assert w.faces[-1]['contact'] is None and w.faces[-1]['retreat'] is None
            assert w.retry_begin==200 and w.faces[-1]['rearm_limit']==200
            assert not w.v.any() and w.halt is None
            w.stage=w.retry_begin=80
            w.align(200,w.last+[0.,0.,.012],local,goal)
            assert w.phase=='stopped' and w.reason=='pressure limit'
        else:
            assert w.phase not in ('align','approach','raise'),change
            assert not getattr(w,'retry_align',False)
    # Existing pressure response remains immediate during contact.
    w=setup()
    w.phase='contact'
    w.faces[-1].update(reason=None,retreat=None,contact=192)
    w.hold_ticks=76
    w.gate.samples[-1]['angle']+=.006
    out=w.advance(200,w.last,local,requested,w.gate.samples[-1])
    assert w.phase=='retreat' and w.faces[-1]['reason']=='pressure limit'
    assert out[1]<requested[1]
    f=dict(prior_press=dict(reason='pressure limit'),
        settling=[dict(t=t,dz=0.,normal=.0035,motion=0.)for t in (52,56,60)])
    assert 0.<align_unload(f,60,.0001,0.,.0025)<=.00075
    assert align_unload(f,60,.0001,0.,0.)==0.


def observed(key,enabled=True):
    d=H/key
    h=json.loads((d/'handoff.json').read_text())
    f=h['sides'][-1].copy()
    assert f['reason']=='pressure limit'
    end=next(o['tick']for o in reversed(h['wiped'])if o['phase']=='sides_retreat')
    offset=end-f['retreat']
    t=offset+f['clear']
    w=setup()
    w.faces=[f]
    w.retry_after_pressure=enabled
    g={v['tick']:v for v in h['gate']}
    w.gate.samples=[g[i]for i in range(t-20,t+1,4)]
    w._finger_tick=t
    w.load=g[offset-4]['angle']
    w.side_load=g[f['approach']+offset]['angle']
    w.good=6
    w.height=f['height']
    w.center=np.asarray(f['target_tip'])
    with np.load(d/'robot.npz')as a:
        def pose(t):
            i=t//4
            return _measured(dict(joint_pos=a['q'][i],eef_pos=a['p'][i],eef_quat=a['r'][i]))
        tips,local,root,frame=pose(t)
        w.body_step=np.linalg.norm(root-pose(t-4)[2])
        p=tips[1]
        lag=frame@(a['prev'][t//4,7:10]-local)
        w.origin[1]=pose(end)[0][1,1]-f['depth']
    assert abs(f['retreat_distance']-(f['depth']-p[1]+w.origin[1]))<.00001
    result=w.retry_cleared(f['clear'],p,lag,g[t])
    return result


def check_plan():
    lead={s['scene']:s for s in plan_for('whole-verified')}
    plan=plan_for('whole-pressure')
    assert len(plan)==len(lead)==20
    for n in range(10):assert cases(plan,n)==(n*2,n*2+1)
    for s in plan:assert s==dict(lead[s['scene']],retry_after_pressure=True)
    Profile(wall='verified',wrist_response=True,surface_checks=True,retry_after_pressure=True)
    for k in [dict(),dict(wall='motion',wrist_response=True,surface_checks=True),
              dict(wall='verified',surface_checks=True),dict(wall='verified',wrist_response=True)]:
        try:Profile(retry_after_pressure=True,**k)
        except ValueError:continue
        raise AssertionError(k)


if __name__=='__main__':
    simulate()
    check_plan()
    for d in ['whole-verified/102702/6','whole-contact/103210/0','whole-sensing/102510/6']:
        assert observed(d) and not observed(d,False),d
        print('Recovered grip eligibility',d)
    print('Original pressure release, one retry, clearance vetoes and held re-entry checks passed')
