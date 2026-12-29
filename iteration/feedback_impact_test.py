"""Replay the two r12 decisions on measurements preceding each intervention."""
from types import SimpleNamespace as NS
from collections import Counter
from pathlib import Path
import sys,json
import numpy as np
from feedback_wrist_response import bind
from feedback_downstroke import bind as descend
from feedback_wipe import install
from feedback_floor_support import Floor,late_impact
from feedback_floor_late_test import trajectory
from feedback_motion_test import Observe
from feedback_pressure_window import soft_lead,ease_once
from feedback_pair_worker import cases
from hybrid_launch import H,read,plan_for
from hybrid_wipe import _measured
from galbot_client.hybrid_backend import Profile

def landing(folder,active):
    h=read(folder/'handoff.json')
    rec=h['floor_response'][0]
    t=rec['tick']-20
    g={k['tick']-t:k for k in h['gate']}
    with np.load(folder/'robot.npz')as z:
        def obs(off):
            ix=(t+off)//4
            return dict(joint_pos=z['q'][ix],eef_quat=z['r'][ix],eef_pos=z['p'][ix])
        o0,o1=obs(0),obs(20)
    p=NS(phase='seat',touch=0,halt=None,load=g[20]['angle']-rec['load'],
         floor=_measured(o1)[0][1,2]-rec['height'],bottom=_measured(o0)[0][1,2])
    w=NS(pressure=p,done=False,sides=None,failed=None,gate=NS(retained=lambda:True))
    x=Floor()
    x.delayed=True
    x.check_impulse=active
    for off in (20,40):
        w.diag=t+off;p.age=off
        w.gate.samples=[g[i]for i in range(-28,off+1,4)]
        x.prepare(w,o1 if off==20 else None,g[off])
        if off==20:assert x.log[-1]['action']==rec['action']
    action=x.log[-1]['action']
    if action=='late_impact':
        assert active and p.hold_limit==56 and p.press_min==15
        p.age=44
        x.prepare(w,None,dict(g[44],aligned=False))
        assert p.hold_limit==40 and p.press_min==11
    return action


def inspect(a):
    t=np.asarray(a['t'])
    for j in np.flatnonzero((t>=0)&(t<=24)):
        seq=np.c_[t,np.array(a['pitch'])/1000,np.array(a['jaw'])/1000,a['safe']][:j+1]
        p=[a[k][j]*.001 for k in ('normal','lift','dz_cmd','lead_cmd','ez')]
        if soft_lead(seq,0,t[j],*p):
            assert not soft_lead(seq[:-1],0,t[j],*p)
            veto=seq.copy();veto[-4,3]=0
            assert not soft_lead(veto,0,t[j],*p)
            return int(t[j])


def first_change(folder,age):
    h=read(folder/'handoff.json')
    f=next(k for k in h['sides']if k['face']=='y_pos')
    first=f.get('prior_press',f)
    origin=next(v['tick']for v in h['wiped']if v['phase']=='sides_clear_x')+4
    by={s['tick']:s for s in h['gate']}
    with np.load(folder/'robot.npz')as z:q={k:z[k]for k in ('q','r','p','prev')}
    w=Observe()
    w.soft_contact=True
    w.gate=NS(retained=lambda:True)
    w.origin=np.asarray(h['seat_reference']['center'])
    w.stage=first['approach']
    w.side_load=by[origin+w.stage]['angle']
    w.height=first['height']
    w.rate=float(np.load('out/recheck/floor.npz')['rate'])
    w.mark=first['contact'];w.retreat=first['retreat'];w.clear=w.retreat+120
    w.faces=[dict(face='y_pos',contact=w.mark)]
    w.contact_history=[];w._finger_trace=[];w._free_until=None
    for t in range(w.mark-32,w.mark+age+1,4):
        i=(origin+t)//4
        o=dict(joint_pos=q['q'][i],eef_pos=q['p'][i],eef_quat=q['r'][i])
        tips,local,_,w.frame=_measured(o)
        w.candidate=q['prev'][i+1,7:10]
        w.prepare(o,q['prev'][i])
        prev=q['prev'][i,7:10]
        row=w.advance(t,tips[1],local,prev,by[origin+t])
        if t<w.mark+age:
            assert np.array_equal(row,w.candidate)
        else:
            assert w.faces[-1].get('load_transition')==t,folder
            assert abs((w.frame@(row-local))[1]-.00385)<1.e-7
            assert np.max(np.abs(row-prev))<=w.rate+1.e-8
            assert np.max(abs((w.frame@(row-w.candidate))[[0,2]]))<1e-7
            assert np.array_equal(ease_once(w,t,tips[1],local,prev,w.candidate),w.candidate)

def test(snapshot):
    plan=plan_for('whole-soft')
    prev={p['scene']:p for p in plan_for('whole-motion')}
    assert len(plan)==len(prev)==20
    for i in range(10):assert cases(plan,i)==(2*i,2*i+1)
    for p in plan:
        assert p==dict(prev[p['scene']],wallctl='soft_load')
        Profile(wall=p['wallctl'],insertion=p['insertion'],release_guard=p['release_guard'],
                surface_checks=True,wrist_response=True,early_descent=True)
    for k in ('motion','soft_load'):
        a=install(NS(sides=None,_command=lambda *a:None),k)
        bind(a);descend(a)
        assert a.side_factory.soft_contact==a.floor_response.check_impulse==(k=='soft_load')
        assert a.side_factory.link_check and a.side_factory.motion_check
    trajectory(True);trajectory(False)
    for d in ('whole-support/102642/1','wrist-level/102591/4','fixture-pairs/102542/4','wrist-load/102397/10'):
        assert landing(H/d,False)=='observe' and landing(H/d,True)=='late_impact'
    assert landing(H/'whole-next/101674/19',True)=='late_load'
    print('Delayed contact, unchanged pressure and early exit on stale grip passed')
    cnt=Counter()
    for x in read(Path(snapshot))['rows']:
        v=inspect(x['values'])
        cnt[v is not None,x['hit']]+=1
        if v is None:continue
        print('Adjust',x['job'],x['i'],x['scene'],v)
        first_change(H/x['source']/str(x['job'])/str(x['i']),v)
    print('Changes versus actual original credit',cnt)
    assert cnt[True,False]>=5 and cnt[False,True]>=166

if __name__=='__main__':test(sys.argv[1])
