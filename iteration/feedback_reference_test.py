"""Compare both recovery gates with recorded public measurements. CPU only."""
from collections import Counter
from pathlib import Path
import copy
import json
import sys

import numpy as np

from feedback_wrist_response import (WristCheck, finger_load, possible_miss, response,
        unloading, loaded_fingers, steady_reference, approach_reference)
from feedback_interrupted_test import setup
from feedback_pair_worker import cases
from galbot_client.hybrid_backend import Profile
from hybrid_launch import plan_for,H
from hybrid_wipe import _measured


def domain():
    old={r['scene']:r for r in plan_for('whole-verified')}
    rows=plan_for('whole-feedback')
    assert len(old)==len(rows)==20
    for i in range(10):assert cases(rows,i)==(2*i,2*i+1)
    for row in rows:
        assert row==dict(old[row['scene']],free_roll=True,calibrated_retry=True)
    fields=dict(wall='verified',free_roll=True,calibrated_retry=True,
                wrist_response=True,surface_checks=True)
    Profile(**fields)
    for change in (dict(wall='repress'),dict(wrist_response=False),dict(surface_checks=False),
                   dict(free_roll=1),dict(calibrated_retry=None)):
        try:Profile(**{**fields,**change})
        except ValueError:continue
        raise AssertionError(change)


def guards():
    sample=[(t,.0036,1) for t in (8,12,16,20)]
    ref=approach_reference(sample,20)
    assert ref and not approach_reference(sample[:-1],20)
    assert not approach_reference(sample,24)
    assert not approach_reference(sample[:-1]+[(20,.0035,0)],20)
    assert not approach_reference(sample[:-1]+[(20,np.nan,1)],20)
    prior=dict(reason='dwell')
    f=dict(initial_offset=ref,weak_contact=True,retry_align=20,prior_press=prior,
           settling=[dict(t=t,dz=.0001,normal=.0035,motion=.00002) for t in range(84,101,4)])
    assert steady_reference(f,.0001,.004,.088)
    for chg in (dict(initial_offset=None),dict(initial_offset=.0027),dict(weak_contact=False),
                dict(prior_press=dict(reason='pressure limit'))):
        assert not steady_reference({**f,**chg},.0001,.004,.088)
    for chg in (dict(t=99),dict(motion=.00021),dict(normal=.0042),dict(dz=np.nan),dict(dz=.0016)):
        bad=copy.deepcopy(f)
        bad['settling'][-1].update(chg)
        assert not steady_reference(bad,.0001,.004,.088)
    for args in [(0.,.006,.088),(.001,.004,.088),(0.,.004,.070),(0.,.004,np.nan)]:
        assert not steady_reference(f,*args)
    g=dict(deflection=dict(weak_bend=True),finger_load=.00038,unloading=dict(supported=False))
    assert possible_miss(g)
    for diff in (dict(deflection={}),dict(unloading=None),dict(link_support=0),dict(finger_load=.0008),
                 dict(finger_load=np.nan),dict(unloading=dict(supported=True))):
        assert not possible_miss({**g,**diff})
    c,r=48,104
    a=np.zeros((38,7))
    a[:,0]=np.arange(0,152,4)
    a[:,-1]=1
    assert finger_load(a,c,r)==0.
    assert finger_load(a[1:],c,r)is None
    for j,v in ((2,np.nan),(-1,0),(0,14)):
        b=a.copy()
        b[5,j]=v
        assert finger_load(b,c,r)is None


def reconstruct(x,rate):
    b,c,r=x['t']
    h=np.array(x['history'])
    t=h[:,0]
    q=h[:,4:12]
    valid=h[:,-1]
    d=response(h[:,[0,1,2,-1]],c,r)
    if x['log'] and d:
        assert abs(x['log']['bend']-d['bend'])<1.e-6
    cue=unloading(np.c_[t,h[:,1],q[:,0],q[:,1]-q[:,2],h[:,3],valid],c,r,rate)
    link=loaded_fingers(np.c_[t,q[:,0]-q[:,7],q[:,2]+q[:,6],h[:,-2],valid],c,r)
    load=finger_load(np.c_[t,q[:,[0,1,2,6,7]],valid],c,r)
    return dict(deflection=d,unloading=cue,link_support=link,finger_load=load,
                initial_offset=approach_reference(x['ref'],b))


def report(path):
    rows=json.loads(path.read_text())
    rate=float(np.load('out/recheck/floor.npz')['rate'])
    counts=Counter()
    for key,x in rows.items():
        if x['why']!='dwell':continue
        f=reconstruct(x,rate)
        fire=possible_miss(f)
        counts[(x['hit'],fire)]+=1
    print('Recorded first dwells by wall credit and warning',counts)
    for key in ('whole-verified/102702/13','whole-verified/102702/5',
                'whole-pressure/103650/2','whole-verified/102702/3','whole-verified/102702/7'):
        x=rows[key]
        f=reconstruct(x,rate)
        assert possible_miss(f)!=x['hit']
        if x['settling'] and possible_miss(f):
            observed(key,x,f)


def observed(key,x,check):
    """Exercise the actual retreat, grip, entry and two consecutive readiness checks."""
    d=H/key
    h=json.loads((d/'handoff.json').read_text())
    f=h['sides'][-1].copy()
    assert f.get('retry_abandoned')
    f.update(f.pop('prior_press'))
    for label in ('retry_align','settling','retry_abandoned'):f.pop(label,None)
    f.update(check)
    offset=next(v['tick']for v in h['wiped']if v['phase']=='sides_clear_x')+4
    gate={e['tick']-offset:e for e in h['gate']}
    with np.load(d/'robot.npz')as a:q,p,r,prev=[a[k]for k in ('q','p','r','prev')]
    def pose(t):
        i=(offset+t)//4
        return _measured(dict(joint_pos=q[i],eef_pos=p[i],eef_quat=r[i]))
    w=setup()
    w.faces=[f]
    w.retry_after_pressure=False
    w.calibrated_retry=True
    w.load=gate[-4]['angle']
    w.side_load=gate[f['approach']]['angle']
    w.good=6
    w.height=f['height']
    w.center=np.asarray(f['target_tip'])
    w.back=pose(f['retreat'])[0][1,:2]
    w.origin[1]=w.back[1]-f['depth']
    first=f['clear']
    for t in range(first,first+121,4):
        w.gate.samples=[gate[u]for u in range(t-20,t+1,4)]
        w._finger_tick=t+offset
        tips,local,root,w.frame=pose(t)
        w.body_step=np.linalg.norm(root-pose(t-4)[2])
        if t==first:
            w.start(t,tips[1])
            assert w.phase=='align' and w.retry_begin==t
        else:
            w.align(t,tips[1],local,prev[(offset+t)//4,7:10])
            if w.phase=='approach':break
    assert w.phase=='approach' and not w.retry_align and f['approach']==t, (key,w.phase,f.get('settling',[])[-3:])
    assert f['settling'][-1]['ready']>=2 and f['settling'][-1].get('matched_reference')
    assert t-first<=116 and w.halt is None
    print('Would permit a second approach',key,t-first)


if __name__=='__main__':
    domain()
    guards()
    if len(sys.argv)>1:report(Path(sys.argv[1]))
    print('Rate, release, stationary reference, missing history and profile guards passed')
