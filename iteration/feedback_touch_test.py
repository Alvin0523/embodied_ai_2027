"""Test the two contact checks using public measurements and replayed releases."""
import sys
from pathlib import Path
from collections import Counter
import json
import hashlib
import numpy as np
from feedback_wrist_response import (released_transient,quiet_press,steady_reference,
                                     possible_miss,approach_reference)
from feedback_interrupted_test import setup
from hybrid_wipe import _measured
from hybrid_launch import H,plan_for,read
from feedback_pair_worker import cases
from galbot_client.hybrid_backend import Profile


def grip(t):
    return dict(tick=t,fresh=True,aligned=True,state='held',angle=1.15,
                detection=[42.,54.,970.])


def test_quiet():
    history=[[t,1.15,.5,.1,.1,1.15,1]for t in range(60,201,4)]
    samples=[grip(t+440)for t in range(60,201,4)]
    f=dict(face='y_pos',initial_offset=.0035,contact=100,retreat=156,
           deflection=dict(span=.002),unloading=dict(supported=False,end=.001),
           reason='dwell')
    assert quiet_press(f,history,samples)
    for m in (dict(link_support=124),dict(initial_offset=None),
              dict(reason='pressure limit'),dict(prior_press={'approach':4}),
              dict(unloading=dict(supported=True,end=.0003)),
              dict(deflection=dict(span=.0041))):
        assert not quiet_press({**f,**m},history,samples)
    for m in (dict(tick=-4),dict(state='lost'),dict(fresh=False),dict(aligned=False),
              dict(detection=None),dict(detection=[0,np.nan,123])):
        assert not quiet_press(f,history,samples[:-1]+[dict(samples[-1],**m)])
    for col,change in ((0,4),(1,.000018),(3,.000008),(4,np.nan),(6,-1)):
        bad=np.array(history)
        bad[10:25,col]+=change
        assert not quiet_press(f,bad,samples)
    for det in ([42,54.8,970],[42,54.,995]):
        visual=[dict(s,detection=det) if 540<=s['tick']<=596 else s for s in samples]
        assert not quiet_press(f,history,visual)
    assert not quiet_press(f,history[1:],samples)
    assert not quiet_press(f,history,samples[:-1])


def test_return():
    seq=[grip(i) for i in range(104,201,4)]
    seq[0]['angle']-=.006
    probe=lambda a:released_transient(a,200,104,24,1.15,.00355)
    assert probe(seq)
    for edits in (dict(age=28),dict(reference=None),dict(baseline=1.153),
                  dict(now=204),dict(age=32),dict(now=201)):
        params=dict(now=200,retreat=104,age=24,baseline=1.15,reference=.00355)
        assert not released_transient(seq,**{**params,**edits})
    for i,m in [(0,dict(angle=1.156)),(3,dict(fresh=False)),(2,dict(tick=96)),
                (6,dict(state='lost')),(-1,dict(angle=1.1505)),(0,dict(angle=1.146)),
                (-1,dict(aligned=False)),(-1,dict(angle=np.nan))]:
        items=list(seq);items[i]=dict(items[i],**m)
        assert not probe(items)
    w=setup()
    w.touch_feedback=w.calibrated_retry=True
    w.gate.samples=seq
    w.faces[0]['initial_offset']=.00355
    w.faces[0]['retreat_distance']=.090
    w.faces[0]['clear']=200
    w.good=6
    assert w.retry_cleared(200,w.last,np.zeros(3),seq[-1])
    f=w.faces[-1]
    assert f['load_returned'] and w.phase=='align'
    f['settling']=[dict(t=t,dz=.0001,normal=.0035,motion=.00002) for t in range(264,281,4)]
    assert steady_reference(f,.0001,.004,.088)
    assert not steady_reference(dict(f,load_returned=False),.0001,.004,.088)
    assert not steady_reference(f,.0001,.004,.069)
    assert not steady_reference(f,.0011,.004,.088)
    assert not w.retry_cleared(200,w.last,np.zeros(3),seq[-1])


def check_plan():
    parent={r['scene']:r for r in plan_for('whole-recontact')}
    rows=plan_for('whole-touch')
    assert len(parent)==len(rows)==len({r['scene'] for r in rows})==20
    for r in rows:
        assert r==dict(parent[r['scene']],touch_feedback=True,retry_after_pressure=True)
        assert r['calibrated_retry'] and r['surface_checks'] and r['wrist_response']
    for i in range(10):assert cases(rows,i)==(2*i,2*i+1)
    opts=dict(wall='verified',wrist_response=True,surface_checks=True,touch_feedback=True,
              calibrated_retry=True,retry_after_pressure=True)
    Profile(**opts)
    for key in ('calibrated_retry','retry_after_pressure','surface_checks','wrist_response'):
        try:Profile(**dict(opts,**{key:False}))
        except ValueError:continue
        raise AssertionError(key)


def replay(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='ec26aca7ad545ecb347e4db671f0eb2e192c21bc32fd4c7e0d310baff6c6dd15'
    data=read(path)
    assert len(data)==336
    counts=Counter()
    for name,check in data.items():
        if not check['ref'] or check.get('clear') is None:continue
        if check['why']=='dwell' and (check['link_support'] is not None or
                not check.get('unloading') or check['unloading'].get('supported')
                or possible_miss(check)):continue
        root=H/name
        h=read(root/'handoff.json')
        f=next(o.copy() for o in h['sides']if o['face']=='y_pos')
        if f.get('prior_press'):
            f.update(f.pop('prior_press'))
            for k in ('rearm_limit','retry_align','settling','retry_abandoned'):f.pop(k,None)
        f.update(initial_offset=check['ref'],unloading=check['unloading'],
                 deflection=check['deflection'],link_support=check['link_support'])
        c,r,finish=[f[k]for k in ('contact','retreat','clear')]
        offset=next(v['tick']for v in h['wiped']if v['phase']=='sides_clear_x')+4
        gate={e['tick']-offset:e for e in h['gate']}
        with np.load(root/'robot.npz') as a:
            q=a['q']
            if f['reason']=='dwell':
                t=np.arange(c-40,r+45,4)
                if not all(int(j) in gate for j in t):continue
                samples=[gate[int(j)] for j in t]
                fingers=np.column_stack((t,q[(offset+t)//4][:,[69,70,71,75,76]],np.ones(len(t))))
                if not quiet_press(f,fingers,samples):continue
                tag='quiet'
            elif f['reason']=='pressure limit':
                if r-c>=28:continue
                p,rot,prev=[a[k]for k in ('p','r','prev')]
                def pose(t):
                    i=(offset+t)//4
                    return _measured(dict(joint_pos=q[i],eef_pos=p[i],eef_quat=rot[i]))
                w=setup()
                w.touch_feedback=w.calibrated_retry=True
                w.faces=[f];w.good=6
                w.load=gate[-4]['angle'];w.side_load=gate[f['approach']]['angle']
                w.gate.samples=[gate[t]for t in range(r,finish+1,4)]
                w._finger_tick=offset+finish
                w.height=f['height'];w.center=np.asarray(f['target_tip'])
                w.back=pose(r)[0][1,:2]
                w.origin[1]=w.back[1]-f['depth']
                tips,local,rootpos,w.frame=pose(finish)
                lag=w.frame@(prev[(offset+finish)//4,7:10]-local)
                w.body_step=np.linalg.norm(rootpos-pose(finish-4)[2])
                if not w.retry_cleared(finish,tips[1],lag,gate[finish]):continue
                assert f['load_returned'] and w.phase=='align'
                tag='load'
            else:continue
        s=read(root/'summary.json')
        credit=round(s['events'].get('4b_wipe_wall_y_pos',-1)*50)
        good=offset+check['contact']-64<=credit<=offset+r+12
        counts[tag,good]+=1
        print(name,tag,'credited first' if good else 'missed first')
    print('Historical checks only',counts)
    assert counts['quiet',False] and counts['load',False]
    assert not (counts['quiet',True] or counts['load',True])


if __name__=='__main__':
    check_plan()
    test_quiet()
    test_return()
    if len(sys.argv)>1:replay(Path(sys.argv[1]))
    print('Grip, contact, release, calibration and configuration guards passed')
