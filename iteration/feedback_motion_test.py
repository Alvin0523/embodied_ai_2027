"""Replay public observations only through the first proposed motion change."""
from collections import Counter,deque
from types import SimpleNamespace as NS
import numpy as np
from feedback_fingers import FingerCheck
from feedback_fingers_test import Reference
from feedback_wrist_response import WristCheck,bind
from feedback_downstroke import bind as stroke,Downstroke
from feedback_wipe import install
from feedback_pair_worker import cases
from hybrid_launch import H,plan_for,read
from hybrid_wipe import _measured
from galbot_client.hybrid_backend import Profile


class Observe(WristCheck,FingerCheck,Reference):
    normal=np.array([0.,1.])
    phase='approach'
    link_check=True
    load_only=True
    motion_check=True
    missing=0
    halt=None
    rate=.0035


def decision(folder,hazard=None):
    h=read(folder/'handoff.json')
    final=next((q for q in h.get('sides',[]) if q['face']=='y_pos'),None)
    if not final:return
    first=final.get('prior_press',final)
    c,r=first.get('contact'),first.get('retreat')
    if c is None or r is None or r-c<20 or not first.get('approach'):return
    start=next(q['tick']for q in h['wiped']if q['phase']=='sides_clear_x')+4
    ticks={u['tick']:u for u in h['gate']}
    w=Observe()
    w.stage=first['approach']
    w.faces=[dict(face='y_pos',contact=c,approach=w.stage)]
    w.origin=np.asarray(h['seat_reference']['center'])
    w.mark=c;w.retreat=r;w.clear=r+1
    w.height=first['height']
    w.side_load=ticks[start+w.stage]['angle']
    w._finger_trace=deque(maxlen=24);w._free_until=None;w.contact_history=[]
    if hazard=='repeat':w.faces[-1]['prior_press']=dict(reason='dwell')
    if hazard=='height':w.height+=.05
    if hazard=='timeout':w.stage=c-428
    with np.load(folder/'robot.npz')as z:
        sig={k:z[k]for k in ('p','q','r','prev')}
    for t in range(c-24,c+20,4):
        i=(start+t)//4
        obs=dict(eef_pos=sig['p'][i],eef_quat=sig['r'][i],joint_pos=sig['q'][i])
        tip,local,_,w.frame=_measured(obs)
        sample=ticks[start+t].copy()
        if hazard=='stale' and t==c:sample['fresh']=False
        if hazard=='lost' and t==c+16:sample['state']='lost'
        if hazard=='load' and t==c+16:sample['angle']+=.01
        w.gate=NS(retained=lambda:True)
        prior=sig['prev'][i,7:10]
        w.prepare(obs,sig['prev'][i])
        # The observed next request is the unchanged controller's proposal,
        # never a subsequent measurement or input to unopposed().
        w.candidate=sig['prev'][i+1,7:10]
        row=w.advance(t,tip[1],local,prior,sample)
        if w.faces[-1].get('free_ticks'):
            assert t==c+16 and w.phase=='approach' and w.accepted_at is None
            assert w.faces[-1]['contact']is None and w.faces[-1]['initial_contact']==c
            assert np.max(np.abs(row-prior))<=w.rate+1e-7
            assert float((w.frame@(row-local))[1])<=.0075
            return True
        assert np.array_equal(row,w.candidate)
    return False


def test():
    ref={r['scene']:r for r in plan_for('whole-verified')}
    plan=plan_for('whole-motion')
    assert len(plan)==len(ref)==20
    for j in range(10):assert cases(plan,j)==(2*j,2*j+1)
    for r in plan:
        assert r==dict(ref[r['scene']],wallctl='motion')
        Profile(wall=r['wallctl'],insertion=r['insertion'],release_guard=r['release_guard'],
                surface_checks=r['surface_checks'],wrist_response=r['wrist_response'],early_descent=r['early_descent'])
    for v in ('verified','motion','supported'):
        agent=install(NS(_command=lambda *a:None,sides=None),v)
        bind(agent);stroke(agent)
        k=agent.side_factory
        assert k.needs_retest is WristCheck.needs_retest
        assert issubclass(k,FingerCheck)==(v=='motion')
        assert k.link_check==(v!='supported') and k.load_only and k.far_only
        w=k.__new__(k)
        assert not w.needs_retest(dict(weak_load=True))
        if k.link_check:assert not w.needs_retest(dict(deflection=dict(weak_bend=True),link_support=1))
    class Stroke(Downstroke,Reference):
        motion_check=True
        stroke_prior=.003
        phase='approach'
        last=np.zeros(3)
        mark=64
        clear=144
        retreat=120
        halt=None
        candidate=np.zeros(3)
    w=Stroke()
    f=dict(face='y_pos',contact=64)
    w.faces=[f]
    w.advance(64,np.zeros(3),None,None,None)
    w.stroke_used=.0018
    w.phase='approach'
    w.mark=96
    f.update(contact=96,free_ticks=12)
    w.advance(96,np.ones(3),None,None,None)
    assert w.stroke_used==.0018 and f['vertical']['resumed']==[96] and w.pre_tip==0.
    f['prior_press']=dict(reason='dwell')
    w.advance(96,np.ones(3),None,None,None)
    assert w.stroke_used==0. and w.pre_tip==1.
    counts=Counter()
    for name in ('whole-next','whole-sensing','whole-support','whole-verified','wrist-level',
                 'wrist-load','finger-sense','fixture-pairs','recheck-pairs','demo-down'):
        root=H/name
        job=(root/'job.id').read_text().strip()
        for p in sorted((root/job).glob('*/summary.json')):
            change=decision(p.parent)
            if change is None:continue
            s=read(p)
            hit=bool(s['points']['4b_wipe_wall_y_pos'])
            counts[change,hit]+=1
            if change:
                print('Would resume',name,p.parent.name,s['scene'],'credited',hit)
                for h in ('lost','stale','repeat','height','timeout','load'):
                    assert decision(p.parent,h)is False
    print('Recorded first decisions (resume, credited)',counts)
    assert counts[True,False]>=4 and counts[False,True]>=50
    print('Wrist veto, shared descent budget, pressure, stale, expiry and retained-grip guards passed.')


if __name__=='__main__':test()
