"""Check optional wrist retry vetoes against the public sensor stream up to the decision."""
from collections import Counter
from types import SimpleNamespace as NS
from pathlib import Path
import json,numpy as np
from hybrid_launch import H,read,plan_for
from feedback_wrist_response import WristCheck,loaded_fingers,bind
from feedback_fingers_test import Reference
from feedback_pair_worker import cases
from galbot_client.hybrid_backend import Profile
from feedback_wipe import install
from hybrid_wipe import _measured

class Observe(WristCheck,Reference):
    phase='approach'
    missing=0
    halt=None
    link_check=True
    load_only=True
    normal=np.array([0.,1.])

def decision(folder):
    h=read(folder/'handoff.json')
    f=next((v for v in h.get('sides',[]) if v['face']=='y_pos'),None)
    if not f:return
    first=f.get('prior_press',f)
    if first.get('reason')!='dwell' or first.get('contact') is None:return
    start=next(v['tick']for v in h['wiped']if v['phase']=='sides_clear_x')+4
    c,r=first['contact'],first['retreat']
    w=Observe()
    w.faces=[dict(face='y_pos',contact=c,retreat=r,reason='dwell')]
    w.mark=c;w.retreat=r;w.clear=r+1000;w.candidate=None
    w.origin=np.array(h['seat_reference']['center'])
    ticks={q['tick']:q for q in h['gate']}
    with np.load(folder/'robot.npz')as z:
        data={k:z[k]for k in ('p','r','q','prev')}
    for t in range(c-48,r+45,4):
        tick=start+t
        if tick not in ticks:return
        j=tick//4
        obs=dict(eef_pos=data['p'][j],eef_quat=data['r'][j],joint_pos=data['q'][j])
        sample=ticks[tick]
        tip,local,root,w.frame=_measured(obs)
        w.gate=NS(retained=lambda:True)
        w.prepare(obs,data['prev'][j])
        w.advance(t,tip[1],local,data['prev'][j,7:10],sample)
    v=w.faces[-1]
    if not v.get('deflection'):return
    # Join the evaluator event only after reconstructing the first decision.
    q=read(folder/'summary.json')
    award=q['events'].get('4b_wipe_wall_y_pos')
    hit=award is not None and round(50*award)<=start+r+44
    return q['scene'],v['deflection']['weak_bend'],w.needs_retest(v),hit,v.get('link_support')

def test():
    a=np.array([[i,0.,0.,.25,1.] for i in range(-48,53,4)])
    assert loaded_fingers(a,0,44)is None
    a[12:,1:3]=np.array([.000022,-.000006])
    assert loaded_fingers(a,0,44)==28
    for i,y in ((0,16),(1,np.nan),(2,np.inf),(4,0.)):
        b=a.copy();b[14,i]=y
        assert loaded_fingers(b,0,44)is None
    assert loaded_fingers(a[1:],0,44)is None
    b=a.copy();b[:,3]+=np.arange(len(a))*.00035
    assert loaded_fingers(b,0,44)is None
    plan=plan_for('whole-verified')
    assert len(plan)==len({v['scene'] for v in plan})==20
    assert {v['scene'] for v in plan}=={v['scene'] for v in plan_for('whole-system')}
    for i in range(10):assert cases(plan,i)==(2*i,2*i+1)
    for s in plan:
        Profile(insertion=s['insertion'],wall=s['wallctl'],release_guard=s['release_guard'],
               surface_checks=s['surface_checks'],wrist_response=s['wrist_response'],early_descent=s['early_descent'])
    for wall in ('supported','verified'):
        w=install(NS(_command=lambda *args:None,sides=None),wall)
        bind(w)
        assert w.side_factory.link_check==(wall=='verified') and w.side_factory.load_only and w.press_retry.protect_retry
    counts=Counter()
    for case in ['whole-sensing/102510/3','whole-sensing/102510/4','whole-sensing/102510/7']:
        s,weak,retest,hit,end=decision(H/case)
        assert hit and not retest
        print('Previous retry avoided',s,'by',('linkage' if weak else 'wrist'))
    for tag in ('whole-next','whole-sensing','whole-support','finger-sense','wrist-load','demo-down','wrist-level','fixture-pairs','recheck-pairs'):
        home=H/tag
        key=(home/'job.id').read_text().strip()
        for summary in (home/key).glob('*/summary.json'):
            z=decision(summary.parent)
            if not z:continue
            s,weak,retest,hit,end=z
            assert not retest or weak
            counts['valid']+=1
            if weak:counts['weak']+=1
            if weak and not retest:counts['veto_hit' if hit else 'veto_miss']+=1
            if retest:counts['retry_hit' if hit else 'retry_miss']+=1
    print('Sensor reconstruction, before withdrawal and kinematic guards',counts)
    assert counts['veto_hit']>=2 and counts['retry_miss']>=2

if __name__=='__main__':test()
