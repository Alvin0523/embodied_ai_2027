"""Evaluate the new anti-windup option offline on logged feedback."""
from pathlib import Path
import json
from collections import Counter
import numpy as np
from hybrid_install import ReleaseCheck,unwind_tip,edge_support,_rot,_cap
from hybrid_wipe import _measured
from feedback_paired import H,read


def compare(path):
    s=read(path/'summary.json')
    if s.get('assisted') or s['score']<8 or not (path/'handoff.json').is_file():return
    l=read(path/'handoff.json').get('later')or{}
    trace=[x for x in (l.get('install_log')or[])if x['phase']=='lower']
    if len(trace)<4 or 'xy'not in trace[0]:return
    est={t['tick']:t for t in l.get('measured_correction')or []}
    if not est:return
    for j,a in enumerate(trace):
        if a['tick']not in est:continue
        item=est[a['tick']]
        z=a['tip'][2]-item['tip_goal'][2]
        if edge_support(trace[max(0,j-2):j+1],z):
            return bool(l.get('seated')),a
    return bool(l.get('seated')),None


def check():
    cover=Counter()
    selected=[]
    for s in H.glob('*/*/*/summary.json'):
        row=compare(s.parent)
        if row is None:continue
        base,action=row
        cover['total']+=1;cover['seated']+=base
        if action:
            cover['active']+=1;cover['active_seated']+=base
            selected.append((s.parent,action['tick']))
    print(cover,[(str(p.relative_to(H)),t) for p,t in selected])
    assert (H/'whole-next/101674/5',7024)in selected
    for name in ('reserve-margin/101502/1','whole-next/101674/0','whole-next/101674/1','shift-balance/101592/4'):
        row=compare(H/name)
        assert row[0]and row[1]is None
    for path,t in selected:
        with np.load(path/'robot.npz')as z:
            i=t//4
            obs=dict(joint_pos=z['q'][i],eef_pos=z['p'][i],eef_quat=z['r'][i],gripper_pos=z['g'][i])
        tips,local,root,frame=_measured(obs)
        tip=frame.T@(tips[1]-root)
        with np.load(path/'trace.npz')as z:cmd=z['cmd']
        p,requested=(c[7:10]-.21*_rot(c)[:,0]for c in cmd[t-1:t+1])
        if requested[2]>p[2]:continue
        test=unwind_tip(p,requested,tip)
        if '101674/5' in str(path):print('Pre/post leads',p-tip,test-tip)
        assert np.linalg.norm(test[:2]-p[:2])<.002001
        assert np.linalg.norm(test[:2]-tip[:2])<=max(.030001,np.linalg.norm(p[:2]-tip[:2]))
        assert test[2]>=p[2] and test[2]-p[2]<.002001
    # Take a fixed wrist through ten repeated downward requests.
    p=np.array([-.04,.03,-.052])
    for _ in range(10):p=unwind_tip(p,p+[.002,.001,-.009],np.zeros(3))
    assert abs(np.linalg.norm(p[:2])-.030)<1.e-6 and abs(p[2]+.035)<1.e-6
    r=ReleaseCheck()
    r.mode='early'
    assert r.relieve(8,False,.067,.015) is None
    assert 0.<r.relieve(12,True,.067,.015)<=.0075
    assert not r.pause(12,.0005) and r.pause(16,.004)
    print('Preload limit, existing relief and rebound checks passed.')
if __name__=='__main__':check()
