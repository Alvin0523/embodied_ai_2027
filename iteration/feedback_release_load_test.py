"""Test the bounded pressure response against a stationary fixture and recorded public inputs."""
from types import SimpleNamespace as NS
from unittest.mock import patch
from collections import deque
from pathlib import Path
import json
import numpy as np
from hybrid_install import Install,ReleaseCheck,_rot
from hybrid_wipe import _measured
from hybrid_launch import plan_for,H
from feedback_pair_worker import cases
from galbot_client.hybrid_backend import Profile

def synthetic(mode='unwind_only',offset=.024,depth=.080,side=.080):
    old=np.zeros(20)
    old[7:10]=[.31+side,.1,.2-depth]; old[13]=1;old[15]=-1
    tip=np.array([.1,.1,.2])
    it=Install.__new__(Install)
    it.stage='lower';it.cut=0;it.start=tip.copy();it.prev=tip.copy();it.release=it.failed=None
    it.events=[];it.log=[];it.peak=.70
    it.release_check=ReleaseCheck();it.release_check.mode=mode
    it.old=tip+np.array([offset,0.,-.035])
    it.before=deque(maxlen=7)
    it.cmd=[np.tile(old,(4,1))];it.support=0
    it.p=json.loads(Path('out/recheck/intent-install/profile.json').read_text())
    it.placement=NS(goal=lambda *args:it.old)
    obs=dict(gripper_pos=np.array([0.,1.56]),joint_pos=np.zeros(80),eef_pos=np.zeros((2,3)),eef_quat=np.zeros((2,4)))
    m=np.stack([tip-.35,tip]),np.array([.312,.10,.18]),np.zeros(3),np.eye(3)
    with patch('hybrid_install._measured',return_value=m):
        for i in range(4 if depth>=.080 else 2):
            it.t=100+i*4
            a=it._action(obs)
            assert np.max(abs(a[16:]))==0. and a[15]<0
            it.cmd.append(np.tile(a,(4,1)))
            if i==0 and it.release_check.started is None:break
    return it

def test():
    plan=plan_for('unwind-pairs')
    for i in range(8):assert cases(plan,i)==(i*2,i*2+1)
    for s in plan:Profile(insertion=s['insertion'],wall=s['wallctl'],release_guard=s['release_guard'])
    for mode in ('unwind_only','unwind'):
        it=synthetic(mode)
        moves=np.diff(np.array([c[0]for c in it.cmd]),axis=0)
        assert it.failed is None and len(moves)==4 and it.release is None
        assert np.allclose(moves[:,7],[-.005,-.005,-.005,0]) and np.all(moves[:,9]>0.)
        assert np.max(np.linalg.norm(moves[:,7:10],axis=1))<.010
        assert not np.any(moves[:,[0,1,2,3,4,5,6,8,10,11,12,13,14,15,16,17,18,19]])
    for mode in ('both','probe','clear','probe_clear','early'):
        assert not any('unwind_m'in v for v in synthetic(mode).log)
    for kw in (dict(side=.059),dict(depth=.055)):
        assert not any('unwind_m'in v for v in synthetic(**kw).log)
    r=ReleaseCheck();r.mode='unwind'
    w=np.array([.084,.002]);u=np.array([.11,.002])
    assert r.unwind(100,True,.007,.08,w,u)is None
    r.started=100
    for t,c,z,g,v,h in [(100,False,.007,.08,w,u),(100,True,.007,.08,w,-u),
                         (104,True,.007,.08,w,u),(100,True,.0,.08,w,u),
                         (100,True,.007,.08,w,u*np.nan),(100,True,.007,.08,w,.5*u)]:
        assert r.unwind(t,c,z,g,v,h)is None
    print('Pressure branch, step bounds, untouched controls and candidate isolation passed')

def replay():
    # Positive and negative controls. Reconstruct the first changed action
    # in each history, without pretending subsequent motion is observed.
    from feedback_insertion import tracking
    tags=['whole-next','whole-sensing','demo-down','recheck-pairs','wrist-level',
          'fixture-pairs','wrist-load','finger-sense','whole-support','whole-client']
    outcomes=[];seen=0
    for tag in tags:
        home=H/tag
        if not (home/'job.id').is_file():continue
        job=(home/'job.id').read_text().strip()
        for path in (home/job).glob('*/summary.json'):
            run=path.parent
            late=json.loads((run/'handoff.json').read_text()).get('later') or {}
            row=next((r for r in late.get('install_log',[]) if 'relieve'in r),None)
            if not row:continue
            seen+=1
            with np.load(run/'robot.npz')as z:
                assert row['tick']%4==0 and int(z['stride'])==4
                idx=row['tick']//4
                action=z['prev'][idx].copy()
                obs=dict(joint_pos=z['q'][idx],eef_pos=z['p'][idx],eef_quat=z['r'][idx])
            tips,local,root,frame=_measured(obs)
            now=frame.T@(tips[1]-root)
            q=_rot(action)
            tip=action[7:10]-.21*q[:,0]
            assert np.linalg.norm(tips[1]-row['tip'])<.0001
            assert abs((now-tip)[2]-row['lag'])<.0001
            r=ReleaseCheck();r.mode='unwind';r.started=row['tick']
            v=action[7:9]-local[:2];u=tip[:2]-now[:2]
            d=r.unwind(row['tick'],True,row['relieve'],row['lag'],v,u)
            if d is None:continue
            assert row['xy']<=.025 and np.linalg.norm(v+d)<np.linalg.norm(v)
            assert np.linalg.norm(u+d)<np.linalg.norm(u)
            old=action[7:10].copy();action[9]+=row['relieve'];action[7:9]+=d
            assert tracking(action,local,q,now,old)
            assert .00001<np.linalg.norm(action[7:9]-old[:2])<.005001
            result=json.loads(path.read_text())
            outcomes.append((job,run.name,result['score'],(result.get('blocked')or{}).get('reason')))
    print('Visible pressure histories',seen,'proposed changes',outcomes)
    fixed={('102186','5'),('102186','8'),('102402','6'),('101674','5'),('102591','0'),('102397','2'),('102397','9')}
    assert fixed.issubset((j,k)for j,k,_,_ in outcomes)

if __name__=='__main__':test();replay()
