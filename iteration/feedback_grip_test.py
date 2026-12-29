"""Replay the first possible correction from each recorded grip approach.

A replay can verify eligibility and requested motion. Only a fresh rollout
can tell whether the pad makes contact.
"""
from types import SimpleNamespace as Box
import numpy as np
from scipy.spatial.transform import Rotation as R
from feedback_pair_worker import cases
from hybrid_launch import plan_for,read,H
from hybrid_wipe import _measured
from galbot_client.hybrid_backend import Profile
from feedback_settle import Pad,heading
from feedback_tilt import Near,folded_risk,limit_tilt,APPROACH_LIMIT


def plan():
    base={r['scene']:r for r in plan_for('whole-verified')}
    r=plan_for('whole-grip')
    assert len(base)==len(r)==20
    for j in range(10):assert cases(r,j)==(2*j,2*j+1)
    for trial in r:assert trial==dict(base[trial['scene']],grip_alignment=True)
    opts=dict(wall='verified',wrist_response=True,surface_checks=True,grip_alignment=True)
    Profile(**opts)
    for other in (dict(wall='travel'),dict(grip_alignment=1),dict(surface_checks=False)):
        try:Profile(**{**opts,**other})
        except ValueError:continue
        raise AssertionError(other)


def data(key):
    path=H/key
    h=read(path/'handoff.json')
    def phase(s):return next(a['tick']for a in h['wiped'] if a['phase']==s)
    start,wall,dwell=map(phase,('settle','wall','dwell'))
    with np.load(path/'robot.npz') as z:
        q,p,r,cmd=(z[k]for k in ('q','p','r','prev'))
    def pose(t):
        i=t//4
        return dict(joint_pos=q[i],eef_pos=p[i],eef_quat=r[i])
    def point(t):return _measured(pose(t))[0][1]
    samples={a['tick']:a for a in h['gate']}
    m=Box(phase='settle',wall=None,wall_touch=None,halt=None,clear=start,age=start+4,
          side_load=samples[wall]['angle'],load=samples[start]['angle'],still=0,missing=0,
          bottom=point(start)[2]-.086,column=point(start)[:2],depart=point(wall))
    obj=Box(pressure=m,gate=Box(retained=lambda:True),diag=start,failed=None,sides=None,done=False)
    return start,wall,dwell,pose,cmd,samples,obj


def advance(key,fault=None,enabled=True):
    start,wall,dwell,pose,cmd,samples,w=data(key)
    forward=Pad(adaptive=True)
    baseline=Pad(adaptive=True)
    forward.grip_alignment=enabled
    p=w.pressure
    for i in range(start,dwell,4):
        w.diag=i;p.age=i+4
        if i>=wall:p.phase='wall';p.wall=wall
        obs=pose(i);v=samples[i].copy();now=cmd[i//4].copy();target=cmd[i//4+1].copy()
        if i>=wall:
            if fault=='stale':v['fresh']=False
            if fault=='pressure':p.still=1
            if fault=='lift':p.wall_touch=i
            if fault=='open':v['state']='unknown'
            if fault=='stuck':obs=pose(wall)
            if fault=='second':p.wall=wall+4
        # During settling run the unmodified routine in parallel as a control.
        # A normal settling roll is not a new intervention.
        if i<wall:target[10:14]=now[10:14]
        before=baseline.update(w,obs,now,target.copy(),v)
        if fault=='second':forward.initial_wall=wall
        out=forward.update(w,obs,now,target,v)
        if not np.array_equal(before,out):
            assert i>=wall and not fault and enabled
            assert np.array_equal(before[:10],out[:10]) and np.array_equal(before[14:],out[14:])
            old=R.from_quat(before[10:14]);new=R.from_quat(out[10:14])
            np.testing.assert_allclose(old.as_matrix()[:,0],new.as_matrix()[:,0],atol=1.e-6)
            assert 0.<(old.inv()*new).magnitude()<=.01501
            assert dwell-i>=24 and forward.log[-1]['resumed']
            print('Resume opportunity',key,i,'ahead of dwell',dwell-i)
            return True
    return False


def fold(key,expected):
    start,wall,dwell,pose,cmd,samples,w=data(key)
    p=w.pressure
    prior=cmd[wall//4]
    obs=pose(wall)
    sample=samples[wall]
    _,_,_,frame=_measured(obs)
    req=frame@R.from_quat(prior[10:14]).as_matrix()
    risk=folded_risk(obs,sample,req)
    assert ((risk or 0.)>=.65)==expected
    for override in (dict(fresh=False),dict(detection=None),dict(aligned=False),
                     dict(detection=[np.nan,53.,661.]),dict(state='unknown')):
        assert folded_risk(obs,{**sample,**override},req)is None
    control=Near(strong=True);candidate=Near(strong=True)
    candidate.grip_alignment=True
    p.wall=wall;p.phase='wall'
    for i in range(wall,dwell,4):
        obs=pose(i);v=samples[i];w.diag=i;p.age=i+4
        prior=cmd[i//4]
        ref=control.apply(w,obs,prior,prior.copy(),v)
        out=candidate.apply(w,obs,prior,prior.copy(),v)
        if not np.array_equal(ref,out):
            assert expected and candidate.marked and i<dwell-20
            def tip(row):return row[7:10]-.21*R.from_quat(row[10:14]).as_matrix()[:,0]
            np.testing.assert_allclose(tip(ref),tip(out),atol=2.e-7)
            _,_,_,frame=_measured(obs)
            direction=frame@R.from_quat(out[10:14]).as_matrix()
            assert direction[0,0]>=APPROACH_LIMIT-.00001
            print('Limited approach',key,'at',i,'risk',round(risk,3))
            return
    assert not expected


if __name__=='__main__':
    plan()
    for key in ('whole-verified/102702/14','whole-pivot/103697/0','whole-contact/103210/10'):
        assert advance(key)
        assert not advance(key,enabled=False)
    for fault in ('stale','pressure','lift','open','stuck','second'):
        assert not advance('whole-verified/102702/14',fault)
    assert not advance('whole-transit/104006/0')
    fold('whole-release/103853/12',True)
    fold('whole-release/103853/2',True)
    fold('whole-verified/102702/14',False)
    fold('whole-transit/104006/0',False)
    print('Fixed profile, wrist marker, tip preservation, age, pressure and grip checks passed')
