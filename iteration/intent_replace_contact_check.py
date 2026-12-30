"""Archived joint-proxy replay and held-out camera counterexamples.

The two prior retry pilots retained scalar errors but omitted raw joint states.
Closed-loop performance still requires a simulator trial. The archived camera
and measured wrist heights are real. Wrist XY and orientation are estimates
from the preceding command. Development examples use exact measured FK.
"""
import json
from unittest.mock import patch
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from intent_replace_contact import Contact,LearnedContact,original,S,OUT,WORK,Z,CAM
from intent_replace_cache import images


def replay(index):
    run=OUT.parent/'frontier-retry/93207'/str(index)
    prior=json.loads((run/'control.json').read_text())
    cmd=np.load(run/'trace.npz')['cmd']
    t=min(s['tick'] for s in prior if abs(s['z_error'])<.020)
    ticks=t+np.array([0,4,8])
    im=images(next(run.rglob(CAM+'.mp4')),ticks,50)
    rows=[s for s in prior if s['tick'] in ticks]
    assert len(rows)==3
    tests=[]
    for s,g in zip(rows,im):
        w=np.eye(4)
        w[:3,:3]=Rot.from_quat(cmd[s['tick']-1,10:14]).as_matrix()
        w[:2,3]=cmd[s['tick']-1,7:9]
        w[2,3]=Z+s['z_error']
        if s['phase']=='close':
            s.update(phase='descend',parked=True)
        tests.append((s,w,g))
    contact=Contact()
    outcomes=[contact.accept(s,w,g,original.FORM) for s,w,g in tests]
    assert outcomes==[False,False,True],(index,rows)
    for fault in ('motion','stale','absent','outside','angle','closed','height','wrong_target','blocked'):
        contact.frames.clear()
        for s,w,g in tests:
            s=dict(s)
            if fault=='motion':s['velocity']=[.02,0.]
            if fault=='stale':g=im[0]
            if fault=='absent':g=None
            if fault=='outside':s['tray']=(WORK+np.array([.050,0.])).tolist()
            if fault=='angle':s['angle']=.21
            if fault=='closed':s['grip']=1.1
            if fault=='height':s['z_error']=.021
            if fault=='blocked':s['parked']=False
            with patch.object(contact,'measure',return_value=(np.array([[0.,0.,1.]]*2),np.array([[0.,0.,.05]]*2))) if fault=='wrong_target' else patch.object(contact,'measure',wraps=contact.measure):
                assert not contact.accept(s,w,g,original.FORM),fault
    # Exercise the actual handoff and enforce the original three-observation vote.
    for fault in ('none','stale','capture'):
        m=LearnedContact(cmd[:t])
        m.t=t
        m.cmd=[cmd[t-4:t].copy()]
        m.dock.parked=True
        m.axis=np.array([1.,0.,0.])
        for s,w,g in tests:
            m.goal=np.array(s['tray'])
            obs={'gripper_pos':np.zeros(2),CAM:np.repeat((im[0] if fault=='stale' else g)[:,:,None],3,axis=2)}
            if fault=='capture':
                # Fixture-only marker. The old recordings do not contain joint arrays.
                obs['joint_pos']=np.full(77,s['tick'],np.float32)
            with patch.object(original,'measured',return_value=(w,np.eye(3),np.zeros(3))):
                out=m.predict(obs)
            assert np.all(out[:,16:]==0.)
            assert (out[0,15]<0)==(fault!='stale' and s['tick']==ticks[-1])
        if fault=='capture':
            info=m.intervention
            assert np.array_equal(info['ticks'],ticks)
            assert np.array_equal(info['joints'][:,0],ticks)
            assert info['unforced'][-1,15]>0 and info['issued'][15]<0
            assert np.array_equal(info['issued'],out[0])
            assert len(np.unique(info['wrist_gray'],axis=0))==3
        else:
            assert m.intervention is None
    print('recorded proxy',index,[r['intent_votes'] for r in rows],ticks[-1],flush=True)
    return dict(index=index,ticks=ticks.tolist(),proxy_close=int(ticks[-1]),rows=rows),tests


def heldout(tests):
    ids=json.loads((OUT.parent/'intent-replace/validation.json').read_text())['dev_ids']
    check=Contact()
    answers={}
    for role,key in [('old','old'),('sponge','sponge'),('replacement','')]:
        picked=0
        recognized=0
        for ep in ids:
            with np.load(S/f'{key}{ep:03d}.npz') as z:
                assert bool(z['dev'])
                frames=z['im'][-3:]
                wrist=z['wrist'][-1]
            p,_=check.measure(frames[-1],wrist)
            recognized+=int(np.all(p.argmax(1)==['old','sponge','replacement'].index(role)))
            check.frames.clear()
            # Substitute held-out wrist imagery at a geometrically valid
            # replacement approach, isolating wrong-object approvals.
            for frame,(s,w,_) in zip(frames,tests):
                yes=check.accept(dict(s),w,frame,original.FORM)
            picked+=int(yes)
        answers[role]=dict(n=len(ids),both_identify_on_dev_fk=recognized,approved_image_swap=picked)
    print('dev',answers,flush=True)
    assert answers['old']['approved_image_swap']==answers['sponge']['approved_image_swap']==0
    return answers


if __name__=='__main__':
    original.Probe=LearnedContact
    records=[]
    for k in range(2):
        original.preflight(k)
        info,tests=replay(k)
        records.append(info)
    report=dict(pilot_proxy=records,counterexamples=heldout(tests),
                caveat='Prior command substitutes wrist XY and orientation. Recorded RGB and measured Z. No contact physics.')
    (OUT/'check.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
