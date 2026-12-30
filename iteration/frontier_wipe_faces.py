"""Assisted multi-face diagnostic. Replay only to the floor withdrawal.

Run the x+ controller live, then compare two approaches to the near side.
Each additional press requires fresh wrist, finger and pose feedback.
Earlier scores verify the offline fixture. The controller never reads events.
"""
import json
import os
import sys
from hashlib import sha256

import cv2
import numpy as np

from frontier_wipe_wall import Wall, select, pose, ROOT, CAMS, ordered

SOURCE = 'w12-0'
HASH = '911b573819f26afaacb262a177905c2145927b5abae56bc72e79b29e635fcd81'
NAMES = ['4b_wipe_wall_'+k for k in ('x_pos','y_neg','y_pos','x_neg')]
NORMALS = np.array([[1.,0.,0.],[0.,-1.,0.],[0.,1.,0.],[-1.,0.,0.]])
BUDGET = 1840


def fixture():
    folder,row,s,prefix,first = select(SOURCE)
    assert len(prefix)==2584 and row['scene']==6361 and sha256(prefix.tobytes()).hexdigest()==HASH
    return folder,row,s,prefix,first


class Faces(Wall):
    def __init__(self,prefix,first,close,variant):
        assert variant in (0,1)
        super().__init__(prefix,first,close,0)
        self.inset = variant*.085
        self.continuation_at = self.stop_at = self.reason = None
        self.faces = []
        self.diagnostics = []

    def block(self,t,reason):
        if self.stop_at is None:
            self.stop_at,self.reason = t,reason
        self.phase = 'blocked'

    def begin(self,t,p):
        j = len(self.faces)
        if j == len(NAMES):
            self.phase = 'finished'
            return
        self.face,self.normal = NAMES[j], NORMALS[j]
        self.faces.append(dict(face=self.face,start=t,contact=None,retreat=None,end=None,stop=None))
        self.stage = t
        self.start = p.copy()
        self.align = p.copy()
        if j==1:
            self.align[0] -= self.inset
        elif j==3:
            # Pull back toward the interior before crossing the box.
            self.align[1] = self.origin[1]
        self.still = 0
        self.phase = 'align'
        print('Approaching',self.face,t,'tip',p-self.origin,flush=True)

    def withdraw(self,t,p,reason):
        self.phase = 'withdraw'
        self.faces[-1].update(retreat=t,stop=reason)
        dist = (p-self.start)@self.normal
        self.back = p-min(.060,max(.0,dist))*self.normal
        self.stage = t

    def step(self,t,p,local,frame,target,load):
        n = self.normal
        d = p-self.start
        lag = float((frame@(target-local))@n)
        moved = float((p-self.last)@n)
        self.last = p.copy()
        tangent = d-(d@n)*n
        tangent[2] = 0.
        if self.phase == 'align':
            if np.linalg.norm((self.align-p)[:2]) < .009:
                self.phase = 'advance'
                self.start = p.copy()
                self.stage = t
                tangent[:] = 0.
            elif t-self.stage>=320:
                self.block(t,'alignment_timeout')
        if self.phase in ('advance','hold') and np.linalg.norm(tangent)>.045:
            self.block(t,'lateral_drift')
        if self.phase == 'advance':
            stalled = lag>self.rate and moved<self.rate/5
            self.still = self.still+1 if stalled else 0
            if self.still>=2 or (load>.012 and lag>self.rate):
                self.faces[-1]['contact'] = t
                self.phase = 'hold'
            elif (p-self.origin)@n > .34 or t-self.stage>=560:
                self.withdraw(t,p,'travel_limit')
            elif (local[0]>.66 and frame[:,0]@n>0) or (local[1]>.17 and frame[:,1]@n>0):
                self.withdraw(t,p,'reach_limit')
        if self.phase=='hold' and t-self.faces[-1]['contact'] >= 12*4:
            self.withdraw(t,p,'pressure')
        change = np.zeros(3)
        if self.phase == 'align':
            change = np.clip(self.align-p,-self.limit,self.limit)
        elif self.phase in ('advance','hold'):
            extension = (min(self.limit,lag+self.rate/2) if self.phase=='advance'
                         else min(self.limit,max(self.rate/2,lag)))
            change = n*extension-np.clip(tangent,-self.rate,self.rate)
        elif self.phase == 'withdraw':
            if np.linalg.norm((p-self.back)[:2]) < .010:
                self.faces[-1]['end'] = t
                self.phase = 'recheck'
                self.stage = t
            elif t-self.stage>=120:
                self.block(t,'retreat_timeout')
            else:
                change = np.clip(self.back-p,-self.limit,self.limit)
        elif self.phase == 'recheck' and t-self.stage>=24:
            self.begin(t,p)
        change[2] = np.clip(self.height-p[2],-self.rate,self.rate)
        desired = local+frame.T@change
        delta = np.clip(desired-target,-self.rate,self.rate)
        self.diagnostics.append([t,self.face,self.phase,p.tolist(),lag,moved,load])
        if self.phase in ('blocked','recheck','finished'):
            return target.copy()
        return target+delta

    def predict(self,obs):
        t = len(self.cmd)*4
        if self.continuation_at is None:
            out = super().predict(obs)
            if self.phase=='finished':
                p,_,frame = pose(obs)
                if (self.touch is None or self.face!=NAMES[0] or not self.gate.retained()
                        or np.linalg.norm(p-self.start)>.06):
                    self.block(t,'first_face_unverified')
                else:
                    self.faces.append(dict(face=self.face,start=self.cut,contact=self.touch,
                                           retreat=self.retreat,end=t,stop='pressure'))
                    self.height,self.frame = p[2],frame.copy()
                    self.continuation_at = t+4
                    self.phase = 'recheck'
                    self.stage = t
            if self.phase=='blocked':
                self.block(t,'first_face_blocked')
            return out
        self.gate.observe(t,obs)
        r = self.gate.samples[-1]
        p,local,frame = pose(obs)
        out = self.cmd[-1][-1:].repeat(4,axis=0)
        load = abs(r['angle']-self.start_load)
        self.missing = 0 if r['aligned'] else self.missing+1
        if self.lost is None and r['state']=='lost':
            self.lost = t
        if self.lost is not None or load>.085 or self.missing>=4:
            self.block(t,'grip')
        elif not np.isfinite(np.r_[p,local,frame.ravel(),load]).all():
            self.block(t,'sensor')
        elif (abs(p[2]-self.height)>.04 or np.linalg.norm(frame-self.frame)>.16
              or np.linalg.norm(local-out[0,7:10])>.050):
            self.block(t,'drift')
        elif (not .21<local[0]<.70 or not -.48<local[1]<.22
              or np.linalg.norm(np.diff(obs['eef_pos'],axis=0))<.26):
            self.block(t,'arm_limit')
        elif self.phase not in ('blocked','finished') and self.gate.retained():
            out[:,7:10] = self.step(t,p,local,frame,out[0,7:10],load)
        self.cmd.append(out.copy())
        assert (out[:,15]<0).all() and (out[:,16:]==0).all() and np.isfinite(out).all()
        return out


def verify(issued,w):
    assert np.array_equal(issued[:w.cut],w.prefix)
    assert (issued[w.cut:,16:]==0).all() and (issued[w.cut:,15]<0).all()
    assert np.abs(np.diff(issued[w.cut-1:,7:10],axis=0)).max()<=w.rate+1e-6
    if w.continuation_at:
        t=w.continuation_at
        assert (issued[t:,:7]==issued[t-1,:7]).all() and (issued[t:,10:]==issued[t-1,10:]).all()
        if w.stop_at is not None:
            assert (issued[w.stop_at:]==issued[w.stop_at-1]).all()


def run_trial(index):
    from wipe_trial import Record, run, pending, atomic, W
    if not pending() or any((p/'STOP').exists() for p in (ROOT,ROOT.parent,W)):
        raise RuntimeError('Stopped or outside experiment window')
    folder,row,s,prefix,first = fixture()
    dst = ROOT / os.environ['SLURM_ARRAY_JOB_ID'] / str(index)
    dst.mkdir(parents=True,exist_ok=False)
    w = Faces(prefix,first,s['next_grip'],index)
    policy = Record(w)
    limit = len(prefix)+BUDGET
    result = run(policy,dst/'run',4,limit,rate=50,local_scene_seed=row['scene'])
    policy.save(dst/'robot.npz',4)
    issued = np.concatenate(w.cmd)[:result['steps']]
    np.savez(dst/'trace.npz',cmd=issued)
    atomic(dst/'feedback.json',json.dumps(w.log,indent=2))
    atomic(dst/'continuation.json',json.dumps(w.diagnostics,indent=2))
    atomic(dst/'wrist-evidence.json',json.dumps(w.gate.samples,indent=2))
    events = [json.loads(line) for line in next(dst.rglob('events.jsonl')).read_text().splitlines()]
    sent = np.asarray([e['values'] for e in events if e['type']=='action'])
    assert sent.shape==issued.shape and np.allclose(sent,issued,rtol=1e-5,atol=1e-5)
    verify(issued,w)
    hits = {e['point']:e['sim_time_s'] for e in events if e['type']=='score_point'}
    valid = bool(w.armed and ordered(s,hits,row['cut']) and row['cut']/50+.5 <= hits.get('4b_wipe_floor',-1)<w.cut/50)
    credited = [k for k,t in hits.items() if valid and k in NAMES and t>=w.cut/50+.50
                and (w.stop_at is None or t<w.stop_at/50) and (w.lost is None or t<w.lost/50)]
    new = [k for k in credited if k!=NAMES[0] and w.continuation_at and hits[k]>=w.continuation_at/50+.50]
    retained = bool(valid and w.lost is None and w.stop_at is None and result['steps']==limit and w.gate.retained())
    summary = dict(assisted=True,source=str(folder),trial=index,scene=row['scene'],cut=w.cut,limit=limit,
                   steps=result['steps'],prefix_sha256=HASH,armed=w.armed,valid=valid,face=w.face,
                   tracking_limit=w.limit,phase=w.phase,contact_proxy=w.touch,retreat=w.retreat,lost=w.lost,
                   scores=hits,credited=credited,retained_candidate=retained,wall_with_retention=retained and bool(credited),
                   inset_m=w.inset,faces=w.faces,continuation_at=w.continuation_at,stop_at=w.stop_at,
                   stop_reason=w.reason,new_credited=new,all_walls_with_retention=retained and len(credited)==4)
    atomic(dst/'summary.json',json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    if sys.argv[1:]==['--check']:
        from frontier_wipe_faces_check import check
        check()
    elif not sys.argv[1:]:
        run_trial(int(os.environ['SLURM_ARRAY_TASK_ID']))
    else:
        raise ValueError('Use --check or a Slurm array')
