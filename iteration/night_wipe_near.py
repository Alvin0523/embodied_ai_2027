"""Assisted near-wall test after a measured X+ withdrawal.

Keep the open-loop part confined to a verified recorded prefix. Only measured
hand position, fresh wrist alignment and jaw load affect the press and exit.
The two variants cap normal extension relative to the measured wrist. Earlier
failures reached 12–13 mm of normal tracking error before losing the pad.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

from frontier_wipe import ordered
from night_wipe import read, verify
from night_wipe_policy import Lower
from night_wipe_roll import individual

OUT=Path('out/recheck/night-near')
LIVE=1000
NEAR='4b_wipe_wall_y_neg'
FLOOR='4b_wipe_floor'
SIDE='4b_wipe_wall_x_pos'
STARTS=(
    ('frontier-wipe/93112/0',6361,2748,'1bbaecf11b2636d020b0708539ddde60b778e48da4f4cf68bf331ff59c56dd4f'),
    ('night-wipe/94267/1',5962,4544,'36709bb332ac733bb8e2bf2c92bcf1ff144e57ea4915db885f134f234bcdeacf'))


def plan():
    return [dict(origin=i,scene=scene,source=folder,cut=cut,prefix_sha256=digest,normal_cap_m=cap)
            for i,(folder,scene,cut,digest) in enumerate(STARTS) for cap in (.003,.005)]


def fixture(spec):
    assert spec in plan()
    d=Path('out/recheck')/spec['source']
    r=read(d/'summary.json')
    cut=spec['cut']
    if spec['origin']==0:
        from frontier_wipe_faces import fixture as setup
        prior=read(Path('out/recheck/frontier-wipe/93192/0/summary.json'))
        assert prior['continuation_at']==cut and r['retreat']<cut and FLOOR in r['scores']
        _,_,s,early,first=setup()
    else:
        from night_wipe import plan as jobs,fixture as setup
        entries=read(d/'entry.json')
        assert cut==next(x[0] for x in entries if x[1]=='finished')+24
        _,_,s,early,first=setup(jobs()[1])
    assert r['scene']==spec['scene'] and r['assisted'] and r['valid'] and r['armed']
    assert r['retained_candidate'] and r['phase']=='finished' and r['lost'] is None
    assert ordered(s,r['scores'],cut) and r['scores'][SIDE]*50<cut and NEAR not in r['scores']
    with np.load(d/'trace.npz') as z:
        prefix=z['cmd'][:cut].astype('f')
    assert prefix.shape==(cut,20) and sha256(prefix.tobytes()).hexdigest()==spec['prefix_sha256']
    assert np.array_equal(prefix[:len(early)],early) and (prefix[s['next_grip']:,15]<0).all()
    assert (prefix[cut-24:,16:]==0).all()
    return d,s,prefix,first


class Near(Lower):
    def __init__(self,prefix,first,close,cap):
        super().__init__(prefix,first,close,'direct')
        self.cap=cap
        self.exit=None
        self.pressure=[]

    def begin(self,t,p,local,frame,obs):
        self.last=p.copy()
        self.start=p.copy()
        self.column=p[:2].copy()
        self.initial_frame=frame.copy()
        self.load=self.gate.samples[-1]['angle']
        d=p-self.origin
        self.armed=bool(self.gate.retained() and .10<d[0]<.30 and -.20<d[1]<-.035
                        and abs(d[2])<.135 and abs(frame[2,2]-1)<.02)
        self.phase='settle'
        if not self.armed:
            self.stop(t,'handoff')
        print('Assisted near-wall handoff',self.armed,'offset',d,'normal cap',self.cap,flush=True)

    def advance(self,t,p,local,frame,target,sample):
        # Positive distance, motion and pressure point toward the near face.
        distance=float(self.origin[1]-p[1])
        motion=float(self.last[1]-p[1])
        self.last=p.copy()
        lag=float((frame@(local-target))[1])
        load=abs(sample['angle']-self.load)
        fresh=bool(sample['fresh'] and sample['aligned'] and .85<sample['angle']<1.665)
        self.missing=0 if fresh else self.missing+1
        if sample['state']=='lost' and self.lost is None:
            self.lost=t
        self.pressure.append([t,distance,motion,lag,load])
        if self.missing>=4 or self.lost is not None or load>.085:
            self.stop(t,'grip')
        elif not np.isfinite(np.r_[p,local,frame.ravel(),load]).all():
            self.stop(t,'sensor')
        elif (abs(p[0]-self.start[0])>.035 or abs(p[2]-self.start[2])>.035
              or np.linalg.norm(frame-self.initial_frame)>.16 or np.linalg.norm(local-target)>.045):
            self.stop(t,'drift')
        elif not (.18<local[0]<.70 and -.46<local[1]<.22):
            self.stop(t,'reach')
        if not fresh or self.halt is not None or self.phase=='finished':
            return target
        if self.phase=='settle':
            if t-self.cut>=24 and self.gate.retained():
                self.phase='approach'
            elif t-self.cut>96:
                self.stop(t,'handoff timeout')
            return target
        near=distance>.225
        if self.phase=='approach':
            if near and ((lag>=.002 and motion<.00055) or load>.0015):
                self.phase='dwell'
                self.touch=t
            elif distance>.355 or t-self.cut>=724 or load>.012 or lag>.018:
                self.phase='exit'
        if self.phase=='dwell' and (t-self.touch>=48 or load>.005 or lag>.008):
            self.phase='exit'
        if self.phase=='exit' and self.exit is None:
            self.exit=t
            self.back=min(float(self.start[1]),float(p[1])+.065)
        delta=self.start-p
        delta=np.clip(delta,-.004,.004)
        if self.phase=='exit':
            gap=self.back-p[1]
            if gap<.009 and self.gate.retained():
                self.phase='finished'
                self.clear=t
                return target
            if t-self.exit>=204:
                self.stop(t,'withdrawal timeout')
                return target
            delta[1]=min(.010,max(0.,gap))
        elif self.phase=='dwell':
            delta[1]=-self.cap
        elif near:
            delta[1]=-max(.001,min(self.cap,lag+.0015))
        else:
            delta[1]=-max(.002,min(.010,lag+.0035))
        return target+np.clip(local+frame.T@delta-target,-self.rate,self.rate)


def evaluate(w,s,events,steps,scene):
    hits={e['point']:float(e['sim_time_s']) for e in events if e['type']=='score_point'}
    valid=bool(w.armed and ordered(s,hits,w.cut) and hits.get(SIDE,np.inf)<w.cut/50
               and (scene!=6361 or hits.get(FLOOR,np.inf)<hits.get(SIDE,-1))
               and hits.get(NEAR,np.inf)>=w.cut/50)
    retained=bool(valid and w.halt is None and w.lost is None and w.gate.retained()
                  and steps==w.cut+LIVE)
    result=dict(valid=valid,scores=hits,retained_candidate=retained)
    held=individual(w,result,steps)
    event=hits.get(NEAR,np.inf)*50
    verified=bool(NEAR in held and retained and w.clear is not None and w.touch is not None
                  and w.exit is not None and w.cut+25<=event<=w.exit and w.phase=='finished')
    return dict(**result,individual_held=held,near_with_retention=verified,
                credited=[NEAR] if verified else [])


def trial(index):
    from night_start import allowed
    if not __debug__ or not allowed(OUT):
        raise RuntimeError('Outside experiment window')
    from benchmark import run
    from heading_trace import Record
    from confirm_watch import atomic
    assert read(OUT/'plan.json')==plan() and 0<=index<len(plan())
    spec=plan()[index]
    folder,s,prefix,first=fixture(spec)
    dst=OUT/os.environ['SLURM_ARRAY_JOB_ID']/str(index)
    dst.mkdir(parents=True,exist_ok=False)
    w=Near(prefix,first,s['next_grip'],spec['normal_cap_m'])
    model=Record(w)
    limit=w.cut+LIVE
    print('ASSISTED only',spec,limit,flush=True)
    result=run(model,dst/'run',4,limit,rate=50,local_scene_seed=spec['scene'])
    steps=result['steps']
    model.save(dst/'robot.npz',4)
    cmd=np.concatenate(w.cmd)[:steps]
    np.savez(dst/'trace.npz',cmd=cmd)
    atomic(dst/'wrist-evidence.json',json.dumps(w.gate.samples))
    atomic(dst/'entry.json',json.dumps(w.log))
    atomic(dst/'orientation.json',json.dumps(w.attitude))
    atomic(dst/'pressure.json',json.dumps(w.pressure))
    events=[json.loads(line) for line in next(dst.rglob('events.jsonl')).read_text().splitlines()]
    sent=np.array([e['values'] for e in events if e['type']=='action'])
    assert sent.shape==cmd.shape and np.allclose(sent,cmd,rtol=1e-5,atol=1.e-5)
    verify(w,cmd)
    summary=dict(assisted=True,trial=index,**dict(spec,source=str(folder)),steps=steps,limit=limit,
                 next_grip=s['next_grip'],armed=w.armed,fresh_handoff=w.armed,contact=w.touch,
                 retreat=w.exit,cleared_at=w.clear,lost=w.lost,halt=w.halt,reason=w.reason,
                 phase=w.phase,**evaluate(w,s,events,steps,spec['scene']))
    atomic(dst/'summary.json',json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--plan']:
        from confirm_watch import atomic
        OUT.mkdir(parents=True,exist_ok=True)
        if not (OUT/'job.id').exists():
            atomic(OUT/'plan.json',json.dumps(plan(),indent=2))
        assert read(OUT/'plan.json')==plan()
        print(json.dumps(plan(),indent=2))
    elif sys.argv[1:]==['--check']:
        from night_wipe_near_check import check
        check()
    elif not sys.argv[1:]:
        trial(int(os.environ['SLURM_ARRAY_TASK_ID']))
    else:
        raise ValueError('Use --plan, --check or a Slurm array')
