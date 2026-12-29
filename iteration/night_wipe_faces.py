"""Assisted three-face continuation after a retained floor and X+ withdrawal.

Policy inputs are public dual-arm poses, joints, gripper and wrist images. A
single pressure attempt per face is allowed. Between attempts the pad must
travel back inside, unload, and remain visible under load. Event data is
read only after the rollout by the evaluator.
"""
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
import numpy as np
from scipy.spatial.transform import Rotation

from frontier_wipe import GripGate,ordered
from night_wipe import read
from night_wipe import plan as earlier, fixture as original
from night_wipe_shift import observed,bounded,drive
from night_wipe_roll import individual

OUT=Path('out/recheck/night-faces')
FIT='3f46ed415355a7a04a0f605e2a664717da23b7e193892e4ab0b7b2e14c6690c4'
NORMAL=dict(x_pos=np.array([1.,0.]),x_neg=np.array([-1.,0.]),
            y_pos=np.array([0.,1.]),y_neg=np.array([0.,-1.]))
ORDERS=[['x_neg','y_pos','y_neg'],['y_neg','x_neg','y_pos']]
SPEED=.095
PRESS=.0032
LIVE=3300


SOURCE='night-shift/94411/0'
CUT=2860
DIGEST='bbba65ece80e5fe246fc364d9006cdcbec743069d698b0463f54bfb481d201a1'


def plan():
    return [dict(source=SOURCE,cut=CUT,prefix_sha256=DIGEST,scene=6361,order=names,
                 fit_sha256=FIT,normal_cap_m=PRESS,base_speed_m_s=SPEED) for names in ORDERS]


def fixture():
    folder=OUT.parent/SOURCE
    r=read(folder/'summary.json')
    assert r['scene']==6361 and r['assisted'] and r['valid'] and r['fresh_handoff']
    assert r['wall_with_retention'] and r['retained_candidate'] and r['floor_with_retention']
    assert r['phase']=='finished' and r['lost'] is None and r['halt'] is None
    assert next(x[0] for x in read(folder/'entry.json') if x[1]=='finished')+24==CUT
    assert r['scores']['4b_wipe_floor']<r['scores']['4b_wipe_wall_x_pos']<CUT/50
    assert not any('4b_wipe_wall_'+k in r['scores'] for k in ORDERS[0])
    _,_,s,early,first=original(earlier()[r['pair']])
    assert ordered(s,r['scores'],CUT)
    with np.load(folder/'trace.npz') as z:
        prefix=z['cmd'][:CUT].astype('f')
    assert prefix.shape==(CUT,20) and sha256(prefix.tobytes()).hexdigest()==DIGEST
    assert np.array_equal(prefix[:len(early)],early) and (prefix[s['next_grip']:,15]<0).all()
    assert (prefix[CUT-24:,16:]==0).all()
    return folder,s,prefix,first


class Faces:
    def __init__(self,prefix,first,close,order):
        assert order in ORDERS and len(set(order))==3
        fit=OUT/'fit.json'
        assert sha256(fit.read_bytes()).hexdigest()==FIT
        self.fit=read(fit)['summary']
        self.order=list(order)
        self.prefix=prefix
        self.cut=len(prefix)
        self.first=first
        self.gate=GripGate(close)
        self.cmd=[]
        self.log=[]
        self.history=[]
        self.faces=[]
        self.phase='replay'
        self.halt=self.lost=self.reason=self.lift=self.finished=None
        self.missing=self.good=0
        self.armed=False
        self.v=np.zeros(2)
        self.max_body=0.
        self.rate=float(np.load('out/recheck/floor.npz')['rate'])

    def stop(self,t,reason):
        if self.halt is None:
            self.halt,self.reason=t,reason
        self.phase='stopped'
        self.v[:]=0.

    def begin(self,t,p,sample):
        # Measured low pose, raised pad and X+ retraction. No score timing.
        history=np.asarray(self.history)
        peak=int(np.argmax(history[:,3]))
        low=peak+int(np.argmin(history[peak:,3]))
        self.floor=float(history[low,3])
        side=history[low:][history[low:,3]>self.floor+.060]
        high=float(side[:,1].max()) if len(side) else float(p[0])
        self.prior_retreat=float(high-p[0])
        self.prior_lift=float(p[2]-self.floor)
        expert_height=np.median([self.fit[n]['local'][1][2] for n in self.order])+self.root[2]
        self.height=float(np.clip(expert_height,p[2],p[2]+.032))
        self.base0=self.root.copy()
        self.frame0=self.frame.copy()
        self.left0=self.left.copy()
        self.load=sample['angle']
        self.last=p.copy()
        prior=self.gate.samples
        supported=lambda a:len(a)>=6 and all(x['fresh'] and x['aligned'] and .85<x['angle']<1.665 for x in a)
        self.armed=bool(self.gate.retained() and .06<p[2]-self.floor<.15
                        and history[peak,3]-self.floor>.24 and supported(prior[low:low+6])
                        and supported(prior[-6:]) and
                        .18<p[0]-self.origin[0]<.30 and abs(p[1]-self.origin[1])<.20
                        and .025<self.prior_retreat<.130 and self.left[2]>p[2]+.20)
        if not self.armed:
            self.stop(t,'unverified prior withdrawal')
            return
        self.phase='clear_x'
        self.stage=t
        self.inner=self.origin[:2]+np.array([.155,-.18])
        print('Assisted X+ handoff',self.prior_retreat,'height',self.prior_lift,flush=True)

    def start(self,t,p):
        if len(self.faces)==len(self.order):
            self.phase='raise'
            self.stage=self.lift=t
            self.good=0
            self.inner=p[:2].copy()
            return
        name=self.order[len(self.faces)]
        assert all(f['face']!=name for f in self.faces)
        self.normal=NORMAL[name]
        self.tangent=np.abs(self.normal[::-1])
        fit=self.fit[name]
        # Stay away from corners. Approach from the work region where the
        # training trajectories ran with a loaded right gripper.
        # Route around the center pedestal. Cross the box on the same
        # interior side as the previous exit, without cutting the center.
        sign=1 if name=='y_neg' and p[0]>self.origin[0] else -1
        offset=sign*max(.175,min(.19,fit['tangent'][2]))
        self.center=self.origin[:2]+offset*self.tangent
        self.entry=self.center+.155*self.normal
        goal=self.center+np.clip(fit['depth'][2],.30,.33)*self.normal
        arm=np.asarray(fit['local'][1])[:2]
        b=goal-self.frame[:2,:2]@arm
        # Keep the mobile base on the approach side of the chamber.
        b=np.clip(b,self.base0[:2]+[-.54,-.18],self.base0[:2]+[.12,.17])
        b[1]=min(b[1],self.origin[1]-.365)
        self.base_target=b
        self.path=b-self.root[:2]
        self.align_base=self.root[:2].copy()
        self.align_tip=p[:2].copy()
        self.faces.append(dict(face=name,start=t,approach=None,contact=None,retreat=None,
                               clear=None,reason=None,root_delta=self.path.tolist(),
                               target_tip=self.entry.tolist()))
        self.stage=t
        self.phase='align'
        self.good=0
        print('Face',name,'public adjustment',self.path,'tip target',self.entry,flush=True)

    def withdraw(self,t,p,reason):
        self.phase='retreat'
        self.stage=t
        self.good=0
        self.back=p[:2].copy()
        distance=float(self.normal@(self.back-self.origin[:2]))
        self.inner=self.back-max(.088,distance-.192)*self.normal
        self.faces[-1].update(retreat=t,reason=reason,depth=distance)

    def align(self,t,p,local,target):
        d=self.base_target-self.root[:2]
        residual=np.linalg.norm(d)
        length=np.linalg.norm(self.path)
        if t-self.stage>600:
            self.stop(t,'base alignment timeout')
            return target
        # Estimate how far the robot actually moved. Both hands supply an
        # independent estimate of the same base. The wrist and body travel
        # together to avoid stretching across the chamber without support.
        frac=1. if residual<.015 else np.clip((self.root[:2]-self.align_base)@self.path/max(length**2,.0001),0.,1.)
        track=self.entry-self.align_tip
        target_xy=self.align_tip+frac*track
        # Optional learned transverse clearance on a verified loaded traverse.
        # Both the target and its spatial derivative must use the same path.
        if hasattr(self,'bypass'):
            target_xy,track=self.bypass(target_xy,track,frac)
        error=target_xy-p[:2]
        speed=np.zeros(2)
        if residual>.010:
            speed=bounded(1.6*d,SPEED)*np.clip((.055-np.linalg.norm(error))/.032,0.,1.)
        self.v=(self.frame.T@np.r_[speed,0.])[:2]
        slope=float(speed@self.path/max(length**2,.0001))
        wanted=.18*error+track*max(0.,slope)*.08
        delta=self.frame.T@np.r_[wanted,.16*(self.height-p[2])]
        delta[:2]-=.08*self.v
        settled=(residual<.014 and not self.v.any() and self.body_step<.002
                 and np.linalg.norm(p[:2]-self.entry)<.013 and abs(p[2]-self.height)<.016)
        self.good=self.good+1 if settled else 0
        if self.good>=5:
            self.stage=t
            self.phase='approach'
            self.faces[-1]['approach']=t
            self.still=0
            self.side_load=self.gate.samples[-1]['angle']
            return target
        return target+np.clip(delta,-self.rate,self.rate)

    def advance(self,t,p,local,target,sample):
        self.v[:]=0.
        self.body_step=float(np.linalg.norm(self.root-self.last_body))
        self.last_body=self.root.copy()
        self.max_body=max(self.max_body,float(np.linalg.norm(self.root-self.base0)))
        lag=self.frame@(target-local)
        moved=p-self.last
        self.last=p.copy()
        fresh=bool(sample['fresh'] and sample['aligned'] and .85<sample['angle']<1.665)
        self.missing=0 if fresh else self.missing+1
        load=abs(sample['angle']-self.load)
        if sample['state']=='lost' and self.lost is None:
            self.lost=t
        if self.lost is not None or load>.065 or self.missing>=4:
            self.stop(t,'grip')
        elif not np.isfinite(np.r_[p,local,self.frame.ravel(),self.root,load]).all() or self.disagree>.008:
            self.stop(t,'pose disagreement')
        elif self.phase not in ('raise','finished') and np.linalg.norm(p[:2]-self.origin[:2])<.135:
            self.stop(t,'pedestal clearance')
        elif (np.linalg.norm(self.frame-self.frame0)>.20 or self.max_body>.60
              or self.root[1]>self.origin[1]-.34):
            self.stop(t,'base bound')
        elif (np.linalg.norm(self.left-p)<.255 or self.left[2]<self.left0[2]-.080
              or not (.155<local[0]<.805 and -.56<local[1]<.245)):
            self.stop(t,'arm clearance')
        elif np.linalg.norm(lag)>.095 or (self.phase not in ('raise','finished') and abs(p[2]-self.height)>.043):
            self.stop(t,'drift')
        elif self.phase=='align' and load>.022:
            self.stop(t,'load during alignment')
        if self.halt is not None or not fresh or not self.gate.retained() or self.phase=='finished':
            return target
        if self.phase=='align':
            return self.align(t,p,local,target)
        goal=self.height
        change=np.zeros(2)
        if self.phase in ('clear_x','retreat'):
            old=self.phase
            gap=self.inner-p[:2]
            clean=(np.linalg.norm(gap)<.011 and np.linalg.norm(lag[:2])<.006
                   and (old=='clear_x' or (self.back-p[:2])@self.normal>.070))
            self.good=self.good+1 if clean else 0
            if self.good>=6:
                if old=='retreat':
                    f=self.faces[-1]
                    f['clear']=t
                    f['retreat_distance']=float((self.back-p[:2])@self.normal)
                    if f['reason']!='dwell':
                        # Pressure withdrawal still happens immediately. Only
                        # a fully cleared grip can be assessed for re-entry.
                        retry=getattr(self,'retry_cleared',None)
                        if (f['reason']=='pressure limit' and retry is not None
                                and retry(t,p,lag,sample)):
                            return target
                        self.stop(t,f['reason'])
                        return target
                self.start(t,p)
                return target
            grace=(getattr(self,'finish_streak',False) and old=='clear_x'
                   and self.good>1 and t-self.stage<=280)
            if old=='clear_x' and hasattr(self,'check_clearance'):
                moving=self.check_clearance(self,t,float(np.linalg.norm(gap)),lag,sample)
                grace=grace or moving
            if t-self.stage>260 and not grace:
                self.stop(t,'incomplete withdrawal')
                return target
            change=bounded(gap,.012)
        elif self.phase=='raise':
            goal=max(self.height+.26,self.origin[2]+.225)
            change=bounded(self.inner-p[:2],.008)
            self.good=self.good+1 if p[2]>=goal-.017 and np.linalg.norm(self.inner-p[:2])<.030 else 0
            if self.good>=13:
                self.phase='finished'
                self.finished=t
                return target
            if t-self.stage>getattr(self,'raise_timeout',424):
                self.stop(t,'final lift incomplete')
                return target
        elif self.phase in ('approach','contact'):
            f=self.faces[-1]
            n=self.normal
            distance=float((p[:2]-self.origin[:2])@n)
            normal=float(lag[:2]@n)
            motion=float(moved[:2]@n)
            tangent=float((self.center-p[:2])@self.tangent)
            shift=abs(sample['angle']-self.side_load)
            if abs(tangent)>.038:
                self.withdraw(t,p,'lateral drift')
            elif self.phase=='approach':
                near=distance>.218
                self.still=self.still+1 if normal>.002 and motion<.00065 else 0
                if near and (self.still>=2 or (normal>.002 and shift>.0013)):
                    self.phase='contact'
                    f['contact']=t
                elif (distance>.36 or self.still>=3 or t-self.stage>=520 or shift>.01):
                    self.withdraw(t,p,'unconfirmed contact')
            if self.phase=='contact':
                if t-f['contact']>=getattr(self,'hold_ticks',32):
                    self.withdraw(t,p,'dwell')
                elif shift>.005 or normal>.009:
                    self.withdraw(t,p,'pressure limit')
            if self.phase=='retreat':
                change=-n*.009
            else:
                if self.phase=='contact':
                    amount=PRESS
                elif distance>.218:
                    amount=max(.001,min(PRESS,normal+.00165))
                else:
                    amount=max(.002,min(.010,normal+.0035))
                change=n*amount+self.tangent*np.clip(tangent,-.004,.004)
        dz=np.clip(goal-p[2],-.008,.015 if self.phase=='raise' else .008)
        desired=local+self.frame.T@np.r_[change,dz]
        return target+np.clip(desired-target,-self.rate,self.rate)

    def predict(self,obs):
        t=4*len(self.cmd)
        self.gate.observe(t,obs)
        if t==self.first or self.gate.close<=t<self.cut:
            tip=obs['eef_pos'][1]-.21*Rotation.from_quat(obs['eef_quat'][1]).as_matrix()[:,0]
            if t==self.first:
                self.origin=tip
            else:
                self.history.append([t,*tip])
        if t<self.cut:
            out=self.prefix[t:t+4].copy()
        else:
            b,r,tips=observed(obs['eef_pos'][None],obs['eef_quat'][None],obs['joint_pos'][None])
            self.root=b[0].mean(0)
            self.frame=r[0,1]
            self.disagree=max(float(np.linalg.norm(b[0,1]-b[0,0])),float(np.linalg.norm(r[0,1]-r[0,0])))
            self.left,p=tips[0]
            local=self.frame.T@(obs['eef_pos'][1]-self.root)
            sample=self.gate.samples[-1]
            if t==self.cut:
                self.last_body=self.root.copy()
                self.begin(t,p,sample)
            out=np.tile(self.cmd[-1][-1],(4,1))
            target=out[0,7:10].copy()
            lag=self.frame@(target-local)
            out[:,7:10]=self.advance(t,p,local,target,sample)
            out[:,16:]=drive(self.v)
            if self.v.any():
                assert self.phase=='align' and self.halt is None and self.gate.retained()
            self.log.append(dict(tick=t,phase=self.phase,face=self.faces[-1]['face'] if self.faces else 'x_pos',
                point=p.tolist(),base=self.root.tolist(),local=local.tolist(),lag=lag.tolist(),
                speed=self.v.tolist(),finger=sample['angle'],aligned=sample['aligned'],state=sample['state']))
        assert np.isfinite(out).all() and out.shape==(4,20)
        self.cmd.append(out.copy())
        return out


def verify(w,cmd):
    assert np.array_equal(cmd[:w.cut],w.prefix) and np.isfinite(cmd).all()
    assert (cmd[w.cut:,15]<0).all() and (cmd[w.cut:,:7]==cmd[w.cut-1,:7]).all()
    assert (cmd[w.cut:,10:16]==cmd[w.cut-1,10:16]).all()
    assert np.max(np.abs(np.diff(cmd[w.cut-1:,7:10],axis=0)))<=w.rate+1.e-6
    for row in w.log:
        t=row['tick']
        speed=np.asarray(row['speed'])
        assert np.linalg.norm(speed)<=SPEED+1.e-6
        assert np.allclose(cmd[t:t+4,16:],drive(speed),atol=1.e-6,rtol=0)
        if speed.any():
            assert row['phase']=='align' and row['aligned'] and row['state']=='held'
    assert len(set(f['face'] for f in w.faces))==len(w.faces)
    for a,b in zip(w.faces,w.faces[1:]):
        assert a['clear'] is not None and b['start']>=a['clear']
        assert a['retreat_distance']>.070 and a['reason']=='dwell'
    if w.halt is not None:
        assert (cmd[w.halt:,7:14]==cmd[w.halt-1,7:14]).all() and (cmd[w.halt:,16:]==0).all()


def evaluate(w,s,events,steps):
    hits={e['point']:float(e['sim_time_s']) for e in events if e['type']=='score_point'}
    floor=hits.get('4b_wipe_floor',np.inf)
    side=hits.get('4b_wipe_wall_x_pos',np.inf)
    valid=bool(w.armed and ordered(s,hits,w.cut) and hits['4a_sponge_picked_up']<floor<side<w.cut/50
               and all(hits.get('4b_wipe_wall_'+k,np.inf)>=w.cut/50 for k in ORDERS[0]))
    result=dict(valid=valid,scores=hits)
    held=individual(w,result,steps)
    samples={r['tick']:r for r in w.gate.samples}
    def supported(a,b):
        block=[samples.get(t) for t in range(a,b+1,4)]
        return bool(block and all(r and r['fresh'] and r['aligned'] and .85<r['angle']<1.665 for r in block))
    prior=bool(valid and all(supported(round(value*50)//4*4-24,round(value*50)//4*4+24)
                             for value in (floor,side)))
    credited=[]
    for f in w.faces:
        name='4b_wipe_wall_'+f['face']
        event=hits.get(name,np.inf)*50
        if (prior and name in held and f['clear'] is not None and f['contact'] is not None
            and f['approach']+25<=event<=f['retreat']+4 and f['reason']=='dwell'
            and f['retreat_distance']>.070 and supported(f['contact'],f['clear'])):
            credited.append(name)
    retained=bool(prior and w.halt is None and w.lost is None and w.gate.retained()
                  and steps==w.cut+LIVE and supported(steps-52,steps-4))
    withdrawn=bool(retained and w.finished is not None and w.phase=='finished' and
                  supported(w.lift,steps-4) and all(r['point'][2]>w.height+.22 for r in w.log[-13:]))
    return dict(**result,verified_prior=prior,individual_held=held,credited=credited,
                retained_candidate=retained,full_withdrawal=withdrawn,
                all_walls_with_retention=withdrawn and len(credited)==3)


def trial(i):
    from night_start import allowed
    if not __debug__ or not allowed(OUT):
        raise RuntimeError('Outside experiment window')
    from benchmark import run
    from heading_trace import Record
    from confirm_watch import atomic
    assert read(OUT/'plan.json')==plan() and 0<=i<len(plan())
    folder,s,prefix,first=fixture()
    spec=plan()[i]
    dst=OUT/os.environ['SLURM_ARRAY_JOB_ID']/str(i)
    dst.mkdir(parents=True,exist_ok=False)
    w=Faces(prefix,first,s['next_grip'],spec['order'])
    model=Record(w)
    limit=w.cut+LIVE
    print('ASSISTED only',spec,limit,flush=True)
    result=run(model,dst/'run',4,limit,rate=50,local_scene_seed=spec['scene'])
    steps=result['steps']
    model.save(dst/'robot.npz',4)
    cmd=np.concatenate(w.cmd)[:steps]
    np.savez(dst/'trace.npz',cmd=cmd)
    atomic(dst/'wrist-evidence.json',json.dumps(w.gate.samples))
    atomic(dst/'feedback.json',json.dumps(w.log))
    events=[json.loads(line) for line in next(dst.rglob('events.jsonl')).read_text().splitlines()]
    sent=np.array([e['values'] for e in events if e['type']=='action'])
    assert sent.shape==cmd.shape and np.allclose(sent,cmd,rtol=1e-5,atol=1e-5)
    verify(w,cmd)
    summary=dict(assisted=True,trial=i,**dict(spec,source=str(folder)),steps=steps,limit=limit,
                 next_grip=s['next_grip'],armed=w.armed,fresh_handoff=w.armed,faces=w.faces,
                 prior_horizontal_clearance=w.prior_retreat,prior_floor_height=w.floor,prior_lift=w.prior_lift,
                 max_body_travel=w.max_body,lift=w.lift,finished=w.finished,phase=w.phase,
                 halt=w.halt,lost=w.lost,reason=w.reason,**evaluate(w,s,events,steps))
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
        from night_wipe_faces_check import check
        check()
    elif not sys.argv[1:]:
        trial(int(os.environ['SLURM_ARRAY_TASK_ID']))
    else:
        raise ValueError('Use --plan, --check or a Slurm array')
