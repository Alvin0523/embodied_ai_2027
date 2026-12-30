"""Dec 28 assisted replacement trials. Never used by the submitted policy."""
import os
import sys
import json
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from evening_budget import BASE,alive
from intent_replace_install import Install,rot,measured
from frontier_stage_audit import arm, report

OUT=BASE/'install'
GRIPS=BASE.parent/'intent-contact/93398'
LIMIT=1024


def plan():
    return [dict(scene=scene,grip=i,tilt=tilt,spin=.5 if tilt else 1.,
                 release='load_support',steps=LIMIT)
            for tilt in (0.,.5,1.) for i,scene in enumerate((1217,5962))]


def allowed():
    return alive() and not (OUT/'STOP').exists()


def source(spec):
    src=GRIPS/str(spec['grip'])
    r=json.loads((src/'summary.json').read_text())
    assert r['measured_hold'] and r['valid_prefix'] and r['scene']==spec['scene']
    cut=r['close']+160
    with np.load(src/'trace.npz') as z:
        prefix=z['cmd'][:cut].astype('f')
    grip=prefix[:,15]<0
    edges=np.flatnonzero(grip & ~np.r_[False,grip[:-1]])
    assert len(edges)==2 and edges[-1]==r['close'] and grip[edges[-1]:].all()
    assert (prefix[edges[-1]:,14]>0).all() and (prefix[edges[-1]:,16:]==0.).all()
    assert prefix.shape==(cut,20) and np.isfinite(prefix).all()
    return src,prefix,tuple(map(int,edges))


def support(p,tip,previous,d,peak,lag,grip):
    # Descended to the expert release band or one commanded step above it.
    # Pause when the loaded hand has stopped following the requested descent.
    return bool(previous is not None and 1.<grip<1.665
                and np.linalg.norm(d[:2])<=.025 and peak-tip[2]>=p['min_fall']
                and p['min_above']<=-d[2]<=p['max_above']+p['lower_step']
                and np.linalg.norm(tip-previous)<=p['max_step']
                and lag>=2*p['lower_step'])


class Placement(Install):
    def __init__(self,spec,prefix,edges):
        super().__init__(int(spec['tilt']>0),prefix,edges)
        self.turn=Rot.from_rotvec(spec['tilt']*np.asarray(self.p['tilt'])).as_matrix()
        self.p['spin']*=spec['spin']
        self.support_count=0
        self.exit_tick=self.unloaded=self.released_tip=None
        self.clear_count=0
        self.release_reason=None
        self.local_tip=None

    def predict(self,obs):
        if self.t>=len(self.prefix):
            wrist,_,_=measured(obs)
            self.local_tip=wrist[:3,3]-.21*wrist[:3,0]
        return super().predict(obs)

    def record(self,tip,d,grip,lag):
        self.log.append(dict(tick=self.t,stage=self.stage,tip=tip.tolist(),d=d.tolist(),
                             grip=grip,xy=float(np.linalg.norm(d[:2])),lag=float(lag),
                             support_votes=self.support_count,open_votes=self.clear_count))

    def after_release(self,tip,base,grip,lag,out):
        # Keep the hand still until the fingers have actually opened. Then
        # retract vertically at half the expert descent rate, with bounded
        # correction for lateral drift. No credit without a cleared gripper.
        out[15]=1.
        self.clear_count=self.clear_count+1 if abs(grip)<.45 else 0
        if self.clear_count>=6 and self.unloaded is None:
            self.unloaded=self.t
            self.stage='retreat'
        if self.stage=='retreat' and self.clear_count>=6:
            diff=base.T@(self.released_tip-tip)
            step=self.p['lower_step']*.5
            if diff[2]>-.15:
                out[9]+=min(step,max(0.,.18*(.15+diff[2])),max(0.,lag+2*step))
            out[7:9]+=np.clip(.15*diff[:2],-step*.5,step*.5)
            out[7:9]=np.clip(out[7:9],self.released_xy-.025,self.released_xy+.025)
            if -diff[2]>=.08:
                self.exit_tick=self.exit_tick or self.t
            else:
                self.exit_tick=None
        else:
            self.exit_tick=None
        self.record(tip,base.T@(self.old-tip),grip,lag)
        return out

    def move(self,tip,base,grip):
        out=self.cmd[-1][-1].copy()
        out[16:]=0.
        lag=float(self.local_tip[2]-(out[9]-.21*rot(out)[2,0]))
        if self.release is not None:
            return self.after_release(tip,base,grip,lag,out)
        d=base.T@(self.old-tip)
        if (not self.failure and self.stage=='lower' and
            support(self.p,tip,self.prevtip,d,self.peak,lag,grip)):
            self.support_count+=1
            self.prevtip=tip.copy()
            # Stop adding pressure immediately. Require two loaded stationary
            # observations before opening. A slip is always a failed attempt.
            if self.support_count>=2:
                self.release=self.t
                self.released_tip=tip.copy()
                self.released_xy=out[7:9].copy()
                self.release_reason='supported'
                self.stage='open'
                out[15]=1.
            self.record(tip,d,grip,lag)
            return out
        self.support_count=0
        action=super().move(tip,base,grip)
        if self.failure:
            self.record(tip,d,grip,lag)
        elif self.release is not None:
            self.released_xy=out[7:9].copy()
            self.release_reason='nominal'
            self.released_tip=tip.copy()
        else:
            self.log[-1]['lag']=lag
        return action


def run(index):
    from benchmark import run as benchmark_run
    spec=plan()[index]
    assert json.loads((OUT/'plan.json').read_text())[index]==spec
    if not allowed():
        print('Stopped before start')
        return
    src,a,edges=source(spec)
    model=Placement(spec,a,edges)
    dst=OUT/os.environ['SLURM_ARRAY_JOB_ID']/str(index)
    dst.mkdir(parents=True,exist_ok=False)
    if not allowed():
        print('Stopped before simulation')
        return
    arm(dst,model.close)
    result=benchmark_run(model,dst/'run',4,len(a)+spec['steps'],rate=50,local_scene_seed=spec['scene'])
    steps=result['steps']
    physics=report(dst,model.close,steps)
    events=[json.loads(s) for s in next(dst.rglob('events.jsonl')).read_text().splitlines()]
    sent=np.concatenate(model.cmd)
    actual=np.asarray([e['values'] for e in events if e['type']=='action'])
    assert np.allclose(sent,actual,atol=1e-5,rtol=1e-5) and np.array_equal(sent[:len(a)],a)
    packed=any(e['type']=='score_point' and e['point']=='3_part_in_box_stable'
               and e['sim_time_s']<model.close/50 for e in events)
    lift=physics['new_lift_at']
    valid=bool(packed and lift and model.close<lift<=len(a) and model.held>=6
               and sum(x['visual_class']=='replacement' for x in model.visual)>=2)
    clear=bool(model.exit_tick and model.clear_count>=6 and steps-model.exit_tick>=51
               and model.log[-1]['tip'][2]-model.released_tip[2]>=.08)
    place=bool(valid and clear and model.release and model.unloaded and not model.failure
               and physics['settled_after_lift'])
    tag=dict(assisted=True,pre_wipe=True,diagnostic_only=True,source=str(src),scene=spec['scene'],
             index=index,spec=spec,cut=len(a),meter_start=model.close,steps=steps,
             visual=model.visual,valid_prefix=valid,hold_count=model.held,failure=model.failure,
             arrival=model.arrival,release=model.release,release_reason=model.release_reason,
             unloaded=model.unloaded,exit_tick=model.exit_tick,hand_clear=clear,
             physical_placement=place,physics=physics,
             note='Assisted pre-wipe diagnostic. No task points inferred.')
    np.savez_compressed(dst/'trace.npz',cmd=sent)
    (dst/'control.json').write_text(json.dumps(model.log,allow_nan=False))
    (dst/'summary.json').write_text(json.dumps(tag,indent=2,allow_nan=False)+'\n')
    print(tag,flush=True)


if __name__=='__main__':
    assert sys.argv[1]=='install'
    run(int(os.environ['SLURM_ARRAY_TASK_ID']))
