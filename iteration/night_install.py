"""Paired, pre-wipe replacement diagnostic. All actions use public sensor history.

The independent local evaluator is read only after the episode exits. The
controller never receives scene IDs, private geometry, task events or scores.
"""
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
import numpy as np
from evening_install import Placement,source,rot,support,measured
from intent_replace_install import sensor,clamped
from frontier_stage_audit import arm,report
from night_start import allowed

ROOT=Path('out/recheck/night-install')
DIGEST=('e55c143dc47f0eba3a0988a964035c4712284aa0939276f97465a74c2e62b29d',
        'a3311566c81a55028e36c0f5dfd09433b7c1894ce7f44273feef0235543c7a90')
# 93712 successful maximum vertical lag was 74 mm. Stop before the >500 mm
# re-raise failure. Keep a separate tip-to-command and Cartesian wrist bound.
LAG_LIMIT=.10
# Include one bounded command increment. Archived 93712 requested 103.55 mm.
COMMAND_LIMIT=.115
WRIST_LIMIT=.125
MAX_CORRECTION=.0125


def plan():
    return [dict(scene=scene,grip=i,tilt=tilt,spin=.5 if tilt else 1.,
                 reference=reference,steps=1024,prefix_sha256=DIGEST[i])
           for tilt in (0.,.5) for i,scene in enumerate((1217,5962))
           for reference in ('first','loaded')]


def fixture(spec):
    assert spec in plan()
    src,prefix,edges=source(spec)
    assert sha256(prefix.tobytes()).hexdigest()==spec['prefix_sha256']
    return src,prefix,edges


class Corrected(Placement):
    def __init__(self,prefix,edges,tilt,spin,reference):
        super().__init__(dict(tilt=tilt,spin=spin),prefix,edges)
        assert reference in ('first','loaded')
        self.reference=reference
        self.contacts=[]
        self.proposed=None
        self.shift=np.zeros(3)
        self.hold_evidence=[]

    def capture(self,obs):
        super().capture(obs)
        # The first close can precede finger loading by several seconds.
        # Use only the first three consecutive readings during loaded contact
        # at pickup level. Never update the reference after the item rises.
        if self.first<=self.t<self.close and self.proposed is None:
            tip,_,grip=sensor(obs)
            if (self.prefix[self.t,15]<0 and 1.<grip<1.665
                and abs(tip[2]-self.old[2])<.025 and np.linalg.norm(tip[:2]-self.old[:2])<.05):
                self.contacts.append(dict(tick=self.t,tip=tip.tolist(),grip=grip))
            else:
                self.contacts.clear()
            if len(self.contacts)==3:
                offset=np.median([x['tip'] for x in self.contacts],axis=0)-self.old
                offset[2]=0.
                self.proposed=clamped(offset,MAX_CORRECTION)
                if self.reference=='loaded':
                    self.shift=self.proposed.copy()
                    self.old+=self.shift
        if self.close<=self.t<len(self.prefix):
            tip,_,g=sensor(obs)
            self.hold_evidence.append(dict(tick=self.t,angle=g,rise=float(tip[2]-self.start[2])))

    def predict(self,obs):
        if self.t>=len(self.prefix):
            self.hand=measured(obs)[0]
            if self.proposed is None:
                self.failure='no consecutive loaded reference'
        return super().predict(obs)

    def errors(self,a):
        lag=float(self.local_tip[2]-(a[9]-.21*rot(a)[2,0]))
        wrist_error=float(np.linalg.norm(self.hand[:3,3]-a[7:10]))
        return lag,wrist_error

    def move(self,tip,base,grip):
        prev=self.cmd[-1][-1]
        lag,error=self.errors(prev)
        # If contact or IK failure causes a large lateral miss, do not send
        # a blind re-raise. The arm holds its grip, relieves lag and stops.
        if not self.failure and self.release is None and not (1.<grip<1.665):
            self.failure='lost measured load'
        if not self.failure and (abs(lag)>LAG_LIMIT or error>WRIST_LIMIT):
            self.failure='measured tracking limit'
        if not self.failure and self.stage=='lower' and np.linalg.norm((self.old-tip)[:2])>.10:
            self.failure='lost lateral alignment'
        release_before=self.release
        if not self.failure:
            action=super().move(tip,base,grip)
            next_lag,next_error=self.errors(action)
            if self.release and self.release_reason!='supported':
                self.failure='nominal height without seated load'
            elif abs(next_lag)>COMMAND_LIMIT or next_error>WRIST_LIMIT:
                self.failure='requested tracking limit'
            if self.failure:
                # The inherited step logs its candidate before the bounds check.
                if self.log and self.log[-1]['tick']==self.t:
                    self.log.pop()
                self.release=release_before
                if self.release is None:
                    self.release_reason=None
        if self.failure:
            action=prev.copy()
            action[16:]=0.
            action[7:10]+=clamped(self.hand[:3,3]-action[7:10],self.p['lower_step'])
            self.stage='stop'
            self.record(tip,base.T@(self.old-tip),grip,lag)
        assert len(self.log)==1+(self.t-len(self.prefix))//4
        self.log[-1].update(tracking=error,lag=lag,command_lag=self.errors(action)[0])
        return action


def evidence(model,src,dst,steps):
    close=model.close
    cut=len(model.prefix)
    physics=report(dst,close,steps)
    sample={q[0]:q for q in (json.loads(x) for x in (dst/'measurements.jsonl').read_text().splitlines())}
    sent=np.concatenate(model.cmd)
    events=[json.loads(line) for line in next(dst.rglob('events.jsonl')).read_text().splitlines()]
    applied=np.asarray([e['values'] for e in events if e['type']=='action'])
    assert len(sent)==steps and np.array_equal(sent[:cut],model.prefix)
    assert np.allclose(applied,sent,rtol=1e-5,atol=1e-5)
    pack=any(e['type']=='score_point' and e['point']=='3_part_in_box_stable'
             and e['sim_time_s']<close/50 for e in events)
    lifted=physics['new_lift_at']
    grip_ok=all(1.<v['grip']<1.665 for v in model.log[:6])
    valid=bool(pack and lifted and close<lifted<cut and model.held>=6 and grip_ok
              and all(sample[t][5]>.08 for t in range(cut-23,cut+25))
              and sum(v['visual_class']=='replacement' for v in model.visual)>=2)
    release=model.release
    seated=clear=False
    if release is not None:
        j=(release-cut)//4
        contact=model.log[j-1:j+1]
        seated=bool(model.release_reason=='supported' and len(contact)==2
                    and all(1.<r['grip']<1.665 and r['support_votes']>=1 for r in contact)
                    and all(sample[t][5]>.01 for t in range(cut,release+1))
                    and (sent[close:release,15]<0).all() and (sent[release:,15]>0).all())
        clear=bool(model.unloaded and model.exit_tick and release<model.unloaded<model.exit_tick<=steps-51
            and all(abs(r['grip'])<.45 and r['tip'][2]-model.released_tip[2]>=.08
                    for r in model.log if r['tick']>=model.exit_tick))
    physically_settled=bool(physics['settled_after_lift'] and
                           all(sample[t][7] and sample[t][6]<=.05 for t in range(steps-50,steps+1)))
    ok=bool(valid and seated and clear and physically_settled and not model.failure)
    return dict(source=str(src),cut=cut,steps=steps,meter_start=close,valid_prefix=valid,
        load_at_support=seated,release=release,release_reason=model.release_reason,
        release_distance_mm=None if release is None else round(sample[release][6]*1000,2),
        exit_tick=model.exit_tick,unloaded=model.unloaded,hand_clear=clear,
        visual=model.visual,hold_count=model.held,hold_evidence=model.hold_evidence,
        measured_contacts=model.contacts,shift_m=model.shift.tolist(),
        max_lag_mm=round(max(abs(r['lag']) for r in model.log)*1000,2),
        max_wrist_error_mm=round(max(r['tracking'] for r in model.log)*1000,2),
        arrival=model.arrival,failure=model.failure,physics=physics,
        physical_placement=ok,assisted=True,pre_wipe=True,diagnostic_only=True,
        note='Assisted pre-wipe placement, no independent competition points.')


def run(index):
    from benchmark import run as benchmark_run
    assert __debug__ and allowed(ROOT) and 0<=index<len(plan())
    spec=plan()[index]
    assert json.loads((ROOT/'plan.json').read_text())==plan()
    src,a,edges=fixture(spec)
    m=Corrected(a,edges,spec['tilt'],spec['spin'],spec['reference'])
    dst=ROOT/os.environ['SLURM_ARRAY_JOB_ID']/str(index)
    dst.mkdir(parents=True,exist_ok=False)
    assert allowed(ROOT)
    arm(dst,m.close)
    result=benchmark_run(m,dst/'run',4,len(a)+spec['steps'],rate=50,local_scene_seed=spec['scene'])
    info=dict(index=index,spec=spec,scene=spec['scene'],**evidence(m,src,dst,result['steps']))
    np.savez_compressed(dst/'trace.npz',cmd=np.concatenate(m.cmd))
    (dst/'control.json').write_text(json.dumps(m.log,allow_nan=False))
    (dst/'summary.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print(info,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        from night_install_check import check
        check()
    else:
        assert not sys.argv[1:]
        run(int(os.environ['SLURM_ARRAY_TASK_ID']))
