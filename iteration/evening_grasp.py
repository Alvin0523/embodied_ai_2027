"""Matched assisted handoff. Replay up to a known missed approach, then use public observations."""
import json,os
import numpy as np
from evening_budget import BASE,alive
from confirm_watch import atomic,read
from heading_trace import Record
from additional_lid import MoreViews
from mv_pick import pickup,CAMS
from intent_recenter import Recenter
D=BASE/'grasp'
ORIGIN=BASE.parent/'intent-goal/93270/1'
CUT=1976
def prefix():
    r=read(ORIGIN/'summary.json')
    assert r['scene']==1217 and r['stable']<r['permission']/50<CUT/50 and not r['premature']
    with np.load(ORIGIN/'trace.npz') as a:
        cmd=a['cmd'][:CUT].copy()
        assert cmd.shape==(CUT,20) and (cmd[:,15]>0).all() and a['guard'][CUT//4,2]
    return cmd
class Branch:
    def __init__(self,adjust):
        self.cmd=prefix();self.t=0
        self.guard=MoreViews();self.guard.min_quiet=10;self.guard.min_mean=.76
        self.base=pickup('direct')
        self.wrist=Recenter(self.base) if adjust else self.base
        self.log=[];self.issued=[];self.close=None
    def predict(self,obs):
        t=self.t;self.t+=4
        _,ready=self.guard.update(obs[CAMS[0]])
        if t<CUT:
            if t>=CUT-20:
                if ready and t>=CUT-12:self.wrist.predict(obs)
                else:self.wrist.observe(obs)
            out=self.cmd[t:t+4]
        elif ready:
            out=self.wrist.predict(obs)[:4].copy()
            if out[0,15]<0 and self.close is None:self.close=t
        else:
            self.wrist.observe(obs)
            out=np.tile(self.issued[-1][-1],(4,1))
            out[:,16:]=0.
        if t>=CUT:
            assert np.isfinite(out).all()
            if not ready and self.issued[-1][-1,15]>0:assert (out[:,15]>0).all()
            self.log.append([t,bool(ready),int(out[0,15]<0)])
        self.issued.append(out.copy())
        return out
def run_one(i):
    from benchmark import run
    assert alive() and not (D/'STOP').exists()
    spec=read(D/'plan.json')[i]
    home=D/os.environ['SLURM_ARRAY_JOB_ID']/str(i)
    home.mkdir(parents=True)
    p=Branch(spec['adjust']);rec=Record(p)
    result=run(rec,home/'run',4,CUT+720,rate=50,local_scene_seed=spec['scene'])
    rec.save(home/'robot.npz',4)
    issued=np.concatenate(p.issued)
    entries=[json.loads(l) for l in next(home.rglob('events.jsonl')).open()]
    sent=np.asarray([e['values'] for e in entries if e['type']=='action'])
    assert np.allclose(issued,sent,atol=1e-5) and np.array_equal(issued[:CUT],p.cmd)
    hits={e['point']:e['sim_time_s'] for e in entries if e['type']=='score_point'}
    stable=hits.get('1b_lid_stable_open');lift=hits.get('2_part_lifted_1cm')
    valid=bool(stable is not None and stable<=CUT/50 and p.log[0][1])
    verified=bool(valid and p.close and lift and p.close/50<lift)
    events=getattr(p.wrist,'events',[])
    np.savez_compressed(home/'trace.npz',cmd=issued,guard=np.asarray(p.log))
    atomic(home/'interventions.json',json.dumps(events))
    row=dict(**spec,assisted=True,cut=CUT,valid=valid,close=p.close,verified_lift=verified,
             adjustments=len(events),events=hits,steps=result['steps'])
    atomic(home/'summary.json',json.dumps(row,indent=2))
    print(row,flush=True)
if __name__=='__main__':run_one(int(os.environ['SLURM_ARRAY_TASK_ID']))
