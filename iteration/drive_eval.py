"""Matched training-objective comparison. Autonomous rollouts only."""
from joint_eval import Joint
from joint_model import cfg,J,atomic,torch,os,sys,json,np,Path
from joint_motion import row
from benchmark import run
from temporal_blend import blend
from collections import deque

D=Path('out/joint-drive')
class Measured:
    def __init__(self,policy,smooth):
        self.policy=policy
        self.smooth=smooth
        self.history=deque(maxlen=4)
        self.actions=[]
    def predict(self,obs):
        a=self.policy.predict(obs)
        self.history.append(a)
        out=blend(self.history,4,.7) if self.smooth else a
        self.actions.append(out[:4].copy())
        return out
def evaluate(k,stage):
    if stage=='test':
        i=k%4;step=1000 if k<4 else 3000
        smooth=False
    else:
        spec=json.loads((D/(stage+'.json')).read_text())[k]
        i,step,smooth=spec['i'],spec['step'],spec['smooth']
    mode,seed=cfg(i)
    meta=json.loads((D/'models'/f'{i}-{step}.json').read_text())
    old=json.loads((J/'models'/f'{i}-{step}.json').read_text())
    assert meta['objective']=='drive' and meta['draw_hash']==old['draw_hash']
    model=Joint(i,step,output=D)
    model.check()
    agent=Measured(model,smooth)
    path=D/'results'/f"{stage}-{k}-{os.environ['SLURM_JOB_ID']}"
    path.mkdir()
    limit=45000 if stage=='full' else 1700
    res=run(agent,path/'run',4,limit,rate=50)
    a=np.concatenate(agent.actions)[:res['steps']]
    assert len(a)==res['steps'] and np.isfinite(a).all()
    cmd,raw,pose=map(np.array,zip(*model.trace))
    cmd=cmd.reshape(-1,20)[:len(a)];raw=raw.reshape(-1,6)[:len(a)]
    limited=int((np.abs(cmd[:,[0,1,2,7,8,9]]-raw)>1e-5).any(1).sum())
    np.savez(path/'trace.npz',cmd=a,unblended=cmd,raw=raw,poses=pose)
    hits={e['point']:e['sim_time_s'] for e in map(json.loads,next(path.rglob('episode_000000/events.jsonl')).open()) if e.get('type')=='score_point'}
    stats=row(a) if len(a)>=550 else {}
    out=dict(stage=stage,k=k,i=i,mode=mode,seed=seed,step=step,smooth=smooth,score=res['score'],complete=res['complete'],sim_steps=len(a),limited=limited,close_ticks=int((a[:,15]<0).sum()),scores=hits,metrics=stats)
    atomic(path/'summary.json',out)
    print(out,flush=True)
if __name__=='__main__':evaluate(int(sys.argv[1]),sys.argv[2])
