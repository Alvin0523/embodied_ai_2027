"""Autonomous diagnostic. Intervene on wrist target position only, with no demo replay."""
from pathlib import Path
import json,numpy as np,os,sys
from collections import deque
from approach_jump import summarize
R=Path('out/approach-study')
unchanged=[3,4,5,6,10,11,12,13,14,15,16,17,18,19]
class Smooth:
    def __init__(self,model,method):
        self.m=model
        self.method=method
        self.history=deque(maxlen=4)
        self.commands=[]
        q=json.loads((R/'jumps.json').read_text())
        assert q['training']==802
        self.caps={0:q['left_p99_mm']/1000,7:q['demo_p99_mm']/1000}
    def predict(self,obs):
        a=self.m.predict(obs)
        self.history.append(a.copy())
        v=a.copy()
        if self.method=='overlap':
            blocks=np.stack([b[i*4:i*4+4] for i,b in enumerate(reversed(self.history))])
            mean=np.average(blocks,axis=0,weights=np.exp(-.7*np.arange(len(blocks))))
            for j in self.caps:v[:4,j:j+3]=mean[:,j:j+3]
        else:
            assert self.method=='limit'
            for j,bound in self.caps.items():
                prev=self.commands[-1][-1,j:j+3] if self.commands else v[0,j:j+3]
                for t in range(4):
                    delta=a[t,j:j+3]-prev
                    prev=prev+delta*min(1.,bound/max(1.e-9,float(np.linalg.norm(delta))))
                    v[t,j:j+3]=prev
        assert np.array_equal(v[:4,unchanged],a[:4,unchanged]) and np.isfinite(v).all()
        self.commands.append(v[:4].copy())
        return v
def main(k):
    from joint_eval import Joint,run
    from joint_model import atomic
    if any((Path(r)/'STOP').exists() for r in [R,'out/joint-pilot','out/transfer']):return
    assert 0<=k<8
    method=['limit','overlap'][k//4]
    model=k%4
    path=Path('out/transfer/models')/str(model)
    step=json.loads((path/'ready.json').read_text())['step']
    m=Joint(0,step,checkpoint_dir=path)
    m.check()
    f=Smooth(m,method)
    dest=R/'continuity'/f"{k}-{os.environ['SLURM_JOB_ID']}"
    dest.mkdir()
    res=run(f,dest/'run',4,1700,rate=50)
    cmd=np.concatenate(f.commands)
    raw=np.concatenate([v[0] for v in m.trace])
    assert len(cmd)==res['steps']==1700 and np.array_equal(raw[:,unchanged],cmd[:,unchanged])
    np.savez(dest/'trace.npz',cmd=cmd,unfiltered=raw)
    e=next(dest.rglob('episode_000000/events.jsonl'))
    hits={x['point']:x['sim_time_s'] for x in map(json.loads,e.open()) if x.get('type')=='score_point'}
    closed=cmd[:,15]<0
    info=dict(method=method,model=model,k=k,steps=len(cmd),first_close=int(np.flatnonzero(closed)[0]) if closed.any() else None,
        early_closed=int(closed[:350].sum()),scores=hits,issued=summarize(cmd[:60]),proposed=summarize(raw[:60]))
    atomic(dest/'summary.json',info)
    print(info,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
