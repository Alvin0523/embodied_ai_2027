"""Isolate the effect of the previous wrist target error in the existing adapter.
Both runs per checkpoint use native autonomous control with unfiltered proposed actions.
"""
from joint_eval import Joint,run
from joint_model import Path,os,np,sys,json,atomic,torch
from approach_jump import summarize
R=Path('out/approach-study')
class Tracking(Joint):
    hide=False
    @torch.inference_mode()
    def action(self,d):
        if self.hide:
            assert d['ctx'].shape==(1,24)
            ctx=d['ctx'].clone()
            ctx[:,-6:]=0.
            d=dict(d,ctx=ctx)
        return super().action(d)
def main(k):
    if any((Path(r)/'STOP').exists() for r in [R,'out/joint-pilot','out/transfer']):return
    assert 0<=k<8
    model=k//2
    path=Path('out/transfer/models')/str(model)
    step=json.loads((path/'ready.json').read_text())['step']
    m=Tracking(0,step,checkpoint_dir=path)
    m.check()
    m.hide=bool(k%2)
    dest=R/'tracking'/f"{k}-{os.environ['SLURM_JOB_ID']}"
    dest.mkdir()
    res=run(m,dest/'run',4,1700,rate=50)
    cmd=np.concatenate([v[0] for v in m.trace])
    assert len(cmd)==res['steps']==1700
    np.savez(dest/'trace.npz',cmd=cmd,pose=np.stack([v[2] for v in m.trace]))
    e=next(dest.rglob('episode_000000/events.jsonl'))
    hits={x['point']:x['sim_time_s'] for x in map(json.loads,e.open()) if x.get('type')=='score_point'}
    close=cmd[:,15]<0
    info=dict(model=model,k=k,hide=m.hide,steps=len(cmd),first_close=int(np.flatnonzero(close)[0]) if close.any() else None,early_closed=int(close[:350].sum()),scores=hits,issued=summarize(cmd[:60]))
    atomic(dest/'summary.json',info)
    print(info,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
