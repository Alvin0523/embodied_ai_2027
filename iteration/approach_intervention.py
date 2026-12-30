"""Controlled diagnostic on the selected opener. Replayed commands never count as autonomous."""
from joint_eval import Joint,run
from joint_model import Path,os,np,sys,load,record,json,atomic
from joint_motion import row
R=Path('out/approach-study')
class Intervention:
    def __init__(self,policy,mode,actions):
        self.policy=policy
        self.mode=mode
        self.actions=actions
        self.buffer=[]
    def predict(self,obs):
        out=self.policy.predict(obs).copy()
        t=4*len(self.buffer)
        if t<148 and self.mode!='reset':
            if self.mode=='base':
                out[:4,16:]=self.actions[t:t+4,16:]
            elif self.mode=='both':
                out[:4]=self.actions[t:t+4]
        self.buffer.append(out[:4].copy())
        return out
def main(k):
    assert 0<=k<8
    if (R/'STOP').exists():return
    mode='reset' if k>=6 else ['base','both'][k%2]
    episode=None if k>=6 else [1,68,377][k//2]
    a=None
    if episode is not None:
        assert record(episode)['split']=='train'
        _,a,_=load(episode)
    m=Joint(0,3000,output=Path('out/joint-drive'))
    m.check()
    policy=Intervention(m,mode,a)
    dest=R/'results'/f"{k}-{os.environ['SLURM_JOB_ID']}"
    dest.mkdir()
    res=run(policy,dest/'run',4,1700,rate=50)
    executed=np.concatenate(policy.buffer)[:res['steps']]
    proposed=np.concatenate([v[0] for v in m.trace])[:len(executed)]
    assert len(executed)==1700 and np.array_equal(proposed[148:],executed[148:])
    if mode=='reset':assert np.array_equal(proposed,executed)
    if mode=='base':assert np.array_equal(proposed[:,:16],executed[:,:16])
    if mode!='reset':assert np.array_equal(executed[:148,16:],a[:148,16:])
    np.savez(dest/'trace.npz',executed=executed,proposed=proposed)
    events=next(dest.rglob('episode_000000/events.jsonl'))
    hits={e['point']:e['sim_time_s'] for e in map(json.loads,events.open()) if e.get('type')=='score_point'}
    valid=(mode=='reset') or hits.get('1a_lid_lifted_1cm',1e6)>148/50
    stable=hits.get('1b_lid_stable_open')
    start=round(stable*50) if stable is not None else len(executed)
    close=executed[:,15]<0
    edges=np.flatnonzero(np.diff(np.r_[False,close,False])).reshape(-1,2)
    after=any(s>=start and e-s>=30 for s,e in edges)
    info=dict(k=k,mode=mode,episode=episode,valid=valid,prefix=(0 if mode=='reset' else 148),scores=hits,steps=res['steps'],complete=res['complete'],close_after_open=bool(after),metrics=row(executed))
    atomic(dest/'summary.json',info);print(info,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
