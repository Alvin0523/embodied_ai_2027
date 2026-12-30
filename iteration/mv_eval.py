"""Assisted replay for diagnosis only. No scores or scene configuration reach the controller."""
from mv_pick import pickup,CAMS,cv2,torch,np
from mv_fit import D
from additional_lid import MoreViews
from heading_trace import Record
from benchmark import run
from pathlib import Path
import os,json,hashlib,sys
from confirm_watch import read,atomic,stopped
class Replay:
    def __init__(self,actions,controller):
        self.actions=actions; self.controller=controller
        self.guard=MoreViews()
        self.guard.min_quiet=10;self.guard.min_mean=.76
        self.cmd=[];self.log=[];self.active=False
    def predict(self,obs):
        t=4*len(self.log)
        score,ready=self.guard.update(obs[CAMS[0]])
        if t<len(self.actions):
            self.controller.observe(obs)
            act=self.actions[t:t+4].copy()
            assert (act[:,15]>0).all()
            ready=False
        else:
            if ready and (self.active or self.guard.settled_now()):
                self.active=True
                act=self.controller.predict(obs)[:4].copy()
            else:
                ready=False
                self.controller.observe(obs)
                act=np.repeat(self.cmd[-1][-1:],4,axis=0)
                act[:,16:]=0.
        assert act.shape==(4,20) and np.isfinite(act).all()
        if not ready and (act[:,15]<0).any():assert self.active and self.cmd[-1][-1,15]<0
        self.log.append([t,score,int(ready)])
        self.cmd.append(act)
        return act
def assess(row,path):
    with np.load(path/'trace.npz') as a,np.load(path/'robot.npz') as r:
        cmd=a['cmd'];ready=a['guard'][:,2].astype(bool)
        g=r['g'][:,1];p=r['p'][:,1,:]
    assert len(g)==len(ready) and len(cmd)==4*len(g)
    grasp=cmd[:,15]<0
    closes=np.flatnonzero(grasp&~np.r_[False,grasp[:-1]])
    assert not grasp[:row['cut']].any() and ready[closes//4].all()
    first=int(closes[0]) if len(closes) else None
    permit=int(4*np.flatnonzero(ready)[0]) if ready.any() else None
    t=row['cut']//4
    with np.load(Path(row['source']).parent/'robot.npz') as ref:
        drift=float(np.linalg.norm(ref['p'][t]-r_wrist(path,t),axis=1).max())
    score=row['scores']
    opened=score.get('1b_lid_stable_open',1e6)
    rise=score.get('2_part_lifted_1cm',1e6)
    early=bool(permit is not None and permit/50<opened)
    start_ok=bool(opened<=row['cut']/50<rise and (abs(g[t-2:t+1])<.15).all() and drift<=.03)
    raised=False;hold_tick=None
    if first is not None and first/50<=rise<1e6:
        # Require a commanded closure through the rise, then a sustained loaded,
        # raised right hand. This is a proxy pending camera inspection.
        for c in closes:
            s=int(c//4)
            if c/50>rise:break
            end=int(np.ceil(rise*50/4))
            if end>=len(g) or not grasp[c:4*end+1].all():continue
            closed=np.logical_and.accumulate(grasp.reshape(-1,4).all(1)[s:])
            ok=closed&(g[s:]>.85)&(g[s:]<1.665)&(p[s:,2]-p[s,2]>.08)
            ok[:end-s]=False
            if len(ok)>=8:
                hits=np.flatnonzero(np.convolve(ok.astype(int),np.ones(8,dtype=int),'valid')>=8)
                if len(hits):
                    raised=True;hold_tick=4*(s+int(hits[0])+7);break
    return dict(permit=permit,first_close=first,early=early,valid=start_ok and not early,
                drift_mm=round(1000*drift,3),rise=bool(rise<1e6),hold_tick=hold_tick,
                hold_candidate=bool(start_ok and not early and raised),permitted_ticks=int(ready.sum()*4))
def r_wrist(folder,t):
    with np.load(folder/'robot.npz') as robot:return robot['p'][t]
def trial(i,conditions=D/'conditions.json',folder=D/'replay'):
    torch.set_num_threads(2);cv2.setNumThreads(1)
    if stopped() or any((p/'STOP').exists() for p in (D,D.parent,Path('out/carry'))):return
    spec=read(conditions)[i]
    cut=spec['cut']
    with np.load(spec['source']) as z:prefix=z['cmd'][:cut].copy()
    assert hashlib.sha256(prefix.tobytes()).hexdigest()==spec['prefix_sha256']
    assert cut%4==0 and prefix.shape==(cut,20) and (prefix[:,15]>0).all()
    dest=folder/f"{i:02}-{os.environ['SLURM_JOB_ID']}"
    dest.mkdir()
    policy=Replay(prefix,pickup(spec['mode']))
    capture=Record(policy)
    limit=cut+1080
    res=run(capture,dest/'run',4,limit,rate=50,local_scene_seed=spec['seed'])
    capture.save(dest/'robot.npz',4)
    assert res['steps']==limit
    cmd=np.concatenate(policy.cmd)
    events=list(map(json.loads,next(dest.rglob('events.jsonl')).open()))
    sent=np.array([ev['values'] for ev in events if ev['type']=='action'])
    assert np.array_equal(cmd[:cut],prefix) and np.allclose(sent,cmd,rtol=1e-5,atol=1e-5)
    scores={v['point']:v['sim_time_s'] for v in events if v['type']=='score_point'}
    np.savez(dest/'trace.npz',cmd=cmd,guard=policy.log,aim=policy.controller.log)
    row=dict(spec,trial=i,steps=limit,assisted=True,scores=scores)
    row.update(assess(row,dest))
    print(row,flush=True)
    atomic(dest/'summary.json',json.dumps(row,indent=2,allow_nan=False))
if __name__=='__main__':trial(int(sys.argv[1]))
