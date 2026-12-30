"""Audit the motion estimate offline. Fit only repeated starts. Do not alter any policy."""
from grip_validation import folder
from confirm_watch import O,atomic,done
import numpy as np
import json,sys

def examples(r):
    a=np.load(folder(r)/'trace.npz')['cmd'][:200].astype(float)
    v=a[:,16:]@np.array([[1,-1,-1],[1,1,1],[1,1,-1],[1,-1,1]])/4
    yaw=np.r_[0,np.cumsum(v[:,2])/50]
    c,s=np.cos(yaw[:-1]),np.sin(yaw[:-1])
    xy=np.stack([v[:,0]*c-v[:,1]*s,v[:,1]*c+v[:,0]*s],1)
    # Integrated commands, absolute travel by channel, and recent velocity for lag.
    u=np.column_stack([xy,v[:,2]])
    f=np.cumsum(np.column_stack([u,np.abs(v)]),axis=0)/50
    for t in (20,40,60,80,100,120,160,200):
        x,y,turn,cmd=r['heading']['steps'][str(t)][:4]
        assert abs(cmd-np.rad2deg(yaw[t]))<.004
        yield t,np.r_[f[t-1],u[t-4:t].mean(0)],np.array([x,y,np.deg2rad(turn)])-f[t-1,:3]

def run(last=9):
    stages=['guarded']+['guarded'+str(i) for i in range(2,last+1)]
    train=[];check=[]
    for j,stage in enumerate(stages):
        batch=done(stage)
        assert len(batch)==8
        for k,r in sorted(batch.items()):
            seed=r.get('scene_seed',42)
            assert (j<6)==(seed==42)
            for t,f,err in examples(r):
                (train if j<6 else check).append((stage,seed,k,t,f,err))
    x=np.stack([r[-2] for r in train]);y=np.stack([r[-1] for r in train])
    coef=np.linalg.solve(x.T@x+.01*np.eye(x.shape[1]),x.T@y)
    results={}
    for t in (80,120,160,200):
        rows=[r for r in check if r[3]==t]
        raw=np.stack([r[-1] for r in rows])
        residual=raw-np.stack([r[-2] for r in rows])@coef
        def stats(a):
            return dict(median_mm=round(float(np.median(np.linalg.norm(a[:,:2],axis=1))*1000),2),median_abs_deg=round(float(np.median(np.rad2deg(abs(a[:,2])))),3))
        results[t]=dict(n=len(rows),raw=stats(raw),corrected=stats(residual),improved_xy=int(sum(np.linalg.norm(residual[:,:2],axis=1)<np.linalg.norm(raw[:,:2],axis=1))))
        print(t,results[t])
    report=dict(note='Offline linear calibration from past commands. Fitted to the first four seconds of 48 resets on seed 42. Evaluation uses distinct seeds from paired previews. Estimates motion relative to reset, not where the box is. No policy was run with this correction.',fit_rows=len(train),eval_seeds=sorted(set(r[1] for r in check)),weights=coef.tolist(),metrics=results)
    atomic(O/'GalBot-motion-calibration.json',json.dumps(report,indent=2))
if __name__=='__main__':run(int(sys.argv[1]))
