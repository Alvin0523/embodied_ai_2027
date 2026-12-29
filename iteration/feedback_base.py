"""Online approach alignment in the distribution of expert approaches.

The learned policy still drives, including its normal entry to lifting. No
trajectory, scene key or task clock. Only the four virtual wheels are edited.
"""
import json
from pathlib import Path
import numpy as np
from hybrid_dock import measure,wrap
D=Path('out/recheck/dock/feedback-targets.json')
V=np.array([[1.,-1.,-1.],[1.,1.,1.],[1.,1.,-1.],[1.,-1.,1.]])

def fit():
    z=np.load('out/recheck/claude-evidence/mobility-train.npz')
    assert str(z['sha'])=='a586806325e21eb47759b8e3e5ffba767d8868d691dd13b2b8e1a311a1a72299'
    assert len(np.unique(z['episode']))==802
    a=z['measure'][:,:,-4:]
    pose=np.concatenate([a[...,:2],np.arctan2(a[...,3:4],a[...,2:3])],-1)
    # Ordinal row 8 is the last approach before a sustained lid rise.
    stats=dict(n=len(pose),split='train',index=str(z['sha']),
        initial=np.median(pose[:,0],axis=0).tolist(),
        approach=np.median(pose[:,3],axis=0).tolist(),
        contact=np.median(pose[:,8],axis=0).tolist(),
        width=(np.percentile(pose[:,8],75,axis=0)-np.percentile(pose[:,8],25,axis=0)).tolist())
    D.write_text(json.dumps(stats,indent=2))
    print(stats)
    return stats

class Rail:
    def __init__(self,inner,mode):
        assert mode in ('course','line','approach')
        spec=json.loads(D.read_text())
        assert spec['split']=='train' and spec['n']==802
        self.goal=np.array(spec['contact'])
        self.via=np.array(spec['approach'])
        self.begin=np.array(spec['initial'])
        self.inner=inner
        self.mode=mode
        self.log=[]
        self.done=False
        self.last=None

    def __getattr__(self,k):
        return getattr(self.inner,k)

    def change(self,pose,body):
        c,s=np.cos(pose[2]),np.sin(pose[2])
        R=np.array([[c,-s],[s,c]])
        w=R@body[:2]
        gap=pose[0]-self.goal[0]
        # Progress inferred from measured lateral travel, not command integrals.
        u=np.clip((self.via[0]-pose[0])/(self.via[0]-self.goal[0]),0.,1.)
        heading=(1.-u)*self.begin[2]+u*self.goal[2]
        err=wrap(heading-pose[2])
        wz=np.clip(5.*err,-.52,.52) if abs(err)>.008 else 0.
        if self.mode!='course':
            # Do not force a straight-line shortcut through furniture. Only
            # brake lateral overshoot and refine the end of a learned drive.
            if gap<.34:
                v=np.clip(-5.2*gap,-1.45,.32) if abs(gap)>.006 else 0.
                if gap<.115:w[0]=v
                else:w[0]=max(v,w[0])
            if self.mode=='approach' and pose[0]<self.begin[0]-.10:
                y=(1-u)*self.via[1]+u*self.goal[1]
                delta=y-pose[1]
                # When the learned network starts to advance from the working
                # area, hand forward motion back without resisting the lift.
                advancing=gap<.095 and w[1]>.07 and pose[1]>=self.goal[1]-.04
                if not advancing:
                    v=np.clip(4.0*delta,-.72,.72) if abs(delta)>.010 else 0.
                    w[1]+=np.clip(v-w[1],-.45,.45)
        return np.r_[R.T@w,wz]

    def step(self,policy,obs):
        import torch
        out=self.inner.step(policy,obs)
        if self.done or policy.authorized or policy.transfer is not None:
            self.done=True
            return out
        try:pose=measure(obs)
        except (ValueError,FloatingPointError):return out
        if np.linalg.norm(pose[:2]-self.goal[:2])>1.7 or abs(wrap(pose[2]-self.goal[2]))>.5:return out
        body=out[0,16:]@V/4.
        new=self.change(pose,body)
        self.log.append([len(policy.cmd)-1,*pose,*body,*new])
        assert np.isfinite(new).all() and np.max(abs(new))<3.
        out=out.copy()
        out[:4,16:]=(V@new).astype(out.dtype)
        policy.cmd[-1]=torch.from_numpy(out[:4].copy())
        policy.trace[-1]=(out[:4].copy(),None,policy.trace[-1][2])
        return out

if __name__=='__main__':fit()
