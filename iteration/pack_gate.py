"""Calibrate the release region from training demonstrations. The network supplies all motions."""
import torch,numpy as np
from pathlib import Path
class Release:
    def __init__(self):
        d=torch.load(Path('out/carry/data.pt'),weights_only=True,mmap=True,map_location='cpu')
        mask=(d['remaining']==4)&~d['dev']
        assert int(mask.sum())==d['episode'][mask].unique().numel()==802
        z=torch.cat([d['arm'][mask,3:6],d['body'][mask,:2]],1).numpy()
        self.lo,self.hi=np.percentile(z,[5,95],axis=0)
        self.log=[];self.ready=0;self.lost=0;self.dropped=False
        self.peak=None
    def update(self,angle,wrist,entry):
        t,prob,x,y,yaw,vx,vy,w,*target=entry
        self.lost=self.lost+1 if angle>1.665 or angle<.85 else 0
        if self.lost>=3:self.dropped=True
        self.peak=max(wrist[2],self.peak or wrist[2])
        observed=np.r_[wrist,x,y]
        near=bool(np.all(observed>=self.lo)&np.all(observed<=self.hi))
        stable=bool(np.linalg.norm([vx,vy,w])<.06 and self.peak-wrist[2]>.12)
        valid=not self.dropped and self.lost==0 and near and stable
        # Require repeated support from the learned release head and plausible hand loading.
        self.ready=self.ready+1 if valid and prob>.10 else 0
        self.log.append([t,angle,*observed,prob,int(near),int(stable),self.ready,int(self.dropped)])
        return self.ready>=3 or (valid and prob>.50 and self.ready>=2)
