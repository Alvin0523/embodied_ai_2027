"""Learn the body-frame reach envelope for high pad transfers on TRAIN.
Give one vote per episode. Do not fit parameters on the 20 development resets.
"""
from pathlib import Path
import json
import numpy as np
from feedback_pad_fit import X,L,C
D=Path('out/recheck/field')
def main():
    assert len(L)==800
    q=X[:,11:13]-X[:,20:22]
    u=X[:,22:24]
    wrist=np.einsum('ni,ni->n',q,u)
    tip=X[:,11:14]-.21*X[:,14:17]
    gap=np.linalg.norm(tip[:,:2]-C,axis=1)
    sel=(X[:,1]>1.03)&(X[:,1]<1.28)&(u[:,1]>.87)&(X[:,0]>75)&(gap>.28)&(gap<.64)&(tip[:,2]>1.28)
    ids=np.searchsorted(L[:,4],np.flatnonzero(sel),side='right')-1
    assert ids.min()>=0
    v=wrist[sel]
    votes=np.array([np.median(v[ids==i]) for i in np.unique(ids)])
    assert len(votes)>=600 and np.isfinite(votes).all()
    quantiles=[10,20,35,50]
    extent=np.percentile(votes,quantiles)
    report=dict(kind='train',episodes=len(votes),frames=len(ids),quantiles=quantiles,forward=extent.tolist())
    path=D/'pad-carry-reach-v1.json'
    if path.exists():assert json.loads(path.read_text())==report
    else:path.write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':main()
