"""Estimate the low contact envelope from sustained interior TRAIN windows."""
import json
from pathlib import Path
import numpy as np

def fit():
    z=np.load('/tmp/galbot-hybrid-floor-public-train.npz')
    b=z['base'][:,-1]
    inverse=b[:,:3,:3].transpose(0,2,1)
    local=(inverse@(z['tip'][:,-1]-b[:,:3,3])[...,None])[...,0]
    right=(z['tip'][:,-1,0]-z['ref'][:,0]>.10)&((inverse@z['R'][:,-1])[:,2,0]>.90)
    q=z['q'][:,-1]
    # Right-side, upright, clear of distal joints 5-7 limits.
    free=right&(abs(q[:,62])<.70)&(abs(q[:,64])<1.30)&(abs(q[:,60])<2.60)
    assert len(np.unique(z['id']))==252 and free.sum()>=20
    bounds=np.percentile(local[free],[10,50,90],axis=0)
    data=dict(split='train',episodes=252,side=int(right.sum()),clear=int(free.sum()),
              definition='public 210 mm wrist proxy in measured root frame',
              local_quantiles=bounds.tolist(),
              ids=z['id'][free].tolist(),
              target=[float(bounds[1,0]),float(bounds[2,1])])
    print(data)
    Path('out/recheck/hybrid-sponge/floor-fit.json').write_text(json.dumps(data,indent=2))

if __name__=='__main__':fit()
