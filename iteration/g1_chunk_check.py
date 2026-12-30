"""Quantify chunk noise on recorded held-out policy outputs, never in the live policy.

Uses only the policy's own future predictions for offline re-expression. The hold
baseline compares the last recorded command to the expert and is never deployed.
"""
from pathlib import Path
import json, sys
import numpy as np
from g1_dev_metrics import wrist,geo,body

def summaries(name):
    root=Path('out/recheck/g1-dev')
    base=root/'scores'/name
    d=np.load(base/'predictions.npz')
    y=np.load(root/'eval-only/diagnostic/action.npy')[d['rows']]
    z=np.load(root/'eval-only/diagnostic/prior.npy')[d['rows']]
    rows=json.loads((root/'eval-only/diagnostic/windows.json').read_text())
    valid=np.array([rows[i]['tick']>0 for i in d['rows']])
    ep=np.array([rows[i]['episode'] for i in d['rows']])
    a=d['command'].astype(np.float64)
    true_pos,true_rot=wrist(y.astype(np.float64))
    first4=slice(None,4)
    def means(x):
        return round(float(np.mean([np.mean(x[(ep==e)&valid]) for e in np.unique(ep)])),3)
    def run(out):
        pred,r=wrist(out)
        return dict(r_mm=means(1000*np.linalg.norm(pred[:,first4,1]-true_pos[:,first4,1],axis=-1)),
                    l_mm=means(1000*np.linalg.norm(pred[:,first4,0]-true_pos[:,first4,0],axis=-1)),
                    r_deg=means(geo(r[:,first4,1],true_rot[:,first4,1])),
                    base_mm_s=means(1000*np.linalg.norm((body(out)-body(y))[:,first4,:2],axis=-1)),
                    right_grip=means((out[:,first4,15]<0)!=(y[:,first4,15]<0)))
    prior=np.repeat(z[:,None,:],16,axis=1).astype(np.float64)
    prior[~valid]=a[~valid]
    result={'raw':run(a),'previous_target_only_diagnostic':run(prior)}
    flips={}
    for i in (3,10):
        q=a[:,:,i:i+4]
        flips[i]=means((q[:,1:]*q[:,:-1]).sum(-1)<0)
    # Compute a constant or least-squares linear trend over the predicted horizon.
    # Raw quaternion axes are aligned per chunk before the projection.
    for n in (4,8,16):
        for deg in (0,1):
            X=np.stack([np.arange(16)**i for i in range(deg+1)],axis=1)
            p=a[:,:n].copy()
            for k in (3,10):
                q=p[:,:,k:k+4]
                q*=np.where((q*q[:,:1]).sum(-1,keepdims=True)<0,-1,1)
            out=(X@np.linalg.pinv(X[:n]))@p
            out[:,:,14:16]=a[:,:,14:16]
            result[f'fit{n}_order{deg}']=run(out)
    report={'name':name,'split':'dev','windows':int(valid.sum()),'episodes':int(len(np.unique(ep))),
            'quaternion_raw_flip_fraction':flips,'metrics':result}
    out=root/'chunk-diagnostics';out.mkdir(exist_ok=True)
    (out/f'{name}.json').write_text(json.dumps(report,indent=2))
    print(name,flips,'R mm, L mm, R deg, body mm/s, grip error')
    for k,row in result.items():print(k,*row.values())
if __name__=='__main__':
    for name in sys.argv[1:]:summaries(name)
