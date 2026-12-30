"""Two CoTracker3 offline trials. Compare with repeated weak visual labels, not task credit."""
from pathlib import Path
import sys,json,torch,numpy as np
R=Path('out/recheck')
sys.path.insert(0,str((R/'assets/co-tracker').resolve()))
from cotracker.predictor import CoTrackerPredictor
from confirm_watch import atomic
def run(k):
    ep=(441,481)[k]
    d=torch.load('out/landing/combined.pt',weights_only=True,map_location='cpu',mmap=True)
    sel=(d['episode']==ep)&d['dev']
    ix=d['ix'][sel].numpy()
    q=d['points'][sel,6:10].numpy()
    valid=np.flatnonzero(q[:,3]>.5)
    assert len(valid)>3
    start=valid[0];valid=valid[valid<=start+15]
    assert len(valid)>2
    labels=q[valid,:2]*[160,120]
    with np.load(f'out/landing/cache/{ep:03d}.npz') as z:
        assert z['dev']
        j=np.searchsorted(z['ix'],ix[start:valid[-1]+1])
        assert np.array_equal(z['ix'][j],ix[start:valid[-1]+1])
        images=z['images'][j,1]
    v=torch.from_numpy(images.copy())[None,:,None].repeat(1,1,3,1,1).float()
    model=CoTrackerPredictor(checkpoint=str(R/'assets/scaled_offline.pth'),offline=True).eval()
    query=torch.tensor([[[0,*labels[0]]]],dtype=torch.float32)
    with torch.inference_mode():tracks,vis=model(v,queries=query)
    ids=valid[1:]-start
    pred=tracks[0,ids,0].numpy()
    error=np.linalg.norm(pred-labels[1:],axis=1)
    persistence=np.linalg.norm(labels[0]-labels[1:],axis=1)
    assert np.isfinite(error).all()
    record=dict(trial=k,episode=ep,frames=len(images),detected_after_seed=len(ids),visible=int(vis[0,ids,0].sum()),tracker_median_px=float(np.median(error)),fixed_median_px=float(np.median(persistence)),times=ix[valid].tolist(),weak_labels=labels.tolist(),prediction=pred.tolist())
    print(record,flush=True)
    atomic(R/'results'/f'cotracker-{k}.json',json.dumps(record,indent=2))
if __name__=='__main__':run(int(sys.argv[1]))
