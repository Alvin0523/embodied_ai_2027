"""Causal RGB-only closure screen, with no score or pose as a model input.

Use frontier_late_cache.py first. The fixed appearance, registration, and
aperture checks take 14 past observations. Labels are for reporting only.
"""
import json

import cv2
import numpy as np
import torch

from frontier_late_cache import O, R, read
from recheck_lid import Closed

cv2.setNumThreads(1)
torch.set_num_threads(1)


def gap(frame):
    """Exclude a near-black horizontal gap inside the expected lid workspace.

    Native screen is 256 by 192. A visible dark opening is a veto. Absence of
    a dark opening is insufficient evidence on an occluded or off-axis lid.
    """
    h,w=frame.shape
    band=frame[h//4:5*h//8,w//5:4*w//5]
    dark=(band<16).astype('uint8')
    # Remove isolated compression and handle edges.
    dark=cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((2,3),'uint8'))
    _,_,stats,_=cv2.connectedComponentsWithStats(dark,8)
    return any(width>=w*.08 and width>=2*height and area>=w*.20
               for _,_,width,height,area in stats[1:])


def registered(gray, full):
    """Register each frame to the first using only peripheral background points."""
    initial=full[0]
    mask=np.full(initial.shape,255,'uint8')
    mask[40:147,43:213]=0
    origin=cv2.goodFeaturesToTrack(initial,128,.015,5,mask=mask)
    aligned=[gray[0]]
    used=0
    for frame,small in zip(full[1:],gray[1:]):
        result=small
        if origin is not None and len(origin)>=8:
            pts,status,_=cv2.calcOpticalFlowPyrLK(initial,frame,origin,None,
                                                winSize=(11,11),maxLevel=2)
            good=status.ravel()!=0
            if np.sum(good)>=8:
                mat,inliers=cv2.estimateAffinePartial2D(origin[good],pts[good],
                                                         ransacReprojThreshold=2.)
                if mat is not None and inliers.sum()>=max(8,.6*good.sum()):
                    # Convert 256x192 pixel centers into 64x48 pixel centers.
                    mat[:,2]=(mat[:,2]+1.5*(mat[:,:2].sum(axis=1)-1))/4
                    result=cv2.warpAffine(small,mat,(64,48),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
                    used+=1
        aligned.append(result)
    return np.stack(aligned),used


def motion(seq):
    region=seq[:,5:36,9:55].astype('f')/255
    return float(np.abs(region-region[:1]).mean((1,2)).max())


def checks(seq,full):
    aligned,used=registered(seq,full)
    vetoes=[gap(frame) for frame in full]
    return dict(raw_delta=motion(seq),registered_delta=motion(aligned),
                registered_frames=used, gap_frames=sum(vetoes),
                first_gap_index=vetoes.index(True) if any(vetoes) else None)


def main():
    with np.load(O/'windows.npz') as z:
        groups,keys,gray,full=[z[k] for k in ('groups','keys','gray','full')]
    assert gray.shape[1:]==(14,48,64) and full.shape[1:]==(14,192,256)
    cv2.setRNGSeed(411)
    tests=[checks(s,f) for s,f in zip(gray,full)]
    details=[]
    for k in (0,1):
        model=Closed()
        state=torch.load(R/f'models/closure-{k}.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(state['net'])
        model.eval()
        with torch.inference_mode():
            q=model(torch.from_numpy(gray).flatten(0,1)).sigmoid().view(-1,14).numpy()
        for group,key,confidence,metrics in zip(groups,keys,q,tests):
            stable=bool(np.min(confidence)>=.9)
            registered_ok=metrics['registered_delta']<.025
            gap_free=metrics['gap_frames']==0
            details.append(dict(model=k,group=group,window=key,
                                latest=bool(confidence[-1]>=.9),continuous=stable,
                                raw=stable and metrics['raw_delta']<.025,
                                registered=stable and registered_ok,
                                gap_free=stable and gap_free,
                                both=stable and registered_ok and gap_free,**metrics))
    results=[]
    for k in (0,1):
        prev=read(R/f'results/stable-{k}.json')
        for name in ('demo_end','opening','extra_opening'):
            rows=[r for r in details if r['model']==k and r['group']==name]
            counts={m:sum(r[m] for r in rows) for m in
                    ('latest','continuous','raw','registered','gap_free','both')}
            counts.update(n=len(rows),model=k,group=name)
            if name!='extra_opening':
                ref=prev['opening' if name=='opening' else 'endpoint']
                assert [counts[a] for a in ('n','latest','continuous','raw')]==[
                    ref[a] for a in ('n','latest','continuous','with_motion_veto')]
            print(counts)
            results.append(counts)
    report=dict(note="Counts are windows called closed. Demo ends are weak positives. "
                "Openings are negatives just after lift, not actual end-of-task rebounds. "
                "Two frozen model fits use identical videos. No threshold selection. "
                "Absence of a visible gap does not establish closure.",counts=results,details=details)
    (O/'closure.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
