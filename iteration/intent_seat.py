"""Offline expert-derived recognition. No permission changes, no physical labels in the model."""
from pathlib import Path
import cv2,json,numpy as np
from phase_seat_probe import extract
from packing_continuity import ContinuousSeat
from seat_check import crop
from finish_pack import compact,image
R=Path('out/recheck')
OUT=R/'intent-seat'
OUT.mkdir(exist_ok=True)
def probe(home):
    rec=json.loads((home/'summary.json').read_text())
    t=rec['release']
    if t is None:return
    path=next(home.rglob('first_person_camera_rgb.mp4'))
    row=dict(source=home.name,summary=str(home/'summary.json'),release_tick=t,cameras=dict(first_person=str(path)),rim_record=False)
    meta,pics=extract(row)
    cam=cv2.VideoCapture(str(path));cam.set(cv2.CAP_PROP_POS_FRAMES,t)
    with np.load(home/'robot.npz') as z:q=z['q'];g=z['g']
    seat=ContinuousSeat(False);n=0;votes=0;consecutive=0;old=None;tracking=0
    opened=0;first_lost=None;last=None;values=[];currentviews=[]
    for i in range(321):
        if not cam.grab():break
        if i%4:continue
        rgb=cam.retrieve()[1][:,:,::-1].copy()
        angle=g[(t+i)//4,1]
        opened=opened+1 if angle<.6 else 0
        img=compact(image(rgb))[26:60,25:62].astype('f')
        delta=float(np.abs(img-old).mean()) if old is not None else 255.
        old=img
        patch=crop(cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA),q[(t+i)//4])
        here=seat.vote(patch,angle,i)
        if seat.lost and first_lost is None:first_lost=i
        if patch is not None:
            tracking+=1
            if i in range(72,101):currentviews.append(patch[0])
        if here and delta<6 and opened>=12:n+=1
        else:n=0
        votes+=int(here)
        consecutive=max(consecutive,n)
        if seat.log and seat.log[-1][0]==i:values.append(seat.log[-1])
    cam.release()
    summary=dict(meta=meta,track=tracking,max_consecutive=consecutive,votes=votes,first_lost=first_lost,tail=values[-1] if values else None,actual=rec['permit'],verified=rec['verified_pack'])
    print('latest pack',summary)
    return summary,pics
def encoded(ims):
    feats=[]
    for a in ims:
        lum=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype('f')
        hi=np.abs(lum-cv2.GaussianBlur(lum,(11,11),2.5))
        # Color, handle orientation, contrast. Retain a little geometry.
        z=np.dstack([lum,hi*3,(lum<100)*180.,a[:,:,0].astype('f')-a[:,:,2]])
        feats.append(cv2.resize(z[20:107,20:107].astype('f'),(14,14),interpolation=cv2.INTER_AREA).ravel())
    return np.array(feats)
def main():
    cv2.setNumThreads(1)
    fresh=probe(R/'frontier-chain'/'93102'/'4')
    with np.load('out/finish/disc-patches.npz') as d:
        x=encoded(d['patch']);tr=~d['dev'];y=d['y'].astype('i')
    data=json.loads((R/'phase-review'/'seat-probe.json').read_text())
    with np.load(R/'phase-review'/'seat-probe-rgb.npz') as z:
        assert list(z['keys'])==[r['source'] for r in data['sources']]
        pics=z['rgb']
    all_rgb=list(pics)+[fresh[1]]
    obs=np.stack([encoded(a[-8:]) for a in all_rgb])
    target=np.array([r['target'] for r in data['sources']])
    out={'6361':fresh[0],'releases':len(target),'train_patch_counts':np.bincount(y[tr]).tolist(),'dev_patch_counts':np.bincount(y[~tr]).tolist(),'runs':[]}
    def count(allow):
        return dict(accepted=int((allow&target).sum()),unsupported=int((allow&~target).sum()))
    ps=[]
    for seed in [219,220]:
        cv2.setRNGSeed(seed)
        tree=cv2.ml.RTrees_create()
        tree.setMaxDepth(8);tree.setMinSampleCount(5)
        tree.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER,250,0.))
        tree.train(x[tr],cv2.ml.ROW_SAMPLE,y[tr])
        def vote(a):return tree.getVotes(a,0)[1:,1]/250.
        pred=vote(x[~tr])
        val=vote(obs.reshape(-1,x.shape[1])).reshape(len(obs),-1)
        ps.append(val)
        out['runs'].append(dict(seed=seed,dev_correct=int(((pred>.5)==y[~tr]).sum()),dev_total=len(pred),latest=float(val[-1].mean())))
    aligned=np.min(ps,0)
    print(out['runs'])
    out['comparison']={}
    for threshold in [.5,.8,.9]:
        mask=(aligned>=threshold).all(1)
        out['comparison'][str(threshold)]=dict(**count(mask[:-1]),latest=bool(mask[-1]))
    print('Approvals on 19 positive and 19 nonconfirming releases',out['comparison'])
    out['note']='Expert patches are labelled by trajectory timing. A weak label can be right about the task and wrong about physical completion. No live permission changes.'
    (OUT/'expert.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
