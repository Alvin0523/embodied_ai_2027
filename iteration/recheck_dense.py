"""CoTracker3 on contiguous RGB. Weak-label agreement only. Use first qualifying run."""
from recheck_track import *
from landing_points import handle
from landing_frames import small
from ground_data import record,CAMS,av,cv2
def test(k):
    ep=(441,481)[k];r=record(ep);assert r['split']=='dev'
    path=next((Path(r['path'])/'videos'/('observation.images.'+CAMS[1])).rglob('*.mp4'))
    imgs=[];q=[];cv2.setNumThreads(1)
    with av.open(str(path)) as video:
        for i,f in enumerate(video.decode(video=0)):
            a=f.to_ndarray(format='rgb24')
            imgs.append(cv2.resize(a,(320,240),interpolation=cv2.INTER_AREA))
            q.append(handle(small(a)))
            if i>=380:break
    q=np.array(q)
    start=next(i for i in range(90,len(q)-25) if q[i,3] and q[i+1:i+25,3].sum()>=10)
    idx=np.flatnonzero(q[start+1:start+25,3])+1
    labels=q[start:start+25,:2]*[320,240]
    v=torch.tensor(np.stack(imgs[start:start+25])).permute(0,3,1,2)[None].float()
    model=CoTrackerPredictor(checkpoint=str(R/'assets/scaled_offline.pth'),offline=True).eval()
    query=torch.tensor([[[0,*labels[0]]]],dtype=torch.float32)
    with torch.inference_mode():tracks,vis=model(v,queries=query)
    pred=tracks[0,idx,0].numpy()
    err=np.linalg.norm(pred-labels[idx],axis=1)/2
    fixed=np.linalg.norm(labels[0]-labels[idx],axis=1)/2
    assert np.isfinite(err).all()
    res=dict(trial=k,episode=ep,start=start,frames=len(labels),detected_after_seed=len(idx),visible=int(vis[0,idx,0].sum()),tracker_median_px=float(np.median(err)),fixed_median_px=float(np.median(fixed)),units='160x120 camera px, detector reference')
    print(res);atomic(R/'results'/f'dense-{k}.json',json.dumps(res,indent=2))
if __name__=='__main__':test(int(sys.argv[1]))
