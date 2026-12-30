"""Require sustained appearance and an independent motion veto over >1 second."""
from recheck_lid import *
from confirm_watch import S,read
from ground_data import record,CAMS
def frames(p,start,fps,stride):
    times=[start+j*stride for j in range(14)]
    im=[]
    with av.open(str(p)) as movie:
        stream=movie.streams.video[0];stream.thread_count=1
        movie.seek(int(times[0]/(fps*stream.time_base)),stream=stream,backward=True)
        for f in movie.decode(video=0):
            i=round(float(f.pts*stream.time_base)*fps)
            if i in times:
                crop=cv2.resize(f.to_ndarray(format='rgb24'),(96,96),interpolation=cv2.INTER_AREA)
                im.append(cv2.resize(cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY),(64,48),interpolation=cv2.INTER_AREA))
            if i>=times[-1]:break
    assert len(im)==len(times)
    return np.stack(im)
def main(k):
    cv2.setNumThreads(1);net=Closed();net.load_state_dict(torch.load(R/'models'/f'closure-{k}.pt',map_location='cpu',weights_only=True)['net']);net.eval()
    prev=read(R/'results'/f'closure-{k}.json')
    def check(ims):
        x=torch.from_numpy(np.stack(ims))
        with torch.inference_mode():q=net(x.flatten(0,1)).sigmoid().view(-1,14)
        # 14 views at 4-tick intervals over 1.04 s, or 3-frame intervals at 30 Hz over 1.3 s.
        # Fixed motion threshold is deliberately conservative, including camera movement.
        r=x[:,:,5:36,9:55].float()/255.
        delta=(r-r[:,:1]).abs().mean((2,3)).amax(1)
        stable=delta<.025;seen=(q>=.90).all(1)
        return dict(n=len(x),latest=int((q[:,-1]>=.90).sum()),continuous=int(seen.sum()),with_motion_veto=int((seen&stable).sum()),motion=delta.tolist())
    l=[]
    for r in read(R/'results'/f'boundary-{k}.json')['details']:
        p=S/f"guardedC{r['batch']}"/r['trial']
        t=read(p/'summary.json')['scores']['1a_lid_lifted_1cm']
        l.append(frames(next(p.rglob('first_person_camera_rgb.mp4')),round(50*t)+1,50,4))
    h=[]
    for ep in prev['ids']:
        d=record(ep);assert d['split']=='dev'
        p=next((Path(d['path'])/'videos'/('observation.images.'+CAMS[0])).rglob('*.mp4'))
        with av.open(str(p)) as m:n=m.streams.video[0].frames
        if not n:
            from ground_data import load
            n=len(load(ep)[1])
        h.append(frames(p,n-43,30,3))
    result=dict(seed=prev['seed'],opening=check(l),endpoint=check(h))
    print([{v:w for v,w in place.items() if v!='motion'} for place in (result['opening'],result['endpoint'])])
    atomic(R/'results'/f'stable-{k}.json',json.dumps(result,indent=2))
if __name__=='__main__':main(int(sys.argv[1]))
