"""Test the closure verifier where one high-confidence still could be misleading."""
from recheck_lid import *
from confirm_watch import S,read
def run(k):
    cv2.setNumThreads(1);net=Closed()
    z=torch.load(R/'models'/f'closure-{k}.pt',weights_only=True,map_location='cpu')
    net.load_state_dict(z['net']);net.eval()
    data=[]
    # Both checkpoints see identical frames. Time of first lift is used strictly for auditing.
    for batch in [38,39,40,41]:
        for p in sorted((S/f'guardedC{batch}').glob('*/summary.json')):
            v=read(p);t=v['scores'].get('1a_lid_lifted_1cm')
            if t is None or '1b_lid_stable_open' not in v['scores']:continue
            j=int(round(t*50));path=next(p.parent.rglob('first_person_camera_rgb.mp4'))
            times=[j-12,j+1,j+10,j+25,j+50]
            if times[-1]/50>=v['scores']['1b_lid_stable_open']:continue
            frames=[]
            with av.open(str(path)) as movie:
                stream=movie.streams.video[0];stream.thread_count=1
                movie.seek(max(0,int(times[0]/(50*stream.time_base))),stream=stream,backward=True)
                for f in movie.decode(video=0):
                    i=int(round(float(f.pts*stream.time_base)*50))
                    if i in times:
                        crop=cv2.resize(f.to_ndarray(format='rgb24'),(96,96),interpolation=cv2.INTER_AREA)
                        frames.append(cv2.resize(cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY),(64,48),interpolation=cv2.INTER_AREA))
                    if i>=times[-1]:break
            assert len(frames)==len(times)
            with torch.inference_mode():prob=net(torch.tensor(np.stack(frames))).sigmoid().tolist()
            data.append(dict(batch=batch,trial=p.parent.name,seed=v['scene_seed'],prob=prob))
    counts=(np.array([d['prob'] for d in data])>=.9).sum(0).tolist()
    info=dict(seed=z['seed'],n=len(data),offsets=[-12,1,10,25,50],called_closed=counts,details=data)
    print(len(data),counts);atomic(R/'results'/f'boundary-{k}.json',json.dumps(info,indent=2))
if __name__=='__main__':run(int(sys.argv[1]))
