"""Probe a visual handoff on saved rollouts. Never feed simulator labels to the model."""
from ground_data import *
cv2.setNumThreads(1)
def features(im):
    x=cv2.resize(im,(24,18),interpolation=cv2.INTER_AREA).astype('f')/255.
    return np.r_[x.flatten(),1.].astype('f')
def data(split):
    xs=[];ys=[]
    for i in ids(split):
        path=ROOT/'views'/f'{i:03}.npz'
        if not path.exists():continue
        with np.load(path) as f:
            ix=f['ix'];start,peak,g,r=f['bounds']
            for y,mask in [(0,ix<start-10),(1,(ix>peak+10)&(ix<=g))]:
                ims=f['images'][mask,0]
                if len(ims):
                    for im in ims[np.linspace(0,len(ims)-1,8).astype(int)]:
                        xs.append(features(im));ys.append(y)
    return np.stack(xs),np.asarray(ys)
def train():
    x,y=data('train')
    w=np.linalg.solve(x.T@x+10*np.eye(x.shape[1]),x.T@y)
    np.save(ROOT/'models'/'gate.npy',w)
    t,v=data('dev')
    print('train/dev frames',len(x),len(t),'dev recall, false positive',*((t[v==k]@w>.7).mean() for k in (1,0)))
def check():
    w=np.load(ROOT/'models'/'gate.npy')
    for p in sorted((ROOT/'eval').glob('*/trial-*/diagnostics.json')):
        dest=p.parent/'gate.json'
        if not dest.exists():
            movie=next(p.parent.rglob('first_person_camera_rgb.mp4'))
            with av.open(str(movie)) as v:
                v.streams.video[0].thread_count=2
                x=[features(cv2.resize(f.to_ndarray(format='rgb24'),(96,72),interpolation=cv2.INTER_AREA)) for i,f in enumerate(v.decode(video=0)) if i%4==0]
            pred=np.stack(x)@w
            hit=np.flatnonzero(np.convolve((pred>.7).astype(int),np.ones(6),mode='valid')==6)
            trigger=round((int(hit[0])+5)*.08,2) if len(hit) else None
            stable=next((z['sim_time_s'] for z in map(json.loads,(movie.parent/'events.jsonl').open()) if z.get('point')=='1b_lid_stable_open'),None)
            dest.write_text(json.dumps(dict(trigger=trigger,stable=stable,peak=round(pred.max(),2))))
        print(p.parts[3],p.parts[4],dest.read_text())
if __name__=='__main__':
    if 'train' in sys.argv:train()
    check()
