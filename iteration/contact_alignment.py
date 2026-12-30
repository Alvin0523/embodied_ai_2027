"""Causal two-camera observations around first contact. Event offsets are offline supervision only."""
from contact_frames import *
def frames(path,times,fps):
 out={}
 with av.open(str(path)) as handle:
    st=handle.streams.video[0];st.thread_count=1
    assert abs(float(st.average_rate)-fps)<.02
    for f in handle.decode(video=0):
        t=round(float(f.pts*st.time_base)*fps)
        if t in times:
            im=cv2.resize(f.to_ndarray(format='gray'),(80,60) if f.width!=f.height else (80,80),interpolation=cv2.INTER_AREA)
            if len(im)==60:im=cv2.copyMakeBorder(im,10,10,0,0,cv2.BORDER_CONSTANT)
            out[t]=im
            if len(out)==len(times):break
 return out
def feature(paths,t,hz):
 need=set(t.tolist()+list(t-8))
 views=[frames(p,need,hz) for p in paths]
 common=[j for j in t if all(j in v and j-8 in v for v in views)]
 return np.stack([np.stack([v[k] for v in views for k in [j-8,j]]) for j in common]),np.array(common)
def prepare_one(r):
 i=int(r['episode'])
 out=R/'alignment'/f'{i:03}.npz'
 if out.is_file():return
 d,a,s=load(i)
 g=mark(a)[2]
 t=np.unique(np.r_[np.arange(8,g-100,24),np.arange(g-100,g+65,4)])
 x,idx=feature([next((d/'videos'/('observation.images.'+cam)).rglob('*.mp4')) for cam in (CAMS[0],CAMS[2])],t,30)
 assert np.array_equal(t,idx)
 tmp=out.with_suffix('.tmp.npz')
 np.savez(tmp,x=x,offset=t-g)
 tmp.replace(out)
def movies():
 return sorted(list(Path('out/grounded/eval').glob('*/trial-*/episodes/*/*/*/events.jsonl'))+list(Path('out/feedback/results').glob('autonomous-*/run/episodes/*/*/*/events.jsonl'))+list(Path('out/grounded/assisted').glob('*/probe/episodes/*/*/*/events.jsonl')))
def from_sim(f):
 n=f.parts[3]+'-'+f.parts[4]
 out=R/'alignment'/('sim-'+n+'.npz')
 if out.is_file():return
 x,idx=feature([f.parent/(cam+'.mp4') for cam in (CAMS[0],CAMS[2])],np.arange(8,1500,4),50)
 assert len(x)>=370
 # Used only in the offline comparison, never loaded by the controller.
 hits={z['point']:z['sim_time_s'] for z in map(json.loads,f.open()) if z.get('type')=='score_point'}
 np.savez(out,x=x,t=idx,stable=hits.get('1b_lid_stable_open',-1),assisted='assisted' in str(f))
if __name__=='__main__':
 cv2.setNumThreads(1)
 rank=int(sys.argv[1])
 for f in movies()[rank::8]:from_sim(f)
 for j,r in enumerate(index()[rank::8]):
    prepare_one(r)
    if j%20==0:print(j,flush=True)
 print('PASS')
