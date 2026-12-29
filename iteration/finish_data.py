"""Dense aligned pre-release, hand withdrawal and first post-release pickup clips; weak stage labels only."""
from ground_data import *
from contact_frames import index
import hashlib
F=Path('out/finish')
def phases(a):
    g,r=mark(a)[2:]
    edges=np.flatnonzero(np.diff(np.r_[False,a[r:,15]<0,False])).reshape(-1,2)
    later=[(r+i,r+j) for i,j in edges if j-i>=60 and i>=32]
    if not later:return None
    u,v=map(int,later[0])
    if not (80<=r-g<=540 and 45<=u-r<=510):return None
    return g,r,u,v
def image(rgb):
    return cv2.resize(rgb,(96,96),interpolation=cv2.INTER_AREA)
def read_frames(path,ix):
    ims={};needed=set(ix.tolist())
    with av.open(str(path)) as v:
        st=v.streams.video[0];st.thread_count=2
        v.seek(int(min(needed)/(30*st.time_base)),stream=st,backward=True)
        for f in v.decode(video=0):
            j=round(float(f.pts*st.time_base)*30)
            if j in needed:ims[j]=image(f.to_ndarray(format='rgb24'))
            if j>=max(needed):break
    assert set(ims)==needed
    return np.stack([ims[j] for j in ix])
def prep(row):
    ep=int(row['episode']);p=F/'cache'/f'{ep:03d}.npz'
    if p.exists():return
    d,a,s=load(ep)
    assert row['split'] in ('train','dev') and hashlib.sha256(a.tobytes()).hexdigest()==row['action_hash']
    phase=phases(a)
    if not phase:
        p.with_suffix('.skip').write_text('No clean sequential right grip candidate')
        return
    g,r,u,v=phase
    t=np.unique(np.r_[np.arange(max(g,r-120),r,4),np.arange(r,u,4),np.arange(u,min(v-16,u+128),4)])
    t=t[t+16<=len(a)]
    assert len(t)>10 and t[0]>=g
    views=[]
    for cam in [CAMS[0],CAMS[2]]:
        path=next((d/'videos'/('observation.images.'+cam)).rglob('*.mp4'))
        views.append(read_frames(path,t))
    target=a[t[:,None]+np.arange(16)]
    future=a[np.minimum(t+30,len(a)-1)]
    tmp=p.with_suffix('.tmp.npz')
    np.savez(tmp,images=np.stack(views,1),ix=t,g=g,r=r,u=u,v=v,raw=s[t],prev=a[t-1],y=target,episode=ep,dev=row['split']=='dev',future=future)
    tmp.replace(p)
if __name__=='__main__':
    cv2.setNumThreads(1)
    rows=index();assert len(rows)==851
    for j,row in enumerate(rows[int(sys.argv[1])::16]):
        if (F/'STOP').exists() or (Path('out/carry')/'STOP').exists():break
        prep(row)
        if j%10==0:print(j,row['episode'])
    print('complete')
