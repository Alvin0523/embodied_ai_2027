"""Balanced training manifest, full-task windows and denser sampling of early interactions."""
from contact_frames import index
from ground_data import *
import hashlib
J=Path('out/joint-pilot')
def entries():
 r=[x for x in index() if x['pool'] in ('pilot96','dev')]
 assert sum(x['pool']=='pilot96' for x in r)==96 and len(r)==145
 return r
def select(a):
 _,peak,g,release=mark(a)
 close=np.flatnonzero(((a[1:,14:16]<0)!=(a[:-1,14:16]<0)).any(axis=1))+1
 # Cover the full sequence, with extra views around contact and wrist motion.
 t=np.unique(np.r_[np.arange(0,len(a)-15,72),np.arange(0,min(len(a)-15,release),12),np.arange(g-64,g+64,4),(close[:,None]+np.array([-12,-4,4,12])).flatten()])
 return t[(t>=0)&(t<=len(a)-16)].astype(np.int64)
def prep(r):
 i=int(r['episode'])
 file=J/'frames'/f'{i:03}.npz'
 if file.exists():return
 d,a,s=load(i)
 assert r['action_hash']==hashlib.sha256(a.tobytes()).hexdigest()
 ix=select(a)
 assert ix[0]==0 and ix[-1]>=len(a)-88
 target=a[ix[:,None]+np.arange(16)]
 views={}
 for cam in CAMS:
    p=next((d/'videos'/('observation.images.'+cam)).rglob('*.mp4'))
    ims=[]
    with av.open(str(p)) as v:
        st=v.streams.video[0];st.thread_count=2
        assert abs(float(st.average_rate)-30)<.01
        for t,f in enumerate(v.decode(video=0)):
            if t==ix[len(ims)]:
                assert abs(float(f.pts*st.time_base)*30-t)<.1
                ims.append(f.to_ndarray(format='rgb24'))
                if len(ims)==len(ix):break
    assert len(ims)==len(ix)
    views[cam]=np.stack(ims)
 tmp=file.with_suffix('.tmp.npz')
 np.savez(tmp,**views,ix=ix,raw=s[ix],y=target,prev=a[np.maximum(ix-1,0)],g=mark(a)[2])
 tmp.replace(file)
 print('Ready',i,len(ix),flush=True)
if __name__=='__main__':
 for row in entries()[int(sys.argv[1])::8]:prep(row)
 print('PASS')
