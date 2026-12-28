"""First sustained right close, aligned by frame. No test data."""
from ground_data import *
import csv,hashlib
R=Path('out/contact-policy')
def index():
 rows=list(csv.DictReader(open('out/anchor-check/manifest.csv')))
 return [r for r in rows if r['split']!='test']
def prepare(r):
 i=int(r['episode'])
 dest=R/'samples'/f'{i:03}.npz'
 if dest.exists():return
 d,a,s=load(i)
 assert hashlib.sha256(a.tobytes()).hexdigest()==r['action_hash']
 g,release=mark(a)[2:]
 t=g+np.arange(-108,133,4)
 t=t[(t>=12)&(t+16<=len(a))]
 path=next((d/'videos'/('observation.images.'+CAMS[2])).rglob('*.mp4'))
 ims={}
 needed=set(t.tolist()+list(t-8))
 with av.open(str(path)) as v:
    st=v.streams.video[0];st.thread_count=2
    v.seek(int(min(needed)/(30*st.time_base)),stream=st,backward=True)
    for f in v.decode(video=0):
        j=round(float(f.pts*st.time_base)*30)
        if j in needed:
            ims[j]=cv2.resize(f.to_ndarray(format='rgb24'),(96,96),interpolation=cv2.INTER_AREA)
        if j>=max(needed):break
 assert set(ims)==needed
 imgs=np.stack([np.stack((ims[j-8],ims[j])) for j in t])
 tmp=dest.with_suffix('.tmp.npz')
 np.savez(tmp,images=imgs,raw=s[t],prev=a[t-1],y=a[t[:,None]+np.arange(16)],delta=t-g,episode=np.full(len(t),i),group=np.full(len(t),int(r['batch'])))
 tmp.replace(dest)
if __name__=='__main__':
 cv2.setNumThreads(1)
 rows=sorted(index(),key=lambda r:r['pool']=='remaining_train')
 for n,r in enumerate(rows[int(sys.argv[1])::8]):
    prepare(r)
    if n%10==0:print(n,r['episode'],flush=True)
 print('PASS')
