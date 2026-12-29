"""Prepare training-only grayscale crops. No evaluation images enter the dataset."""
from ground_data import CAMS,np,cv2,Path,sys,os,json
import zipfile
L=Path('out/landing')
def frames(path,key,n):
    with zipfile.ZipFile(path) as z,z.open(key+'.npy') as f:
        assert np.lib.format.read_magic(f)==(1,0)
        shape,order,dtype=np.lib.format.read_array_header_1_0(f)
        assert not order and dtype==np.uint8 and n<=shape[0]
        return np.frombuffer(f.read(n*int(np.prod(shape[1:]))),np.uint8).reshape(n,*shape[1:])
def small(x):
    return cv2.resize(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),(160,120),interpolation=cv2.INTER_AREA)
def prep(f):
    i=int(f.stem);p=L/'cache'/f.name
    if p.exists():return
    split=json.loads((Path('out/galbot-live/validated')/f'{i:03}.json').read_text())['split']
    assert split in ('train','dev')
    with np.load(f) as a:
        ix=a['ix']
        n=np.searchsorted(ix,min(int(a['g']),850))
        t=ix[:n]
        x=np.stack([np.stack([small(v) for v in frames(f,c,n)]) for c in CAMS],1)
        tmp=p.with_suffix('.tmp.npz')
        np.savez(tmp,images=x,ix=t,dev=(split=='dev'))
        tmp.replace(p)
if __name__=='__main__':
    cv2.setNumThreads(1)
    files=sorted(Path('out/joint-pilot/frames').glob('[0-9][0-9][0-9].npz'))
    assert len(files)==851
    for j,f in enumerate(files[int(sys.argv[1])::8]):
        if (L/'STOP').exists():break
        prep(f)
        if j%15==0:print(j,f.stem,flush=True)
