"""Post-grasp demonstration windows using only the precomputed train and development features."""
from front_data import visual,projection,torch,Path
from finish_pack import state,base,encode,np
from ground_data import record
import sys
W=Path('out/wipe')
def make(p):
    with np.load(p) as a:
        ep=int(a['episode']);u=int(a['u']);v=int(a['v']);dev=bool(a['dev'])
    assert record(ep)['split']==('dev' if dev else 'train')
    d=torch.load(Path('out/joint-pilot/features')/f'{ep:03d}.pt',weights_only=True,mmap=True,map_location='cpu')
    ix=d['ix'];mask=(ix>=u+12)&(ix+16<=v)&(d['prev'][:,15]<0)&(d['y'][:,:,15]<0).all(1)
    sel=torch.where(mask)[0]
    if not len(sel):return None
    a=d['y'][sel].float()
    x=state(d['raw'][sel].float(),d['prev'][sel].float())
    vl=visual(d['vl'][sel],d['image'][sel],projection()).float()
    t=(ix[sel]-u).float()
    y=torch.cat([encode(a,None,'absolute6')[...,:18],base(a),a[...,14:15]],2)
    assert torch.isfinite(y).all() and torch.isfinite(x).all() and torch.isfinite(vl).all()
    return dict(ep=torch.full_like(sel,ep),dev=torch.full_like(sel,dev,dtype=torch.bool),age=t,x=x,vl=vl,y=y,ix=ix[sel])
def pack(k):
    dest=W/'data'/f'{k:02d}.pt'
    if dest.exists():return
    rows=[]
    for j,p in enumerate(sorted(Path('out/finish/cache').glob('???.npz'))[k::16]):
        if (W/'STOP').exists():return
        r=make(p)
        if r:rows.append(r)
        if j%10==0:print(k,j,p.stem,flush=True)
    d={key:torch.cat([r[key] for r in rows]) for key in rows[0]}
    print(k,len(rows),len(d['x']),flush=True)
    torch.save(d,dest.with_suffix('.tmp'));dest.with_suffix('.tmp').replace(dest)
if __name__=='__main__':pack(int(sys.argv[1]))
