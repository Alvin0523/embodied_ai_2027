"""Estimate carried part offsets and motion allocation from training only."""
from tray_geometry import *
from concurrent.futures import ThreadPoolExecutor
F=Path('out/finish')
def one(p):
    with np.load(p) as z:
        q=z['raw'];im=z['im'];w=transform(q,arms[1]);a=z['cmd'];dev=bool(z['dev'])
    result=locate(rectify(im,camera(q)))
    if result is None:return None
    pos,slope,score,hint,left=result
    return dict(ep=int(p.stem),dev=dev,w=w,cmd=a,goal=pos,angle=slope,conf=score,guided=hint is not None)
def extract():
    cv2.setNumThreads(1)
    paths=sorted((F/'rim').glob('[0-9][0-9][0-9].npz'))
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=[r for r in pool.map(one,paths) if r]
    print('total',len(paths),'found',len(results),flush=True)
    d={k:np.array([r[k] for r in results]) for k in results[0]}
    np.savez(F/'rim-data.npz',**d)
def fit():
    d=np.load(F/'rim-data.npz')
    w=d['w'];p=w[:,:3,3];R=w[:,:3,:3];goal=d['goal']
    ok=d['guided']&(d['conf']>=2.0)
    print('guided',ok.sum(),'dev',sum(ok&d['dev']))
    def met(x):
        return np.round(np.percentile(x,[10,50,90],axis=0),3)
    tr=ok&~d['dev']
    print('tray',met(goal[tr]),'wrist',met(p[tr]))
    keep=tr.copy()
    for _ in range(5):
        X=np.concatenate([R,np.broadcast_to(np.array([0.,0.,-1.])[None,:,None],(len(R),3,1))],axis=2)
        Y=np.c_[goal,np.zeros(len(goal))]-p
        y=np.linalg.lstsq(X[keep].reshape(-1,4),Y[keep].reshape(-1),rcond=None)[0]
        err=np.linalg.norm(X@y-Y,axis=1)
        keep=tr&(err<.105)
    print('offset xyz, plane z',y.round(4),'used',keep.sum())
    for m in (keep,ok&d['dev'],~ok&d['dev']):
        if m.any():print('errors',sum(m),met(err[m]),'reference',met(np.linalg.norm((X@np.array([-.23,0.,0.,.81])-Y)[m],axis=1)))
    print('bias',met(d['cmd'][keep,7:10]-p[keep]))
    print('spread',met(p[keep]),'yaw',met(d['angle'][keep]))
    if keep.sum()>=180:
        h=p[keep,2]+(R[keep]@y[:3])[:,2]
        print('heights',met(h))
        np.savez(F/'rim-fit.npz',upper=np.percentile(h,90),tolerance=np.percentile(err[keep],85),offset=y[:3],z=y[3],med=np.median(p[keep],axis=0),bias=np.median(d['cmd'][keep,7:10]-p[keep],axis=0),lo=np.percentile(p[keep],10,axis=0),hi=np.percentile(p[keep],90,axis=0))
def drive_fit():
    import torch
    d=torch.load(F/'data.pt',weights_only=True,mmap=True,map_location='cpu')
    v=d['target'][:,0,18:20]
    js=torch.where((d['after']<0)&(d['after']>=-110)&(~d['dev']))[0]
    end=js-d['after'][js]//4
    assert torch.equal(d['episode'][js],d['episode'][end])
    displacement=torch.cat([torch.zeros(1,2),v.double().cumsum(0)])*(4/50)
    rem=displacement[end]-displacement[js]
    gain=(rem*v[js]).sum(0)/rem.square().sum(0)
    limit=torch.quantile(v[js].abs(),.90,dim=0)
    print('base gain and max speed',gain,limit)
    np.savez(F/'rim-drive.npz',gain=gain.numpy(),limit=limit.numpy())
if __name__=='__main__':extract();fit();drive_fit()
