"""Read-only CPU checks of the supervision, masking, and serving inputs for V6."""
import os,sys,torch,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from generalist_audit import BASE,D,write,read
from generalist_audit_v2 import digest_file
from generalist_audit_v4 import TRACK,unpack,CACHE
from generalist_audit_strict import MIX
ROOT=BASE/'generalist-render/targets-v1'

def probes():
    from generalist_spatial import SpatialContext
    from generalist_spatial_train import Expert
    torch.manual_seed(2519)
    cue=SpatialContext().eval()
    b=4
    x=torch.randn(b,510)
    vl=torch.randn(b,231,2048)
    image=torch.zeros(b,231,dtype=torch.bool)
    for n in range(3):image[:,5+70*n:5+70*n+64]=True
    code,(future,base,interaction)=cue(x,vl,image)
    assert code.shape==(b,1,1536) and future.shape==(b,3,11)
    assert base.shape==(b,3) and interaction.shape==(b,3,30)
    v=vl.clone()
    v[~image]=0.
    assert torch.equal(code,cue(x,v,image)[0])
    assert torch.equal(base,cue(x.roll(1,0),vl,image)[1][1])
    v=vl.clone()
    v[1,5:69]=0.
    other=cue(x,v,image)[0]
    assert torch.equal(code[0],other[0]) and not torch.equal(code[1],other[1])
    # No observer labels appear in the code path. All predictions, including
    # the two interaction endpoints, receive gradients from the command path.
    grads=torch.autograd.grad(code.square().mean(),[m.weight for m in (cue.visual[0],cue.location,cue.interaction[-1],cue.aux,cue.plan[0])])
    assert all(torch.isfinite(g).all() and (g.abs().sum(1)>0).all() for g in grads)
    stats=unpack(ROOT/'stats.pt')
    d=dict(aug=dict(vl=vl[:2],image=image[:2],base=torch.randn(2,3)),
           spatial=torch.randn(b,3),observed=torch.tensor([[1,1,1],[1,1,0],[1,0,0],[0,0,0]]).bool(),
           interactive=torch.randn(b,3,30))
    class T:
        geometry_loss=Expert.geometry_loss
    m=T()
    m.cue=cue
    m.stats=stats
    y,z=base.detach().requires_grad_(),interaction.detach().requires_grad_()
    g=m.geometry_loss(d,y,z)
    u,v=torch.autograd.grad(g,(y,z))
    assert (u.abs().sum(1)>0).equal(d['observed'][:,0])
    assert (v.abs().sum(2)>0).equal(d['observed'])
    d['spatial'][~d['observed'][:,0]]=1.e4
    d['interactive'][~d['observed']]=1.e4
    assert torch.equal(m.geometry_loss(d,y,z),g)
    d['observed'][:]=False
    u,v=torch.autograd.grad(m.geometry_loss(d,y,z),(y,z))
    assert not (u.any() or v.any())
    return dict(mask=True,nonzero_code_grads=True,independent_queries=True,
                dims=[tuple(t.shape)for t in (code,future,base,interaction)])

def labels():
    from generalist_spatial_train import attach
    from generalist_data import manifest
    rows=[r for r in manifest() if r["split"]=="train"]
    idx=read(ROOT/'index.json')
    assert idx['stats_sha256']==digest_file(ROOT/'stats.pt')
    assert idx['count']==216 and idx['rows']==1234846
    with np.load(MIX)as f:z=f['union'][:,:2].astype('int64')
    assert z.shape==(366173,2)
    ds=dict(episode=torch.from_numpy(z[:,0]),ix=torch.from_numpy(z[:,1]))
    lengths={int(r['episode']):int(r['frames']) for r in rows}
    n=np.array([lengths[e]for e in z[:,0]],dtype='int64')
    ds['valid']=torch.as_tensor(z[:,1,None]+np.array([4,16,48])<n[:,None])
    ds['future']=torch.full((len(z),3,11),-123.)
    src=[int(r['episode']) for r in rows if int(r['episode'])==1 or int(r['batch'])==2]
    assert len(src)==216
    pins={str(ROOT/'train'/f'{i:03}.pt'):read(ROOT/'ready'/f'{i:03}.json')['sha256'] for i in src}
    count=attach(ds,rows,pins)
    selected=torch.as_tensor(np.isin(z[:,0],src))
    assert selected.sum()==count
    available=torch.as_tensor(z[:,1,None]+np.array([0,48,112])<n[:,None])&selected[:,None]
    assert ds['observed'].equal(available)
    assert (ds['future'][~selected]==-123.).all()
    assert (ds['future'][selected]!=-123.).all()
    assert ds['interactive'][~available].count_nonzero()==0
    assert torch.equal(ds['interactive'][selected,1,28:],ds['future'][selected,2,9:])
    per={}
    for i in src:
        ix=ds['ix'][ds['episode']==i]
        w=unpack(TRACK/'train'/f'{i:03}.pt')
        target=ds['interactive'][ds['episode']==i]
        # At t+1, the accepted grip is the previous label of the sample.
        assert torch.equal(target[:,0,28:],-w['feedback'][ix+1,14:16])
        per[i]=len(ix)
    return dict(measured_episodes=len(src),starts=count,interactive=available.sum(0).tolist(),
                valid=ds['valid'][selected].sum(0).tolist(),unchanged_other=len(z)-count,
                counts=per)
if __name__=='__main__':
    torch.set_num_threads(1)
    os.environ['HF_HUB_OFFLINE']='1'
    r=probes()
    print('Validated camera code, gradients and masks',r)
    a=labels()
    print('Verified exact labels',{k:v for k,v in a.items()if k!='counts'})
    write('v6-probes.json',dict(checks=r,labels=a))
