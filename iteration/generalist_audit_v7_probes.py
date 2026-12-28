"""Read-only CPU checks of the supervision, masking, and serving inputs for V7."""
import os,sys,torch,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from generalist_audit import BASE,D,write,read
from generalist_audit_v2 import digest_file
from generalist_audit_v4 import TRACK,unpack,CACHE
from generalist_audit_strict import MIX
ROOT=BASE/'generalist-render/targets-v2'

def probes():
    from generalist_transport import TransportContext
    from generalist_transport_train import Expert
    torch.manual_seed(2519)
    cue=TransportContext().eval()
    b=4
    x=torch.randn(b,510)
    vl=torch.randn(b,231,2048)
    image=torch.zeros(b,231,dtype=torch.bool)
    for n in range(3):image[:,5+70*n:5+70*n+64]=True
    code,(future,base,interaction,travel,identity)=cue(x,vl,image)
    assert travel.shape==(b,3,18) and identity.shape==(b,4)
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
    grads=torch.autograd.grad(code.square().mean(),[m.weight for m in (cue.visual[0],cue.location,cue.interaction[-1],cue.aux,cue.plan[0],cue.travel[-1],cue.identity[-1],cue.intent[0])])
    assert all(torch.isfinite(g).all() and (g.abs().sum(1)>0).all() for g in grads)
    stats=unpack(ROOT/'stats.pt')
    d=dict(aug=dict(vl=vl[:2],image=image[:2],base=torch.randn(2,3)),
           spatial=torch.randn(b,3),observed=torch.tensor([[1,1,1],[1,1,0],[1,0,0],[0,0,0]]).bool(),
           interactive=torch.randn(b,3,30))
    class T:
        geometry_loss=Expert.geometry_loss
        transport_loss=Expert.transport_loss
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
    # Explicitly test all losses with zero heads and individual masks.
    identity_logits=identity.detach().requires_grad_()
    displacement=travel.detach().requires_grad_()
    n=stats['identity_count'].float()
    w=(n.sum()/n).sqrt()
    m.stats['identity_weight']=w/w.mean()
    d['identity']=torch.tensor([1,0,2,3])
    d['identity_mask']=torch.tensor([True,False,True,False])
    d['long']=torch.randn_like(travel)
    d['long_mask']=torch.tensor([[1,1,1],[1,1,0],[1,0,0],[0,0,0]]).bool()
    def run(u,v):
        m.spec=dict(long_loss=u,identity_loss=v)
        cost=m.transport_loss(d,displacement,identity_logits)
        a,b=torch.autograd.grad(cost,(displacement,identity_logits))
        return cost.detach(),a,b
    no,none,noid=run(0,0)
    assert no==0 and not none.any() and not noid.any()
    total,da,db=run(.6,.3)
    assert (da.abs().sum(2)>0).equal(d['long_mask'])
    assert (db.abs().sum(1)>0).equal(d['identity_mask'])
    only_long,sa,sb=run(.6,0.)
    only_id,ia,ib=run(0.,.3)
    assert not ia.any() and not sb.any() and torch.equal(total,only_long+only_id)
    assert torch.equal(da,sa) and torch.equal(db,ib)
    d['identity'][~d['identity_mask']]=0
    d['long'][~d['long_mask']]=1000.
    value,ma,mb=run(.6,.3)
    assert torch.equal(value,total) and torch.equal(ma,da) and torch.equal(mb,db)
    d['identity_mask'][:]=False
    d['long_mask'][:]=False
    no,none,noid=run(.6,.3)
    assert no==0 and not none.any() and not noid.any()
    return dict(mask=True,nonzero_code_grads=True,independent_queries=True,
                dims=[tuple(t.shape)for t in (code,future,base,interaction)])

def labels():
    from generalist_transport_train import attach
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
    long_mask=torch.as_tensor(z[:,1,None]+np.array([112,240,352])<n[:,None])&selected[:,None]
    assert torch.equal(ds['long_mask'],long_mask)
    assert not ds['long'][~long_mask].any() and not ds['identity_mask'][~selected].any()
    assert not ds['identity'][~ds['identity_mask']].any()
    at=long_mask[:,0]
    xyz=(ds['interactive'][at,2,1:28]-ds['interactive'][at,0,1:28]).reshape(-1,3,9)[:,:,:3]
    assert (ds['long'][at,0,:9].reshape(-1,3,3)-xyz).abs().max()<1.e-6
    events={r['episode']:r for r in read(ROOT.parent/'intent/events.json')['records']}
    cls=np.zeros(4,dtype=int);per={}
    assert set(events)==set(src)
    for i in src:
        ix=ds['ix'][ds['episode']==i]
        w=unpack(TRACK/'train'/f'{i:03}.pt')
        target=ds['interactive'][ds['episode']==i]
        # At t+1, the accepted grip is the previous label of the sample.
        assert torch.equal(target[:,0,28:],-w['feedback'][ix+1,14:16])
        r=events[i];ticks=ix.numpy()
        tag=np.zeros((len(ix),4),dtype=bool)
        known=ticks<lengths[i]-160
        for event in r['events']:
            trial=(ticks>=event['start']-160)&(ticks<event['release'])
            if event['ambiguous']:
                known[trial]=False
            else:
                allowed=ticks<=event['last']+6
                tag[trial&allowed,(3,1,2)[event['object']]]=True
                known[trial&~allowed]=False
        for _,start,end,*_ in r['rejected']:known[(ticks>=start-160)&(ticks<end)]=False
        known&=tag.sum(1)<=1
        tag[~known]=False
        assigned=tag.argmax(1)
        assert np.array_equal(ds['identity'][ds['episode']==i].numpy(),assigned)
        assert np.array_equal(ds['identity_mask'][ds['episode']==i].numpy(),known)
        cls+=np.bincount(assigned[known],minlength=4)
        per[i]=len(ix)
    return dict(measured_episodes=len(src),starts=count,interactive=available.sum(0).tolist(),
                valid=ds['valid'][selected].sum(0).tolist(),unchanged_other=len(z)-count,
                counts=per,long_counts=long_mask.sum(0).tolist(),ids=cls.tolist())
if __name__=='__main__':
    torch.set_num_threads(1)
    os.environ['HF_HUB_OFFLINE']='1'
    r=probes()
    print('Validated camera code, gradients and masks',r)
    a=labels()
    print('Verified exact labels',{k:v for k,v in a.items()if k!='counts'})
    write('v7-probes.json',dict(checks=r,labels=a))
