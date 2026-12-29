"""Post-run visual sensitivity check on development windows. Never touches simulator control."""
from joint_model import J, entries, torchload, torch, np, fk, feedback, predict, select, base, atomic

def matches(ep,ix,offset,batch):
    early=(ix<=350)&(abs(offset)>16)
    near=abs(offset)<=16
    ids,others=[],[]
    for i in np.flatnonzero(early|near):
        when=ix if early[i] else offset
        compatible=((batch==batch[i]) & (ep!=ep[i]) & (early if early[i] else near))
        diff=np.abs(when-when[i])
        pool=np.flatnonzero(compatible & (diff<=(6 if early[i] else 2)))
        if not len(pool):continue
        best=pool[diff[pool]==diff[pool].min()]
        ids.append(i);others.append(best[(int(ep[i])+int(ix[i]))%len(best)])
    a,b=np.asarray(ids),np.asarray(others)
    assert len(a) and np.all(ep[a]!=ep[b]) and np.all(batch[a]==batch[b]) and np.all(near[a]==near[b])
    return a,b

@torch.inference_mode()
def probe(c,step):
    chunks=[]
    for row in entries():
        if row['pool']!='dev':continue
        d=torchload(J/'features'/('%03d.pt'%int(row['episode'])))
        mask=(d['ix']<=350)|(d['offset'].abs()<=16)
        d={k:v[mask] for k,v in d.items()}
        d['batch']=torch.full_like(d['episode'],int(row['batch']))
        chunks.append(d)
    d={k:torch.cat([x[k] for x in chunks]) for k in chunks[0]}
    del chunks
    assert len(d['episode'].unique())==49
    a,b=matches(*(d[k].numpy() for k in ['episode','ix','offset','batch']))
    aa,bb=torch.from_numpy(a),torch.from_numpy(b)
    ref=select(d,aa)
    ref['origin']=fk(ref['raw'])
    ref['ctx']=feedback(ref['origin'],ref['prev'],ref['ix']==0)
    shifted=dict(ref)
    for k in ['vl','image','att']:shifted[k]=d[k][bb]
    def infer(x):
        out=[]
        for j in torch.arange(len(aa)).split(12):
            sub={k:v[j].cuda() for k,v in x.items()}
            out.append(predict(c.h,c.ad,sub,c.stats)[0][:,:4].cpu())
        return torch.cat(out)
    p,q=infer(ref),infer(shifted)
    assert torch.isfinite(p).all() and torch.isfinite(q).all()
    truth=ref['y'][:,:4]
    def mm(x,y):return (x[:,:,7:10]-y[:,:,7:10]).norm(dim=-1).mean(1)*1000
    def xy(x,y):return (base(x)[:,:,:2]-base(y)[:,:,:2]).norm(dim=-1).mean(1)
    vals={'wrist_mm':mm(p,truth),'swapped_mm':mm(q,truth),'change_mm':mm(p,q),
          'xy':xy(p,truth),'swapped_xy':xy(q,truth),'change_xy':xy(p,q),
          'close_error':((p[:,:,15]<0)!=(truth[:,:,15]<0)).float().mean(1),
          'swapped_close_error':((q[:,:,15]<0)!=(truth[:,:,15]<0)).float().mean(1)}
    out=dict(seed=c.seed,mode=c.mode,step=step)
    near=ref['offset'].abs()<=16
    for name,mask in [('approach',~near),('grasp',near)]:
        bat=ref['batch'];groups=bat[mask].unique()
        assert len(groups)==4
        def avg(m):return {k:float(v[m].mean()) for k,v in vals.items()}
        per={str(int(t)):avg(mask&(bat==t)) for t in groups}
        out[name]=dict(windows=int(mask.sum()),episodes=int(ref['episode'][mask].unique().numel()),
           pooled=avg(mask),by_batch=per,equal_batch={k:sum(d[k] for d in per.values())/len(per) for k in vals})
    atomic(J/'probes'/f'{c.mode}-{c.seed}-{step}.json',out)
    print('Camera swap saved',out['approach']['equal_batch'],out['grasp']['equal_batch'],flush=True)
