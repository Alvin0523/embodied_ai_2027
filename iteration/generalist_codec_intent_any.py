"""Follow-up grouped test on uniform clock samples. Timing is used solely to select measurements."""
from generalist_codec_intent_probe import *
from generalist_codec_intent_targets import TARGET
SAMPLE=10
def arbitrary(row,r):
    # Existing dense-view extraction. Dummy seq metadata is never consumed as a label, input or mask.
    e=r['episode'];n=r['frames']
    rng=np.random.default_rng(20261228+e)
    ix=np.sort(rng.choice(n-16-116,size=SAMPLE,replace=False))+116
    t=torch.tensor(ix,dtype=torch.int64)[:,None]
    obs=collect(row,r,t,[[row['events'][row['pick'][0]]]]*SAMPLE)
    actual=obs['actual'][:,0]
    assert torch.all(actual>=100)and torch.all(obs['prior_ticks'][:,0,2]<=actual-100)
    gt=load(TARGET/'train'/f'{e:03}.pt')
    assert gt['split']=='train' and gt['action_hash']==r['action_hash']
    valid=gt['identity_mask'][actual]
    return {'episode':torch.tensor(e),'actual':actual,'valid':valid,'y':gt['identity'][actual],
            'vl':obs['vl'][:,0,:3].clone(),'prop':obs['prop'][:,0].clone(),'grip':obs['grip'][:,0].clone()}
def flat(a,k):return a[k][a['valid']]
def load_or_make():
    dest=ROOT/'any.pt'
    if dest.exists():return load(dest)
    items=[];rows=read(ROOT/'events.json')['records'];start=time.monotonic()
    for row,r in zip(rows,index()):
        items.append(arbitrary(row,r))
        if len(items)%35==0:print('Random train samples:',len(items),round(time.monotonic()-start,1),flush=True)
    arrays={k:torch.stack([m[k]for m in items])for k in items[0]}
    torch.save(arrays,dest.with_suffix('.tmp'));dest.with_suffix('.tmp').replace(dest)
    return load(dest)
def main():
    torch.set_num_threads(1)
    a=load_or_make();lay=layouts(a)
    group=np.repeat(lay,SAMPLE)[a['valid'].flatten().numpy()]
    fold=torch.tensor(folds(group));y=flat(a,'y')
    print('valid',len(y),'classes',torch.bincount(y),flush=True)
    vl=flat(a,'vl')
    g={}
    for j in range(3):
        x=vl[:,j].float().flatten(1)
        g[j]=torch.mm(x,x.T).double()
    prop=flat(a,'prop')
    logits={};labels=torch.nn.functional.one_hot(y).double()
    for f in range(5):
        tr=torch.where(fold!=f)[0];te=torch.where(fold==f)[0]
        mean=labels[tr].mean(0)
        p=centered(standard(prop,tr),tr)
        v,v1,v2=[centered(g[j],tr) for j in range(3)]
        eye=.1*torch.eye(len(tr),dtype=torch.double)
        for key,k in [('proprio',p),('native',v),('all+proprio',(p+v)/2),('all+proprio+1s',(p+v+v1)/3),('all+proprio+1+2s',(p+v+.5*v1+.5*v2)/3)]:
            pred=logits.setdefault(key,torch.zeros_like(labels))
            pred[te]=k[te]@torch.linalg.solve(k[tr]+eye,labels[tr]-mean)+mean
    m=metrics(y,logits,torch.ones(len(y),dtype=torch.bool),group)
    for key,r in m.items():print(key,'correct',r['correct'],'balanced',round(r['balanced'],3),'CI',r['delta95'],'confusion',r['conf'],flush=True)
    emit(ROOT/'any-probe.json',dict(metrics=m,classes=['none','sponge','replacement','old'],
         note='Ten uniform random ticks per train episode at least 116 ticks after start and 16 before end. Query latest cached view at or before selected time. Exclude masked identity rows only. 22 layout grouped 5-fold out-of-fold kernel ridge readout. Inputs use no time or labels.',samples=216*SAMPLE,valid=len(y)))
if __name__=='__main__':main()
