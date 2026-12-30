"""Supervised learning from previous release views. Exclude all current development starts."""
from feedback_verifier import *
import json,hashlib
from collections import Counter
def collect():
    rows=json.loads((D/'list.json').read_text())
    # Exclude scene overlap even for assisted samples. Unknown TRAIN demonstration
    # resets in confirm-external have no evaluation seeds.
    seeds={1217,3541,7621,6361,*json.loads(Path('out/recheck/g1/scenes/development.json').read_text())['scenes']}
    episodes=[]
    for r in rows:
        file=D/(r['key']+'.npz')
        if not file.exists():continue
        train=r['group'].startswith('confirm') and r['scene'] not in seeds
        if r['group'] in ('panel','dock'):
            assert r['scene'] in seeds
        elif not train:continue
        if r['pack'] and r['pack']<r['release']/50 and train:continue
        z=dict(np.load(file))
        x=np.stack([observation(a,h) for a,h in zip(z['ortho'],z['hand'])])
        i=np.arange(18,len(x))
        if not len(i):continue
        inputs=x[np.stack([i,i-6,i-14],1)]
        label=np.zeros(len(i))
        if r['pack'] and r['pack']>=r['release']/50:
            label=(r['release']+4*i>=r['pack']*50).astype(float)
        episodes.append(dict(r,train=train,x=inputs,y=label,step=i*4,signals=z['state'][i]))
    return episodes
def fit(kind,seed,episodes):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    subset=[r for r in episodes if r['train']]
    xx=[];yy=[];weight=[]
    clusters=Counter(str(r['scene']) if r['scene'] is not None else r['key'] for r in subset)
    for r in subset:
        xx.append(r['x'])
        yy.extend(r['y'])
        group=str(r['scene']) if r['scene'] is not None else r['key']
        weight.extend([1./(len(r['y'])*clusters[group]**.5)]*len(r['y']))
    x=torch.from_numpy(np.concatenate(xx))
    y=torch.tensor(np.array(yy),dtype=torch.float)
    w=torch.tensor(weight)
    w[y==0]*=w[y==1].sum()/w[y==0].sum()
    model=Verifier(kind)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.02)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,160)
    for j in range(160):
        i=torch.multinomial(w,40,replacement=True)
        # Small crop offsets, contrast and noise preserve temporal registration.
        a=x[i].float()
        dx,dy=rng.integers(-2,3,2)
        v=nn.functional.pad(a.flatten(1,2),(2,2,2,2),mode='replicate')
        a=v[:,:,2+dy:50+dy,2+dx:50+dx].reshape_as(a)
        a=(a-160.)*(1.+torch.randn(40,1,1,1,1)*.09)+160.+torch.randn(40,1,1,1,1)*7.+torch.randn_like(a)*2
        logits=model(a)
        loss=nn.functional.binary_cross_entropy_with_logits(logits,y[i]*.97+.015)
        opt.zero_grad();loss.backward();opt.step();lr.step()
    path=D/(kind+'-'+str(seed)+'.pt')
    train_keys=[r['key'] for r in subset]
    torch.save(dict(kind=kind,seed=seed,train=train_keys,net=model.state_dict()),path)
    return model.eval()

@torch.no_grad()
def test(kind,models,episodes):
    results=[]
    for r in episodes:
        if r['train']:continue
        p=torch.stack([m(torch.from_numpy(r['x'])).sigmoid() for m in models]).numpy()
        v=p.mean(0)
        sustained=np.convolve(v,np.ones(4)*.25,'valid') if len(v)>=4 else np.array([0.])
        results.append(dict(key=r['key'],src=r['path'],series=p.tolist(),step=r['step'].tolist(),truth=r['y'].tolist(),
                  best=float(max(sustained)),avg=float(v.mean()),group=r['group'],valid=bool(r['y'][-1])))
    (D/(kind+'-dev.json')).write_text(json.dumps(results,indent=2))
    for group in ('panel','dock'):
        for label in (False,True):
            vals=[r['best'] for r in results if r['group']==group and r['valid']==label]
            print(kind,group,label,len(vals),np.round(sorted(vals),2),flush=True)
def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    a=collect()
    print(Counter((r['train'],r['group'],int(r['y'][-1])) for r in a),flush=True)
    for kind in ['fusion','head','hand']:
        models=[fit(kind,s,a) for s in [7,23,47]]
        test(kind,models,a)
if __name__=='__main__':main()
