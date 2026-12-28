"""Fit the GalBot row of the native GR00T N1.7 action decoder on frozen tokens.

One deterministic Euler step from zero. Optimize supervised endpoint error
using ridge regression. Only the GR00T per-embodiment decoder weights change.
"""
from pathlib import Path
import json, argparse
import torch
from geometry import fk,encode,decode,metrics
from runtime_paths import root
def load_set(episodes,indices=range(8)):
    files=[f'{e:02d}-{i}.pt' for e in episodes for i in indices]
    xs=[torch.load(root/'features'/f,weights_only=True) for f in files]
    ds=[torch.load(root/'cache'/f,weights_only=True) for f in files]
    batch={k:torch.cat([u[k] for u in xs]) for k in ['first','last']}
    for k in ['original','matched','zero4']:
        if all(k in x for x in xs):batch[k]=torch.stack([x[k] for x in xs])
    batch['origin']=fk(torch.cat([d['raw'] for d in ds]))
    batch['y']=torch.stack([d['action'] for d in ds])
    return batch

def regress(train,layer,mode,alpha):
    x=train[layer].flatten(0,1).double()
    y=encode(train['y'],train['origin'],mode).flatten(0,1).double()
    mx,my=x.mean(0),y.mean(0)
    x,y=x-mx,y-my
    reg=x.square().sum()/x.size(0)*alpha
    if len(x)<=x.size(1):
        w=x.T@torch.linalg.solve(x@x.T+reg*torch.eye(len(x)),y)
    else:
        w=torch.linalg.solve(x.T@x+reg*torch.eye(x.size(1)),x.T@y)
    return dict(layer=layer,mode=mode,alpha=alpha,w=w.float(),b=(my-mx@w).float())
def predict(m,d):
    x=torch.relu(d['first']@m['w1']+m['b1']) if m['layer']=='mlp' else d[m['layer']]
    return decode(x@m['w']+m['b'],d['origin'],m['mode'])
def score(m):
    # Engineering objective, unrelated to the official scorer.
    return m['mean_mm']/20 + m['deg']/10 + 0.5*(m['xy']+m['moving_xy'])/.05 + m['yaw']/.1 + 5*(1-m['right_acc']) + 2*(1-m['left_acc'])
def compare(train,dev):
    results=[]
    for layer in ['first','last']:
        for alpha in [.0001,.001,.01,.1,1.,10.]:
            for mode in ['absolute','absolute6','relative6']:
                model=regress(train,layer,mode,alpha)
                m=metrics(predict(model,dev),dev['y'])
                results.append(dict(score=round(score(m),4),layer=layer,mode=mode,alpha=alpha,**m))
    return sorted(results,key=lambda v:v['score'])
def report(episodes,dev_ids,tag,test_ids=None):
    target=root/tag
    target.mkdir(exist_ok=True)
    train=load_set(episodes)
    dev=load_set(dev_ids)
    results=compare(train,dev)
    best=results[0]
    model=regress(train,**{k:best[k] for k in ('layer','mode','alpha')})
    model.update(train_episodes=episodes,dev_episodes=dev_ids)
    torch.save(model,target/'decoder.pt')
    model=torch.load(target/'decoder.pt',weights_only=True)
    summary={'train':episodes,'dev':dev_ids,'chosen':best,'fit':metrics(predict(model,train),train['y'])}
    for mode in ['absolute','absolute6','relative6']:
        entry=next(r for r in results if r['mode']==mode)
        print('dev best',entry)
    for lab,d in [('dev',dev),('test',load_set(test_ids) if test_ids else None)]:
        if d is None:continue
        summary[lab+'_metrics']={}
        candidates={k:d[k] for k in ('original','matched','zero4') if k in d}
        candidates['refit']=predict(model,d)
        for k,p in candidates.items():
            row=metrics(p,d['y'])
            print(lab,k,row)
            summary[lab+'_metrics'][k]=row
        summary[lab+'_prefixes']={n:metrics(candidates['refit'][:,:n],d['y'][:,:n]) for n in [4,8,16]}
        summary[lab+'_by_phase']={name:metrics(candidates['refit'][i::8],d['y'][i::8]) for i,name in enumerate(['reset','approach','before_grip','grip','lift','holding','release','after_release'])}
    summary['test']=test_ids
    (target/'results.json').write_text(json.dumps(summary,indent=2))
    (target/'sweep.json').write_text(json.dumps(results,indent=2))
    print('train fit',summary['fit'])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--count',type=int,default=1)
    parser.add_argument('--final',action='store_true')
    args=parser.parse_args()
    if args.final:report(list(range(10)),[12,13],'selected',[10,11,14,15])
    else:
        assert 1<=args.count<=10
        report(list(range(args.count)),[12] if args.count==1 else [12,13],f'pilot-{args.count}')
