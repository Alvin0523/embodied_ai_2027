"""Compare workload-specific decoder refits using development episodes only."""
import json,torch,sys
from fit_decoder import load_set,regress,predict,root,metrics,score
from geometry import quat
TRAIN=list(range(10))
DEV=[12,13]
TEST=[10,11,14,15]
def control(d):
    # Diagnostic floor only. Never used by the policy.
    w=d['origin']
    hands=torch.cat([w[...,:3,3],quat(w[...,:3,:3])],-1).flatten(-2)
    p=torch.zeros_like(d['y'])
    p[...,:14]=hands
    p[...,14:16]=1
    return p
def fields(m):
    return [m['mean_mm'],m['deg'],1-m['right_acc']+.3*(1-m['left_acc']),m['xy']+m['moving_xy']+m['yaw']]
def evaluate(m,d):
    return metrics(predict(m,d),d['y'])
def summarize(d,m):
    y=d['y']
    p=predict(m,d)
    out={k:metrics(d[k],y) for k in ['original','matched','zero4'] if k in d}
    out.update(stationary_open=metrics(control(d),y),selected=metrics(p,y))
    out['prefix']={i:metrics(p[:,:i],y[:,:i]) for i in [4,8,16]}
    out['per_window']=[metrics(x[None],v[None]) for x,v in zip(p,y)]
    return out
def select(extra,tag):
    dest=root/tag
    dest.mkdir(exist_ok=True)
    dev=load_set(DEV,range(12) if extra else range(8))
    options=[]
    for augment in ([False,True] if extra else [False]):
        tr=load_set(TRAIN,range(12) if augment else range(8))
        for layer in ['first','last']:
            candidates=[]
            for alpha in [.0001,.001,.01,.1,1.,10.,100.]:
                m=regress(tr,layer,'relative6',alpha)
                v=evaluate(m,dev)
                candidates.append((m,v))
                options.append((score(v),dict(**m,extra=augment),v))
            parts=[min(candidates,key=lambda pair:fields(pair[1])[k])[0] for k in range(4)]
            slices=[slice(0,6),slice(6,18),slice(18,20),slice(20,24)]
            m=dict(layer=layer,mode='relative6',alpha=[z['alpha'] for z in parts],extra=augment)
            for k in ['w','b']:
                m[k]=torch.cat([z[k][...,s] for z,s in zip(parts,slices)],-1)
            v=evaluate(m,dev)
            options.append((score(v),m,v))
    from gradient import train_decoder
    neural=train_decoder(tr,dev)
    neural.update(extra=extra,alpha=None)
    v=evaluate(neural,dev)
    options.append((score(v),neural,v))
    torch.save(neural,dest/'adamw.pt')
    options.sort(key=lambda z:z[0])
    best=options[0][1]
    best.update(train_episodes=TRAIN,dev_episodes=DEV)
    torch.save(best,dest/'decoder.pt')
    result=dict(dev=summarize(dev,best),ranking=[dict(score=s,layer=m['layer'],extra=m['extra'],alpha=m['alpha'],**v) for s,m,v in options])
    (dest/'selection.json').write_text(json.dumps(result,indent=2))
    print(tag,result['ranking'][0], 'hold',result['dev']['stationary_open'])
    print('prefixes',result['dev']['prefix'])
def final():
    dest=root/'final'
    m=torch.load(dest/'decoder.pt',weights_only=True)
    assert not set(TEST)&set(m['train_episodes']+m['dev_episodes'])
    results={'train':TRAIN,'dev':DEV,'test':TEST}
    for name,index in [('opening',range(8)),('driving',range(8,12)),('combined',range(12))]:
        d=load_set(TEST,index)
        result=summarize(d,m)
        results[name]=result
        print(name,{k:v for k,v in result.items() if k not in ['prefix','per_window']})
    (dest/'test.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    if sys.argv[1]=='test':final()
    else:select(sys.argv[1]=='expanded','final' if sys.argv[1]=='expanded' else 'initial')
