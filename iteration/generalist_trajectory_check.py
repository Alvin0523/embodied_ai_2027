"""Preflight disjoint additions, causal lag integrity and numerical inverses."""
import torch
from generalist_data import manifest
from generalist_trajectory_codec import T,absolute,encode,feedback
from generalist_trajectory_data import pack,VIEWS,load
def subset(name):
    p=VIEWS[name]
    if name!='dense':p=p/'train'
    return {int(f.stem) for f in (p/'ready').glob('*.json')}
def main():
    torch.set_num_threads(2)
    by={int(r['episode']):r for r in manifest() if r['split']=='train'}
    q={k:subset(k) for k in VIEWS}
    print('Cache counts',[(k,len(v)) for k,v in q.items()],flush=True)
    for names in [('dense',),('edges',),('approach',),('dense','edges'),('edges','approach')]:
        ids=sorted(set.intersection(*(q[k] for k in names)))
        if not ids:
            print('pending',names)
            continue
        a=pack([by[i] for i in ids[:2]],names,device='cpu',check=True)
        x=a['context'];y=a['target'];p=a['feedback']
        for inc in [True,False]:
            u=encode(y,x,inc)
            pred=absolute(u,x,inc)
            assert (pred-y).abs().max()<5.e-7
        assert not feedback(x,p)[a['ix']==0].any()
        assert torch.isfinite(a['future']).all()
        print('Verified',names,ids[:2],len(y),len(y.unique(dim=0)),flush=True)
        del a
    d=pack([r for r in manifest() if r['split']=='dev'][:3],[],True,device='cpu',check=True)
    print('PASS, held episodes',len(d['ix']),flush=True)
if __name__=='__main__':main()
