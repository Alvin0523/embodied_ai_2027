"""Reproduce the per-shard query draws without loading or running the model."""
import hashlib
import numpy as np
import torch
from generalist_demo_training import read_cache,summary,read,save,OUT,STUDY


def draw(groups,seed,mode='actual'):
    rng=torch.Generator().manual_seed(seed)
    perm=torch.randperm(802,generator=rng).tolist()
    selected=[]
    digest=hashlib.sha256()
    for k in range(12):
        g=np.concatenate([groups[j] for j in perm[k::12]])
        n=len(g)
        ids=torch.arange(n)
        take=[ids]
        flags=g[:,5]
        event=(g[:,2]>=2)|(g[:,3]>=2)
        starts=(flags&2)>0
        motion=(flags&1)>0
        closed=(g[:,3]==1)&((flags&8)>0)
        opened=(g[:,3]==0)&((flags&8)>0)
        samples=[(event,n//12),(starts,n//12),(motion,n//12)]
        if mode=='no_extra_edge':samples=samples[1:]
        if mode=='replace':
            samples=[(closed,n//18),(opened,n//36)]+samples[1:]
        if mode=='extra':
            samples+=[(closed,n//9),(opened,n//18)]
        for m,amount in samples:
            pool=ids[torch.from_numpy(m)]
            if len(pool):take.append(pool[torch.randint(len(pool),(amount,),generator=rng)])
        all_ids=torch.cat(take)
        order=all_ids[torch.randperm(len(all_ids),generator=rng)]
        actual=torch.cat((order,order[:(-len(order))%24])).numpy()
        rows=g[actual]
        selected.append(rows)
        digest.update(rows[:,:2].astype(np.int64).tobytes())
    allrows=np.concatenate(selected)
    result=summary(allrows)
    result['draw']=digest.hexdigest()
    return result


def main():
    torch.set_num_threads(1)
    v3,union,base=read_cache()
    for name,values,mode in [('94795',v3,'actual'),('union_same_sampler',union,'actual'),
                              ('union_no_extra_edge',union,'no_extra_edge'),('union_replace',union,'replace'),
                              ('union_extra',union,'extra')]:
        base[name]=draw(values,2519,mode)
    save(OUT/'ratios.json',base)
    for n,v in base.items():print(n,v['n'],round(100*v['right_edges']/v['n'],2),v['right'],v['closed']['interior'],v.get('draw','')[:12])
    logs=[read(f) for f in sorted((STUDY/'94795').glob('[0-3]/summary.json'))]
    assert len(logs)==4 and all(v['examples']==base['94795']['n'] and v['draw']==base['94795']['draw'] for v in logs)
    print('PASS exact 94795 draw',base['94795']['draw'])
    save(OUT/'verified.json',dict(seed=2519,draw=base['94795']['draw'],models=[r['name'] for r in logs],samples=base['94795']['n']))


if __name__=='__main__':main()

