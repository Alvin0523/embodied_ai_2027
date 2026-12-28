"""Independently reproduce 94515 sampling, split and target moments without running a model."""
from pathlib import Path
import csv,hashlib,json
import torch,numpy as np
from generalist_audit import BASE,D,write,read,sha,require,checkpoint

CACHE=BASE/'generalist/aligned-v1'
LANE=BASE/'night-generalist-fit'


def unpack(file):
    return torch.load(file,weights_only=True,map_location='cpu',mmap=True)


def cache():
    manifest=read(CACHE/'manifest.json')
    raw=list(csv.DictReader(open('out/anchor-check/manifest.csv')))
    assert manifest==[{k:r[k] for k in ('episode','split','batch','action_hash')}
                for r in raw if r['split'] in ('train','dev')]
    buckets={s:{r['action_hash'] for r in raw if r['split']==s} for s in ('train','dev','test')}
    assert len(buckets['train'])==802 and not buckets['train']&(buckets['dev']|buckets['test'])
    train=[]
    dev=[]
    for r in manifest:
        n=int(r['episode'])
        meta=unpack(CACHE/f'{n:03}.pt')
        assert (meta['episode']==n).all() and (meta['dev']==(r['split']=='dev')).all()
        assert meta['ix'][0]==0 and (meta['ix'][1:]>meta['ix'][:-1]).all()
        assert not meta['context'][0,95:].any()
        assert meta['target'].shape[1:]==(16,24) and meta['context'].shape[1]==490
        assert not meta['target'][:,:,23].abs().max()>1.e-6
        (train if r['split']=='train' else dev).append(meta)
    assert (len(train),len(dev))==(802,49)
    gt=unpack(CACHE/'stats.pt')
    delta={}
    for k,m,s,minimum in [('target','mu','sd',.012),('context','hm','hs',.02),('future','fm','fs',.025)]:
        block=torch.cat([row[k][row['valid']] if k=='future' else row[k] for row in train])
        x=block.view(-1,block.shape[-1])
        mean=x.mean(0)
        scale=x.std(0).clamp_min(minimum)
        if k=='target':
            mean[21:]=0.;scale[21:]=1.
        for key,computed in ((m,mean),(s,scale)):
            delta[key]=float(abs(computed-gt[key]).max())
            assert delta[key]<3.e-6
    return train,dev,delta


def calls(train,seed,batch):
    rng=torch.Generator().manual_seed(seed)
    order=torch.randperm(len(train),generator=rng).tolist()
    rolling=hashlib.sha256()
    data={}
    episodes=set()
    windows=draws=0
    for j in range(12):
        block=[train[k] for k in order[j::12]]
        epi,ix,edge,y=[torch.cat([r[field] for r in block]) for field in ('episode','ix','edge','target')]
        assert not episodes.intersection(epi.unique().tolist())
        episodes.update(epi.unique().tolist())
        n=len(ix)
        sample=[torch.arange(n)]
        for selection in [edge,(y[:,0,18:21].norm(dim=-1)>.04)]:
            group=selection.nonzero().flatten()
            if len(group):
                sample.append(group[torch.randint(len(group),(n//8,),generator=rng)])
        sample=torch.cat(sample)
        sample=sample[torch.randperm(len(sample),generator=rng)]
        sample=torch.cat([sample,sample[:(-len(sample))%batch]])
        assert len(sample.unique())==n
        rolling.update(torch.stack([epi[sample],ix[sample]],dim=1).numpy().tobytes())
        windows+=n
        draws+=len(sample)
        data[str(j+1)]=dict(episodes=len(episodes),windows=windows,examples=draws,
                        step=draws//batch,draw=rolling.hexdigest())
    assert windows==165913 and len(episodes)==802
    return data


def coverage(rows):
    edge,ix,y=[torch.cat([r[k] for r in rows]) for k in ('edge','ix','target')]
    bands={'start':ix==0,'approach':ix<=160,'edge':edge,'later':ix>=1000,
           'late_edge':edge&(ix>=1000),'all':ix>=0}
    report={}
    for name,mask in bands.items():
        selected=y[mask,:4]
        report[name]=dict(n=len(selected),first_left_close=float((selected[:,:,21]>0).float().mean()),
             first_right_close=float((selected[:,:,22]>0).float().mean()),
             moving=float((selected[:,:,18:21].norm(dim=-1)>.04).float().mean()))
    return report


def check_cards(schedules):
    plan=read(LANE/'plan.json')
    job=(LANE/'job.id').read_text().strip()
    cards={}
    checks={}
    for i,spec in enumerate(plan):
        folder=LANE/job/str(i)
        if not (folder/'progress.json').exists():continue
        state=read(folder/'progress.json')
        assert state['name']==spec['name'] and state['source']==spec['source']
        want=schedules[str(spec['seed'])][str(state['shards_done'])]
        assert all(state[k]==v for k,v in want.items()),(i,state,want)
        cards[str(i)]=dict(name=state['name'],checked_through=state['shards_done'],examples=state['examples'])
        for shard in (3,6,12):
            if shard>state['shards_done']:continue
            path=folder/f'epoch-1-shard-{shard}.pt'
            ref=schedules[str(spec['seed'])][str(shard)]
            checks[f'{i}-{shard}']=checkpoint(path,ref)
            trainchecks=read(path.with_suffix('.json'))
            assert trainchecks['shards_done']==shard and trainchecks['epochs_completed']==(1 if shard==12 else 0)
            assert all(v['n']>0 for v in trainchecks['dev'].values())
        if (folder/'summary.json').exists() and state['shards_done']==12:
            summary=read(folder/'summary.json')
            assert all(summary[k]==v for k,v in state.items())
    return dict(job=job,cards=cards,checkpoints=checks)


def main():
    torch.set_num_threads(1)
    cached=D/'draws.json'
    plan=read(LANE/'plan.json')
    if cached.exists():
        data=read(cached)
        assert data['plan_sha']==sha((LANE/'plan.json').read_bytes())
    else:
        train,dev,delta=cache()
        print('Verified episode folds and moments',delta)
        combos=sorted(set((s['seed'],s['batch'],s['epochs']) for s in plan))
        assert all(b==24 and e==1 for _,b,e in combos)
        schedules={str(seed):calls(train,seed,b) for seed,b,_ in combos}
        data=dict(plan_sha=sha((LANE/'plan.json').read_bytes()),schedules=schedules,moments_delta=delta,
            train=coverage(train),development=coverage(dev),validation_slice=coverage([
            {k:r[k][::10] for k in ('target','ix','edge')} for r in dev]))
        write('draws.json',data)
    probe=check_cards(data['schedules'])
    write('draws-checked.json',probe)
    print('Training samples',[(k,v['12']['examples']) for k,v in data['schedules'].items()])
    print('Compared',probe['cards'],'checkpoints',len(probe['checkpoints']))


if __name__=='__main__':
    main()

