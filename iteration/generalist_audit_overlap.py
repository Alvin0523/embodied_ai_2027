"""Quantify train-only overlap coverage and grip timing in disjoint visual caches."""
from pathlib import Path
import torch,hashlib,numpy as np
from generalist_audit import BASE,D,read,write,require
from generalist_audit_v3 import CACHE,TRACK,unpack,digest_file

OUTPUT=D/'balance-train.npz'
ROOTS={'edges':BASE/'night-generalist-edges/train','approach':BASE/'night-generalist-approach/train',
       'dense':BASE/'night-generalist-dense'}
INDEX={k:v/('coverage.json' if k=='dense' else 'index.json') for k,v in ROOTS.items()}
FIELDS=('episode','ix','part','moving','start','right','edge','switch','closed','opened','before','future',
        'right_constant','prior_valid','from_closed','jaw','past_right')
def corpus():
    catalog={k:{r['episode']:r for r in read(p)['episodes']}for k,p in INDEX.items()}
    data=[]
    missing=[]
    for row in read(CACHE/'manifest.json'):
        if row['split']!='train':continue
        i=int(row['episode'])
        f=f'{i:03}.pt'
        old=unpack(TRACK/'train'/f)
        assert old['split']=='train' and old['episode']==i and old['action_hash']==row['action_hash']
        prev=old['feedback']
        parts=[unpack(CACHE/f)]
        origin=not parts[0]['context'][0,18:95].any()
        assert origin==(i in catalog['approach'])
        labels=[0]
        for j,(name,path) in enumerate(ROOTS.items(),1):
            if i not in catalog[name]:
                assert name=='approach'
                continue
            r=catalog[name][i]
            assert r['split']=='train' and r['action_hash']==row['action_hash']
            if not r['new_windows']:continue
            if name=='dense' and not (path/'ready'/f'{i:03}.json').is_file():
                from generalist_dense import starts
                from generalist_data import history
                from generalist_codec import encode
                from ground_data import load
                missing.append(i)
                ix=torch.from_numpy(starts(parts[0]['ix'].numpy(),len(prev))[0])
                _,cmd,raw=load(i)
                assert hashlib.sha256(cmd.tobytes()).hexdigest()==row['action_hash']
                q=torch.from_numpy(raw);a=torch.from_numpy(cmd)
                events=(a[1:,14:16].sign()!=a[:-1,14:16].sign()).any(1).nonzero().flatten()+1
                edge=(ix[:,None]-events[None]).abs().min(1).values<=16
                z=dict(ix=ix,target=encode(a[ix[:,None]+torch.arange(16)]),context=history(q,a,ix),episode=torch.full_like(ix,i),dev=torch.zeros_like(ix,dtype=torch.bool),edge=edge)
            else:z=unpack(path/'aligned-v1'/f)
            if name=='dense':
                assert hashlib.sha256(z['ix'].numpy().astype('<i8').tobytes()).hexdigest()==r['added_sha']
            else:assert z['ix'].tolist()==r['indices']
            parts.append(z)
            labels.append(j)
        e,t,c,y,edge=[torch.cat([p[key]for p in parts]) for key in ('episode','ix','context','target','edge')]
        assert (e==i).all() and not any(p['dev'].any() for p in parts)
        part=torch.cat([torch.full_like(z['ix'],label) for z,label in zip(parts,labels)])
        require(len(t.unique())==len(t),'overlapping cache starts in '+str(i))
        assert torch.equal(prev[t,16:],c[:,95:98])
        assert torch.equal(-prev[t[:,None]+torch.arange(1,16),14:16],y[:,:15,21:23])
        assert int(t.max())+16==len(prev)
        assert torch.all(t.sort().values.diff()<=16)
        sign=y[:,:,22]>0
        motion=(y[:,3,:6]-y[:,0,:6]).norm(dim=1)>.005
        start=t<=160 if origin else torch.zeros_like(t,dtype=torch.bool)
        sw=(prev[t[:,None]+torch.arange(5),14:16].diff(dim=1).abs()>1).any(dim=(1,2))
        previous=(prev[(t[:,None]+torch.arange(-11,1)).clamp_min(0),15]<0)
        chain=torch.cat([previous,sign],1)
        before=previous.all(dim=1)|(~previous).all(dim=1)
        constant=sign.all(1)|(~sign).all(1)
        valid=t>=12
        closed=valid&chain.all(1)
        opened=valid&(~chain).all(1)
        # Label-only quantities, never used as policy input.
        metrics=[e,t,part,motion,start,sign[:,0],edge,sw,closed,opened,before,constant,
                (previous[:,-1,None]==sign[:,:4]).all(1),valid,previous[:,-1],c[:,87]>1.,previous[:,0]]
        data.append(torch.stack([v.long() for v in metrics],dim=1).numpy())
        if len(data)%200==0:print('verified',len(data),flush=True)
    assert len(data)==802 and sum(map(len,data))==366173
    np.savez(OUTPUT,fields=np.asarray(FIELDS),samples=np.vstack(data),unpublished=np.asarray(missing))
    return data
def describe(data):
    def subset(i):return FIELDS.index(i)
    counts={}
    for lag in (1,2,4,8,12):
        pairs=[]
        for chunk in data:
            ix=chunk[:,1]
            rank=ix.argsort()
            pos=np.searchsorted(ix[rank],ix+lag).clip(max=len(ix)-1)
            j=rank[pos]
            hit=ix[j]==ix+lag
            pairs.append(np.stack([chunk[hit],chunk[j[hit]]],axis=1))
        z=np.concatenate(pairs)
        steady=(z[:,:,8:10].sum(1)==2).any(1)
        common=z[:,:,subset('right_constant')].all(1)
        same=z[:,:,subset('future')].all(1)
        grid=z[:,0,1]%4==0
        counts[lag]=dict(n=len(z),episode_count=len(np.unique(z[:,0,0])),
          no_right_switch_both_prefix=int(common.sum()),both_horizon_steady=int(same.sum()),both_stable=int(steady.sum()),
          double_stable_on_grid=int((steady&grid).sum()),
          stable_closed=int(z[:,:,subset('closed')].all(1).sum()),stable_open=int(z[:,:,subset('opened')].all(1).sum()),
          stable_episodes=len(np.unique(z[steady,0,0])),
          by_origin=np.bincount((z[steady,0,2]*4+z[steady,1,2]),minlength=16).reshape(4,4).tolist())
    z=np.concatenate(data)
    with np.load(OUTPUT) as f:missing=f['unpublished'].tolist()
    result=dict(estimated_until_ready=missing,rows=len(z),sources=np.bincount(z[:,2]).tolist(),counts=counts,
        stable_open=int(z[:,9].sum()),stable_closed=int(z[:,8].sum()),
        data_sha=digest_file(OUTPUT),manifest={str(p):digest_file(p)for p in [CACHE/'manifest.json',*INDEX.values()]})
    write('balance-overlap.json',result)
    print(result['sources'],result['stable_open'],result['stable_closed'],counts[4])
if __name__=='__main__':
    torch.set_num_threads(1)
    describe(corpus())
