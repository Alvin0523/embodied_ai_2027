"""Training-only stratified materialization. No visual re-encoding, no evaluation data."""
from pathlib import Path
import hashlib,json,os,time,torch
import numpy as np
from generalist_data import manifest,ROOT
from generalist_balance_rows import tags
from generalist_trajectory_data import load,read,files,T
from generalist_codec import encode
from night_start import allowed
OPEN=ROOT.parent/'generalist-render'/'opening-v1'
BANK=ROOT/'opening-bank-v2'
VIEWS=['edges','approach','dense']
SHA='b249d33263aaa4a85c8249560b5d2f093b39c846c35dbec4612bd34ef4ca85e4'
LEADS=(0,4,8,12,15,48)
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def pick(ix,k,rng):
    if len(ix)<=k:return ix
    # Spread the sample across query times, one random draw per stratum.
    cuts=np.arange(k+1)*len(ix)//k
    ret=ix[rng.integers(cuts[:-1],cuts[1:])]
    assert len(np.unique(ret))==k
    return ret
def subset(v,z,i):
    rng=np.random.default_rng(148326+i)
    ticks=np.sort(v[:,1].astype(np.int64))
    keep=pick(ticks,16,rng)
    chosen=ticks[z['approach_mask'].numpy()[ticks]]
    close=chosen[(chosen>=z['onset']-68)&(chosen<=z['onset']+52)]
    early=np.unique(np.concatenate([pick(chosen,18,rng),pick(close,14,rng),chosen[:1]]))
    near=np.intersect1d(early,close)
    return np.union1d(keep,early),keep,early,near
def collect(rows,tab,meta):
    plan={}
    for r in rows:
        i=int(r['episode'])
        rec=meta[i]
        path=OPEN/'train'/f'{i:03}.pt'
        assert r['split']==rec['split']=='train' and sha(path)==rec['sha256']
        z=load(path)
        assert z['split']=='train' and z['episode']==i and z['action_hash']==r['action_hash']==rec['action_hash']
        assert z['style']==rec['style'] and z['measured']==rec['measured']
        plan[i]=(z,*subset(tab[i],z,i))
    total=sum(len(v[1]) for v in plan.values())
    out={};k=0
    seen={i:set() for i in plan}
    last=None
    for row,p,a,name in files(rows,VIEWS):
        i=int(row['episode'])
        if i!=last:
            last=i
            d=load(T/'train'/f'{i:03}.pt')
            assert d['action_hash']==row['action_hash'] and d['split']=='train' and d['episode']==i
        z,chosen,keep,early,near=plan[i]
        meta=load(a)
        idx=meta['ix']
        assert (meta['episode']==i).all() and not meta['dev'].any()
        assert not seen[i].intersection(idx.tolist()) and (idx[1:]>idx[:-1]).all()
        seen[i].update(idx.tolist())
        j,=torch.where(torch.isin(idx,torch.from_numpy(chosen)))
        if not len(j):continue
        v=load(p)
        assert torch.equal(idx,v['ix']) and torch.equal(meta['episode'],v['episode'])
        ix=idx[j]
        part={key:v[key][j] for key in ('vl','image','att','state')}
        part.update({key:meta[key][j] for key in ('episode','ix','target','context','edge')})
        part.update(future=d['world'][ix],valid=d['mask'][ix],feedback=d['feedback'][ix])
        assert (part['image'].sum(1)==192).all()
        assert torch.equal(part['feedback'][:,16:19],part['context'][:,95:98])
        assert torch.equal(v['raw'][j],part['context'][:,18:95])
        assert torch.allclose(encode(v['y'][j]),part['target'],atol=1.e-6)
        assert torch.isfinite(part['vl']).all()
        for name,mask in [('keep',keep),('early',early),('near',near)]:
            part[name]=torch.isin(ix,torch.from_numpy(mask))
        part['style']=torch.full_like(ix,z['style'])
        part['exact']=torch.full((len(ix),),z['measured'],dtype=torch.bool)
        h=ix[:,None]+torch.tensor(LEADS)
        valid=h<len(z['pads'])
        h=h.clamp_max(len(z['pads'])-1)
        mask=z['pad_mask'][h]&valid[:,:,None]
        part['gap']=torch.where(mask[:,:,:,None],z['pads'][h],0.)
        part['gap_mask']=mask
        assert torch.isfinite(part['gap']).all()
        for key,value in part.items():
            if key not in out:out[key]=torch.empty((total,*value.shape[1:]),dtype=value.dtype)
            assert out[key].dtype==value.dtype and k+len(ix)<=total
            out[key][k:k+len(ix)].copy_(value)
        k+=len(ix)
    assert k==total
    for i in plan:
        assert seen[i]==set(tab[i][:,1].tolist())
        pick=out['episode']==i
        assert sorted(out['ix'][pick].tolist())==plan[i][1].tolist()
        assert int(out['keep'][pick].sum())==16
    assert not (out['near']&~out['early']).any()
    assert not (out['gap_mask']&~out['exact'][:,None,None]).any()
    return out
def main():
    torch.set_num_threads(3)
    assert allowed(ROOT) and sha(OPEN/'index.json')==SHA
    m=read(OPEN/'index.json')
    assert m['split']=='train' and m['count']==802 and m['measured']==216 and sha(OPEN/'stats.pt')==m['stats_sha256']
    tab=tags();meta={r['episode']:r for r in m['records']}
    rows=[r for r in manifest() if r['split']=='train']
    assert len(rows)==802 and set(tab)==set(meta)=={int(r['episode']) for r in rows}
    BANK.mkdir(exist_ok=True)
    assert not (BANK/'index.json').exists()
    receipts=[];start=time.time()
    for k in range(16):
        assert allowed(ROOT)
        group=rows[k::16]
        out=collect(group,tab,meta)
        path=BANK/f'{k:02}.pt'
        tmp=path.with_suffix('.tmp')
        torch.save(out,tmp)
        tmp.replace(path)
        totals={name:int(out[name].sum()) for name in ('keep','early','near','exact','gap_mask')}
        info=dict(n=len(out['episode']),episodes=[int(r['episode']) for r in group],path=str(path),sha256=sha(path),**totals)
        receipts.append(info)
        print(k,info['n'],totals,round(time.time()-start,1),flush=True)
        del out
    totals={key:sum(r[key] for r in receipts)for key in ['n','keep','early','near','exact','gap_mask']}
    assert totals['keep']==16*802 and 12832<totals['n']<35000
    src={str(p):sha(p)for p in [Path(__file__).resolve(),OPEN/'index.json',OPEN/'stats.pt']}
    m=dict(split='train',episodes=802,measured=216,known=637,source_queries=366173,leads=LEADS,parts=receipts,files=src,**totals)
    p=BANK/'index.tmp';p.write_text(json.dumps(m,indent=2));p.replace(BANK/'index.json')
    print('PASS',totals,flush=True)
if __name__=='__main__':main()
