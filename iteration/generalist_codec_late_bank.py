"""CPU materialization of late-v1 expert visual starts. Reads only approved train episodes and existing frozen features."""
from pathlib import Path
import sys, hashlib, json, time, os
import torch
from generalist_data import manifest
from generalist_trajectory_data import files, load, T
from generalist_codec import encode
from night_start import allowed
ROOT=Path('out/recheck/generalist-render')
LATE=ROOT/'late-v1'
CLEAR=ROOT/'clearance-v1'
V2=ROOT/'targets-v2'
BANK=LATE/'bank'
VIEWS=['edges','approach','dense']
GROUPS=16
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,d):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def meta():
    paths=[LATE/'index.json',CLEAR/'index.json',V2/'index.json',CLEAR/'stats.pt',Path(__file__).resolve()]
    hashes={str(p):sha(p)for p in paths}
    headers={p:read(p/'index.json') for p in [LATE,CLEAR,V2]}
    assert all(len(m['records'])==216 for m in headers.values())
    assert headers[CLEAR]['stats_sha256']==hashes[str(CLEAR/'stats.pt')]
    assert all(sha(Path(path))==digest for path,digest in headers[LATE]['source'].items())
    by={p:{r['episode']:r for r in headers[p]['records']} for p in headers}
    assert set(by[LATE])==set(by[CLEAR])==set(by[V2])
    rows=[r for r in manifest() if r['split']=='train' and int(r['episode']) in by[LATE]]
    assert len(rows)==216 and len({r['action_hash']for r in rows})==216
    for row in rows:
        for k in by:
            m=by[k][int(row['episode'])]
            assert m['split']=='train' and m['action_hash']==row['action_hash']
    return headers,by,rows,hashes
def labels(row,by):
    i=int(row['episode'])
    sources=[]
    for root in (LATE,CLEAR,V2):
        meta=by[root][i]
        p=root/'train'/f'{i:03}.pt';assert sha(p)==meta['sha256']
        d=load(p)
        assert d['split']=='train' and d['action_hash']==row['action_hash'] and d['episode']==i
        sources.append(d)
    l,c,z=sources
    assert torch.equal(l['held'][:,1],c['support'])
    assert torch.equal(l['keep'],l['selected'].any(1)|l['retain']) and (l['keep']<=l['visual']).all()
    assert int(l['keep'].sum())==by[LATE][i]['balanced']
    assert tuple(c['leads'])==(0,16,48,112,240)
    assert tuple(z['leads'])==(4,16,48) and tuple(z['long_leads'])==(112,240,352)
    return l,c,z
def collect(rows,by):
    n=sum(by[LATE][int(row['episode'])]['balanced'] for row in rows)
    out={};seen={};picked={};expected={};k=0;last=None
    for row,p,a,name in files(rows,VIEWS):
        assert allowed(LATE) and allowed(BANK)
        i=int(row['episode'])
        if i!=last:
            last=i
            l,c,z=labels(row,by)
            d=load(T/'train'/f'{i:03}.pt')
            assert d['action_hash']==row['action_hash'] and d['split']=='train' and d['episode']==i
            seen[i]=set();picked[i]=set()
            expected[i]=[set(torch.where(l[key])[0].tolist())for key in ['visual','keep']]
        block=load(a);idx=block['ix']
        assert (block['episode']==i).all() and not block['dev'].any()
        assert (idx[1:]>idx[:-1]).all() and seen[i].isdisjoint(idx.tolist())
        seen[i].update(idx.tolist())
        choose,=torch.where(l['keep'][idx]);ix=idx[choose]
        if not len(choose):continue
        picked[i].update(ix.tolist())
        v=load(p)
        assert torch.equal(idx,v['ix']) and torch.equal(block['episode'],v['episode'])
        part={key:v[key][choose] for key in ('vl','image','att','state')}
        part.update({key:block[key][choose] for key in ('episode','ix','target','context','edge')})
        part.update(feedback=d['feedback'][ix],future=d['world'][ix],valid=d['mask'][ix])
        assert (part['image'].sum(1)==192).all()
        assert torch.equal(part['feedback'][:,16:19],part['context'][:,95:98])
        assert torch.equal(v['raw'][choose],part['context'][:,18:95])
        assert torch.allclose(encode(v['y'][choose]),part['target'],atol=1.e-6)
        assert torch.equal(z['mask'][ix].bool(),part['valid'].bool())
        # Match the existing training attachment, which replaces approximate motion
        # with measured world targets and zeros out out-of-range offsets.
        part['future']=z['world'][ix].to(part['future'].dtype)
        assert not part['future'][~part['valid'].bool()].any()
        part.update({key:l[key][ix]for key in ['retain','cohort','selected','held','face']})
        part.update(clearance=c['clearance'][ix],clearance_mask=c['mask'][ix],transfer_mask=c['transfer_mask'][ix])
        part.update(spatial=z['se2'][ix],interactive=z['interactive'][ix],observed=z['interactive_mask'][ix])
        part.update({key:z[key][ix]for key in ('long','long_mask','identity','identity_mask')})
        for key,value in part.items():
            if value.dtype.is_floating_point: assert torch.isfinite(value).all(),key
            if key not in out:out[key]=torch.empty((n,*value.shape[1:]),dtype=value.dtype)
            assert out[key].dtype==value.dtype and k+len(ix)<=n
            out[key][k:k+len(ix)].copy_(value)
        k+=len(ix)
    assert n==k and len(seen)==len(rows)
    for i in seen:
        assert [seen[i],picked[i]]==expected[i]
    assert (out['retain']|out['selected'].any(1)).all() and (out['selected']<=out['cohort']).all()
    return out
def main(check=False):
    torch.set_num_threads(2)
    assert __debug__ and allowed(LATE) and allowed(BANK)
    headers,by,rows,sources=meta();t0=time.time();receipts=[]
    if check:
        out=collect(rows[:1],by)
        print('Preflight',len(out['ix']),'queries, MiB per row',sum(v[0].nbytes for v in out.values())/2**20)
        print({k:[list(v.shape),str(v.dtype)]for k,v in out.items()});return
    BANK.mkdir(exist_ok=True)
    assert not (BANK/'index.json').exists()
    for k in range(GROUPS):
        group=rows[k::GROUPS]
        out=collect(group,by)
        path=BANK/f'{k:02}.pt'
        tmp=path.with_suffix('.tmp');torch.save(out,tmp);tmp.replace(path)
        item=dict(n=len(out['ix']),episodes=[int(r['episode']) for r in group],
             path=str(path),sha256=sha(path),size=path.stat().st_size,
             **{f:out[f].sum(0).tolist() for f in ('selected','cohort','retain','held','face','clearance_mask','transfer_mask')})
        receipts.append(item)
        print('Saved',k,'starts',item['n'],'elapsed',round(time.time()-t0,1),flush=True)
        del out
    totals={k:torch.tensor([item[k]for item in receipts]).sum(0).tolist() for k in ('n','selected','cohort','retain','held','face','clearance_mask','transfer_mask','size')}
    assert totals['n']==headers[LATE]['totals']['balanced']['rows']==15936
    assert totals['selected']==headers[LATE]['totals']['selected']['rows']
    assert totals['retain']==216*16
    assert all(digest==sha(Path(p)) for p,digest in sources.items())
    write(BANK/'index.json',dict(split='train',episodes=216,parts=receipts,files=sources,
       categories=headers[LATE]['categories'],faces=headers[LATE]['faces'],leads=headers[CLEAR]['leads'],channels=headers[CLEAR]['channels'],
       notes='Training only. All visual starts are disjoint within the bank. Overlap with prior training banks is possible. Never feed auxiliary labels to the actor.',**totals))
    print('PASS',totals,sha(BANK/'index.json'),flush=True)
if __name__=='__main__':
    assert sys.argv[1:]in ([],['--check'])
    main('--check' in sys.argv)

