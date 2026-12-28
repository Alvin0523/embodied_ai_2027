"""Stage verified measured training targets. No index is made visible by this command."""
from generalist_codec_expand_labels import *
from generalist_codec_sync_data import published, emit
from collections import Counter
import argparse,time,traceback

def provenance():
    p=Path(__file__)
    names=['generalist_codec_expand','generalist_codec_expand_sources','generalist_codec_expand_labels',
           'generalist_codec_bar','generalist_codec_open','generalist_codec_open_clear','generalist_codec_intent',
           'generalist_codec_sync_data','geometry']
    return {name:sha(p.with_name(name+'.py'))for name in names}

def files(base,i):
    return base/'train'/f'{i:03}.pt',base/'ready'/f'{i:03}.json'

def ready(ds,i,codes,verify=True):
    out=[]
    for base in (SYNC2,BAR2):
        data,done=files(base,i)
        if not done.is_file():
            return None
        rec=read(done)
        assert rec['episode']==i and rec['action_hash']==ds.rows[i]['action_hash']
        assert rec['code_hashes']==codes and rec['split']=='train' and rec['measured'] is True
        assert data.is_file() and (not verify or sha(data)==rec['sha256'])
        out.append(rec)
    first,second=out
    assert second['sync_sha256']==first['sha256'] and first['ix_sha256']==second['index_sha256']
    assert first['source']==second['source']==ds.source(i,verify=False)[2]
    return first,second

def stage(ds,i,codes):
    out=ready(ds,i,codes)
    if out:
        return out,False
    sync,sm,bar,bm=build(ds,i)
    for base,entry,record in [(SYNC2,sync,sm),(BAR2,bar,bm)]:
        path,done=files(base,i)
        if done.exists():
            prior=read(done)
            assert prior['code_hashes']==codes and prior['source']==record['source']
            assert prior['sha256']==sha(path)
            close(entry,load(path))
            digest=prior['sha256']
        else:
            digest=published(path,entry)
            close(entry,load(path))
            record.update(sha256=digest,code_hashes=codes,source_sha256=codes['generalist_codec_expand_labels'])
            emit(done,record)
        if base==SYNC2:
            bm['sync_sha256']=digest
    return ready(ds,i,codes),True

def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ids',type=int,nargs='+')
    parser.add_argument('--check',action='store_true',help='Read, reconstruct, and verify without staging')
    parser.add_argument('--old',action='store_true',help='Verify old cohort only')
    args=parser.parse_args()
    torch.set_num_threads(1)
    ds=Dataset();codes=provenance()
    eligible=ds.available()
    selected=sorted(ds.old) if args.old else (sorted(set(args.ids)) if args.ids else eligible)
    assert all(i in eligible for i in selected)
    if not args.check:
        for base in (BAR2,SYNC2):
            assert allowed(base) and not (base/'index.json').exists()
            for key in ('ready','train'):
                (base/key).mkdir(exist_ok=True,parents=True)
    print('Snapshot',len(selected),'available',len(eligible),'check only',args.check,flush=True)
    start=time.monotonic();fresh=0;errors=[];counts=Counter();styles=Counter();reduced=0;totals=Counter()
    for j,i in enumerate(selected):
        try:
            if args.check:
                _,s,_,b=build(ds,i)
            else:
                (s,b),is_new=stage(ds,i,codes)
                fresh+=int(is_new)
            counts[b['contact']['reason']]+=1;styles[(b['active'],b['style'])]+=1
            reduced+=int(s['source']['reduced'])
            totals.update({k:b[k]for k in ('starts','pad_count','offset_count','missing_fixture')})
        except Exception:
            errors.append(i)
            print('FAILED',i,flush=True)
            if len(errors)<=5:traceback.print_exc()
        if (j+1)%100==0:print('staged',j+1,'new',fresh,'seconds',round(time.monotonic()-start,1),flush=True)
    print('Verified',sum(counts.values()),'new',fresh,'reduced',reduced,'seconds',round(time.monotonic()-start,1),
          'available now',len(ds.available()),counts,styles,totals,'failed',errors,flush=True)
    assert not errors,errors
if __name__=='__main__':
    run()
