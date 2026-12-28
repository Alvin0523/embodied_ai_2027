"""Offline v18 build, preserving every already measured v15 target and its query index."""
import argparse,json,sys,time
import torch
from collections import Counter
from pathlib import Path
import generalist_codec_expand as stage
import generalist_codec_expand_lock as lock
from generalist_codec_expand_sources import ROOT,read,sha,load,allowed
from generalist_codec_recover_check import Overlay,PILOT

RECOVERY=ROOT/'recover-tree-batch'
PRIOR={'bar':'6175908b9765f4e88c1ef419675e17430f3df3b652a28af6ea041ca1f123437d',
       'sync':'09a779af6c9c29200455211aea4f4ebabc158e89e4cf1248166553e2cd8aba06'}
VERSION='v18'
SUBDIR=RECOVERY/'snapshot-build'

def read_prior():
    prior={}
    for kind,digest in PRIOR.items():
        folder=ROOT/f'{kind}-v15';index=folder/'index.json'
        assert sha(index)==digest
        d=read(index)
        assert sha(folder/'stats.pt')==d['stats_sha256'] and d['split']=='train' and d['count']==732
        prior[kind]={r['episode']:r for r in d['records']}
    assert set(prior['sync'])==set(prior['bar'])
    return prior

def compare(prior,ds,i):
    if i not in prior['sync']:
        assert i in ds.paths
        return
    for kind,src in (('sync',stage.SYNC2),('bar',stage.BAR2)):
        before=ROOT/f'{kind}-v15'/f'train/{i:03}.pt'
        assert sha(before)==prior[kind][i]['sha256']
        old=load(before);new=load(stage.files(src,i)[0])
        if kind=='sync' or i not in ds.paths:
            stage.close(old,new)
        else:
            assert not old['fixture_valid'][old['approach_mask']].any()
            assert new['fixture_valid'].all() and new['bar_mask'].any() and new['offset_mask'].any()
            keys=('episode','action_hash','split','frames','measured','ix','onset','mid','stop','stable_tick',
                  'approach_mask','pad','pad_mask','wrist','wrist_mask','proprio_valid')
            stage.close({k:old[k]for k in keys},new)

def completed(folder):
    index=read(folder/'plan.json')
    proof=read(folder/'completed.json')
    assert index['cap']==30_000_000_000 and index['workers']==3 and index['split']=='train'
    assert all(sha(Path(k))==v for k,v in index['pinned'].items())
    reports=proof['reports'];progress=proof['progress']
    assert progress['total']==progress['processed']==len(reports)==len(index['ids'])==329
    assert set(r['episode']for r in reports)==set(index['ids'])
    spent=0
    for line in (folder/'requests.jsonl').read_text().splitlines():
        v=json.loads(line)
        assert 0<v['bytes']<=64*1024**2 and v['episode']in index['ids']
        spent+=v['bytes']
        assert v['cumulative']==spent
    assert spent==progress['bytes']==sum(r['bytes'] for r in reports)<=index['cap']
    done={r['episode']for r in reports if r['result'] in ('new','upgraded')}
    return done,spent

def retried(folder,proved,spent):
    failed=set(read(RECOVERY/'plan.json')['ids'])-proved
    if not failed and not folder.exists():return set(),spent
    m=read(folder/'plan.json');stamp=read(folder/'completed.json')
    assert set(m['ids'])==failed and m['prior']==spent and m['cap']+spent==30_000_000_000
    assert m['split']=='train' and m['workers']==3 and m['revision']==read(RECOVERY/'plan.json')['revision']
    assert all(sha(Path(k))==v for k,v in m['pinned'].items())
    reports=stamp['reports'];progress=stamp['progress'];assert len(reports)==len(failed)
    assert progress['processed']==progress['total']==len(failed) and {r['episode']for r in reports}==failed
    bytes_used=0
    if reports:
        for line in (folder/'requests.jsonl').read_text().splitlines():
            rec=json.loads(line);assert rec['episode']in failed and 0<rec['bytes']<=64*1024**2
            bytes_used+=rec['bytes'];assert rec['cumulative']==bytes_used
    assert bytes_used==progress['bytes']==sum(r['bytes'] for r in reports)<=m['cap']
    assert progress['combined']==spent+bytes_used
    return {r['episode']for r in reports if r['result']in ('new','upgraded')},spent+bytes_used

def package(ds,prior,proof,codes,version):
    ids=ds.available()
    assert set(ids)==set(prior['bar'])|set(ds.paths) and set(ids).issubset(ds.rows)
    assert set(ds.paths)&set(prior['bar'])<={i for i,v in prior['bar'].items()if v['missing_fixture']>0}
    assert allowed(SUBDIR)
    for b in (stage.SYNC2,stage.BAR2):
        for k in ('train','ready'):(b/k).mkdir(exist_ok=True,parents=True)
    start=time.monotonic();errors=[]
    for j,i in enumerate(ids):
        try:
            assert allowed(SUBDIR)
            stage.stage(ds,i,codes)
            compare(prior,ds,i)
        except Exception as err:
            import traceback
            errors.append(i)
            print('Invalid',i,type(err).__name__,str(err)[:100],flush=True)
            if len(errors)<=4:traceback.print_exc()
        if (j+1)%100==0 or j==len(ids)-1:
            print('Staged',j+1,'of',len(ids),'elapsed',round(time.monotonic()-start,1),'failed',len(errors),flush=True)
    assert not errors,errors
    assert lock.rows(ds)==ids and ds.available()==ids
    s,b,ss,bs=lock.verify(ds,ids,version)
    old=read(ROOT/'bar-v15/index.json')
    difference=dict(episodes=b['count']-old['count'],queries=b['queries']-old['queries'],
        valid_counts_per_side={k:v[0]-old['valid_counts'][k][0]for k,v in b['valid_counts'].items()},
        active=b['active_valid']-old['active_valid'],style=b['style_valid']-old['style_valid'],
        missing_fixture_restored=old['ignored_missing_fixture']-b['ignored_missing_fixture'])
    used=dict(sets=proof,prior_sha256=PRIOR,overlays=sorted(ds.paths),
              remaining_unmeasured=sorted(set(ds.rows)-set(ids)),
              remaining_partial_fixture=sorted(r['episode']for r in b['records']if r['missing_fixture']>0),
              retained_v15_rows=len(prior['sync']),vs_v15=difference)
    s['recovery']=b['recovery']=used
    for item in (s,b):
        item['source_code_sha256']=codes['generalist_codec_recover_snapshot']
        assert item['count']==len(ids) and item['queries']==sum(ds.sync[i]['starts']for i in ids)
    assert not any(r['missing_fixture'] for r in b['records']if r['episode'] in ds.paths)
    print('Verified',s['count'],s['queries'],'per side',b['valid_counts'],'style',b['style_counts'],
          'attribution',b['attribution'],'pads max error',b['max_pad_error'],'vs v15',difference,flush=True)
    return s,b,ss,bs

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    assert __debug__ and allowed(SUBDIR)
    assert not any((ROOT/f'{kind}-{VERSION}').exists()for kind in ('bar','sync'))
    prior=read_prior()
    proved,spent=completed(RECOVERY)
    pilot={r['episode']for r in read(PILOT/'verified-11.json')}
    assert len(pilot)==11 and not pilot.intersection(proved)
    retry=RECOVERY/'retry'
    more,spent=retried(retry,proved,spent)
    ds=Overlay([PILOT,RECOVERY,retry])
    assert set(ds.paths)==pilot|proved|more and not (proved&more)
    print('Building from',len(ds.available()),'verified training episodes',len(ds.paths),'fresh measurements',flush=True)
    proof={str(p):sha(p) for p in (RECOVERY/'plan.json',RECOVERY/'completed.json',PILOT/'verified-11.json')}
    if retry.exists():
        proof.update({str(p):sha(p)for p in (retry/'plan.json',retry/'completed.json')})
    base=stage.provenance()
    base.update({name:sha(Path(__file__).with_name(name+'.py')) for name in (
         'generalist_codec_recover_check','generalist_codec_recover_snapshot','generalist_codec_recover_tree',
         'generalist_codec_recover_batch','generalist_codec_recover_pilot','generalist_codec_recover_retry')})
    # Only these process-local output paths and the local provenance callback differ from
    # the proven v2 builder. No prior stage file is rewritten or hard-linked here.
    stage.SYNC2=lock.SYNC2=SUBDIR/'sync'
    stage.BAR2=lock.BAR2=SUBDIR/'bar'
    lock.provenance=lambda:dict(base)
    s,b,ss,bs=package(ds,prior,proof,base,VERSION)
    assert all(sha(Path(path))==v for path,v in proof.items()) and read_prior()==prior
    if args.publish:
        lock.snapshot(VERSION,s,b,ss,bs)
        results=dict(episodes=s['count'],queries=s['queries'],valid_counts=b['valid_counts'],versus_v15=b['recovery']['vs_v15'],
                       recovery_bytes=spent,style_counts=b['style_counts'],active=b['active_valid'],style=b['style_valid'])
        for name in ('sync','bar'):
            dest=ROOT/f'{name}-{VERSION}'
            index=read(dest/'index.json')
            assert sha(dest/'stats.pt')==index['stats_sha256']
            assert all(sha(dest/f"train/{r['episode']:03}.pt")==r['sha256'] for r in index['records'])
            results[name]=dict(path=str(dest),index_sha256=sha(dest/'index.json'),stats_sha256=index['stats_sha256'])
        assert read(ROOT/f'bar-{VERSION}/index.json')['sync_index_sha256']==results['sync']['index_sha256']
        assert read_prior()==prior
        with (SUBDIR/'verified.json').open('x')as f:json.dump(results,f,indent=2)
        print('Published',results,flush=True)
if __name__=='__main__':main()
