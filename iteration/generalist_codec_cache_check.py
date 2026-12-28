"""Independent training-index and published artifact checks for supplemental GR00T caches.

Read-only with respect to workers. Can run during extraction. Only reads committed
episode markers. Pass --hash to re-read and verify all committed feature content.
"""
from pathlib import Path
import json,sys
import numpy as np
import torch
import generalist_dense as dense
import generalist_edges as edges
import generalist_approach as approach
from generalist_codec import encode
from generalist_codec_audit import save

def check(module,split,hashes):
    root=module.ROOT
    job=(root/'job.id').read_text().strip()
    if module is dense:
        plan,_,rs,stamp=dense.load_plan()
        ready=dense.READY
        def path(i):return dense.filepaths(i)
    else:
        plan,rs,stamp=module.verify_plan(split)
        ready=module.area(split)/'ready'
        def path(i):return module.paths(i,split)
    selected=[p for p in plan if p.get('split','train')==split]
    expect=sum(p['new_windows'] for p in selected)
    owners={i:j for j,p in enumerate(plan) if p.get('split','train')==split for i in p['episodes']}
    assert set(rs)==set(owners)
    ids={int(p.stem) for p in ready.glob('*.json')}
    assert ids.issubset(rs)
    counts={};cos=[];pts=[];raw=0
    for i in sorted(ids):
        rec=rs[i]
        vf,af,marker=path(i)
        meta=dense.read(marker)
        assert int(meta['episode'])==i and meta['partition']==owners[i]
        assert module.done(rec,stamp,verify=hashes)
        cos.extend(meta['all_tokens_cosine']+meta['image_tokens_cosine'])
        pts.append(meta['max_pts_frames'])
        if meta.get('rgb_witness_match') or meta.get('raw_witnesses_equal'):raw+=1
        v,d=dense.cached(vf),dense.cached(af)
        old=dense.cached(dense.D/f'{i:03}.pt')
        assert bool(d['dev'].all())==(split=='dev') and (d['dev']==(split=='dev')).all()
        assert d['ix'][0]>=0 and d['ix'][-1]+16<=rec['frames'] and (d['ix'][1:]>d['ix'][:-1]).all()
        assert not torch.isin(d['ix'],old['ix']).any()
        assert torch.equal(v['raw'],d['context'][:,18:95]) and torch.equal(encode(v['y']),d['target'])
        assert (v['image'].sum(1)==192).all() and torch.isfinite(v['state']).all()
        assert v['state'].shape==(len(d['ix']),132)
        assert torch.isfinite(d['context']).all() and torch.isfinite(d['future']).all()
        if module is dense:
            combined=torch.cat([old['ix'],d['ix']]).sort().values
            assert combined[0]==0 and combined[-1]+16==rec['frames'] and combined.diff().max()<=16
        if module is edges:assert d['edge'].all()
        if module is approach:assert not old['context'][0,18:95].any()
        counts[i]=len(d['ix'])
    summaries=[]
    for p in selected:
        k=p['partition']
        s=root/job/str(k)/'summary.json'
        if s.is_file():
            info=dense.read(s)
            assert info['verified'] and p['new_windows']==info['windows']
            assert set(info['episodes'])==set(p['episodes'])
            if set(p['episodes']).issubset(ids):summaries.append(k)
    for f in (root/'logs').glob(job+'-*.log'):
        assert 'Traceback (most recent call last)' not in f.read_text(),f
    complete=len(summaries)==len(selected)
    if complete:assert sum(counts.values())==expect and len(counts)==len(rs)
    return dict(split=split,job=job,expected_rows=expect,verified_rows=sum(counts.values()),episodes=len(ids),
                expected_episodes=len(rs),complete=complete,partitions=summaries,hash_recheck=hashes,
                min_cosine=min(cos,default=None),max_pts=max(pts,default=None),rgb_checks=raw)
def main():
    torch.set_num_threads(1)
    reports=[]
    for m in [dense,edges,approach]:
        if not (m.ROOT/'job.id').is_file():continue
        if len(sys.argv)>1 and '--'+m.ROOT.name.split('-')[-1] not in sys.argv and '--all' not in sys.argv:continue
        for s in (['train'] if m is dense else edges.SPLITS):
            result=check(m,s,'--hash' in sys.argv)
            reports.append(result)
            print(result,flush=True)
            suffix='content' if result['hash_recheck'] else 'metadata'
            save('cache-'+result['job']+'-'+s+'-'+suffix+'.json',result)
if __name__=='__main__':main()
