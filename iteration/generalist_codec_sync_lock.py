"""Aggregate masked statistics and independently verify synchronized target files before publication."""
from generalist_codec_sync_data import *
def main():
    assert __debug__ and allowed(TARGET) and not (TARGET/'index.json').exists()
    torch.set_num_threads(1)
    rows,measured,vw=groups()
    code={f'generalist_codec_sync_{k}.py':sha(Path(__file__).with_name(f'generalist_codec_sync_{k}.py'))for k in ('data','audit','lock')}
    count=torch.zeros(16,dtype=torch.int64);per=count.clone()
    moments={k:torch.zeros(2,16,6,dtype=torch.float64)for k in ('tcp','delta')}
    records=[]
    for row in rows:
        e=int(row['episode']);path=TCP/f'{e:03}.pt';r=read(READY/f'{e:03}.json')
        assert r['source_sha256']==code['generalist_codec_sync_data.py']
        assert r['sha256']==sha(path) and row['action_hash']==r['action_hash']
        d=load(path)
        for k in ('episode','split','action_hash','frames','measured'):assert r[k]==d[k]
        assert d['episode']==e and d['measured']==(e in measured) and d['leads']==LEADS and d['split']=='train'
        ix=d['ix'];n=len(ix);z=d['mask']
        assert ix.dtype==torch.int64 and torch.equal(ix,ix.sort().values) and len(ix.unique())==n
        assert z.dtype==torch.bool and torch.equal(z,(ix[:,None]+torch.tensor(LEADS))<int(row['frames']))
        assert torch.allclose(d['tcp'][z],(d['origin'][:,None]+d['delta'])[z],atol=3e-7)
        assert d['origin'].shape==(n,6) and d['origin'].dtype==torch.float32
        assert not d['delta'][~z].any() and not d['tcp'][~z].any()
        assert z.sum(0).tolist()==r['valid']
        count+=z.sum(0)
        if e in measured:per+=z.sum(0)
        for k,v in moments.items():
            assert d[k].shape==(n,16,6) and d[k].dtype==torch.float32 and torch.isfinite(d[k]).all()
            x=d[k].double()
            v[0]+=x.sum(0);v[1]+=x.square().sum(0)
        records.append(r)
    stats=dict(training=802,measured=216,count=count,measured_count=per,leads=LEADS)
    for k,(total,ss) in moments.items():
        mu=total/count[:,None]
        sd=(ss/count[:,None]-mu.square()).clamp_min(0.).sqrt().clamp_min(.001)
        stats[k+'_mean']=mu.float();stats[k+'_std']=sd.float()
    assert count[-1]+802==count[0] and per[-1]+216==per[0] and (count[:-1]==count[0]).all()
    digest=published(TARGET/'stats.pt',stats);assert sha(TARGET/'stats.pt')==digest
    summary=read(TARGET/'audit.json')
    assert summary['episodes']==216 and summary['max_tcp_error']<5e-7
    meta=dict(split='train',count=802,measured=216,rows=sum(v['frames']for v in records),queries=int(count[0]),
        measured_queries=int(per[0]),valid=count.tolist(),measured_valid=per.tolist(),leads=LEADS,
        views={k:sum(r['views'].get(k,0)for r in records)for k in ('original',*VIEWS)},
        max_errors={k:max(v['errors'][k]for v in records if v['errors'][k]is not None)for k in records[0]['errors']},
        audit_sha256=sha(TARGET/'audit.json'),stats_sha256=digest,code_hashes=code,source_code_sha256=code['generalist_codec_sync_data.py'],
        note='All 802 training demonstrations. The sorted temporal index is the exact disjoint union of the original, dense, gripper edge and approach views. Position order left arm_link7 XYZ then right arm_link7 XYZ in metres. Each observation t at a stored origin supervises measured wrist poses at t+1 through t+16 expressed in base frame at t. TCP here means wrist origin, without an extra pad offset. Delta is relative to the same wrist at t. Missing future observations are masked and zero-filled. Base pose is measured for 216 demos. For the others only base motion is estimated, via body command integration with four substeps. Articulated wrist FK uses recorded joints in every case. Exclude all labels from serving.',records=records)
    assert sum(meta['views'].values())==meta['queries']
    emit(TARGET/'index.json',meta)
    print('Locked',meta['queries'],meta['measured_queries'],meta['views'],meta['max_errors'],sha(TARGET/'index.json'),flush=True)
if __name__=='__main__':main()
