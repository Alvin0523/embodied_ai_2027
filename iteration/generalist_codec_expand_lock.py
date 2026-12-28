"""Verify staged training-only rows. Make new immutable paired hard-link snapshots on request.

By default, just verify and report the row set that was ready at start. No actor code.
"""
from generalist_codec_expand import *
import os,re,tempfile,contextlib

def verify_sync(ds,rec,s):
    i=s['episode']; n=s['frames']; ix=s['ix']; z=s['mask']; Q=len(ix)
    assert z.dtype==torch.bool and z.shape==(Q,16) and s['leads']==LEADS
    assert ix.dtype==torch.int64 and ix.ndim==1 and ix[0]==0 and ix[-1]==n-16
    assert (ix.diff()>0).all() and ix.diff().max()<=16
    assert npdigest(ix.numpy())==rec['ix_sha256']==ds.sync[i]['ix_sha256']
    assert torch.equal(z,ix[:,None]+torch.tensor(LEADS)<n)
    assert z.sum(0).tolist()==rec['valid']
    assert s['origin'].shape==(Q,6) and s['origin'].dtype==torch.float32
    assert torch.isfinite(s['origin']).all()
    for k in ('tcp','delta'):
        assert s[k].dtype==torch.float32 and s[k].shape==(Q,16,6)
        assert torch.isfinite(s[k]).all() and not s[k][~z].any()
    assert torch.allclose((s['origin'][:,None]+s['delta'])[z],s['tcp'][z],atol=3e-7,rtol=1e-7)
    assert rec['errors']['public_max']<5e-6 and rec['errors']['world_max']<1e-6

def verify_bar(rec,s,b):
    z=b['ix']; Q=len(z)
    assert torch.equal(z,s['ix'])
    for k in ('active','style','active_valid','style_valid','onset','mid','stop','stable_tick','confidence','style_probability'):
        assert b[k]==rec[k],k
    assert 0<b['onset']<b['mid']<=b['stable_tick']==b['stop']<b['frames']
    assert b['active_valid']==(b['active'] in (0,1)) and b['active_valid']==(b['style'] in (0,1,2))
    assert b['style_valid']==(b['active_valid'] and b['style_probability']>=.6)
    assert b['active']==(-1 if b['style']==-1 else int(b['style']>0))
    assert b['confidence']==b['style_probability'] and 0.<=b['confidence']<=1.
    assert torch.equal(b['approach_mask'],z<=b['stop'])
    for k in ('fixture_valid','proprio_valid','approach_mask'):
        assert b[k].dtype==torch.bool and b[k].shape==(Q,)
    assert not (~b['proprio_valid']&(z!=0)).any()
    assert int((~b['fixture_valid']&b['approach_mask']).sum())==rec['missing_fixture']
    for k in BAR_KEYS:
        x=b[k]; m=b[k+'_mask']
        assert x.isfinite().all() and x.dtype==torch.float32 and x.shape==(Q,2,3)
        assert m.dtype==torch.bool and m.shape==(Q,2) and not x[~m].any()
        wanted=b['approach_mask'].clone()
        if k!='bar':wanted&=b['proprio_valid']
        if k in ('bar','offset','wrist_offset'):wanted&=b['fixture_valid']
        assert torch.equal(m,wanted[:,None].expand(Q,2)) and int(wanted.sum())==rec[k+'_count']
    for name,offset in [('pad','offset'),('wrist','wrist_offset')]:
        m=b[offset+'_mask']
        assert torch.allclose((b[name]-b['bar'])[m],b[offset][m],atol=4e-7,rtol=0.)
    m=b['wrist_mask']
    assert torch.equal(s['origin'].reshape(Q,2,3)[m],b['wrist'][m])
    assert rec['max_pad_error']<6e-6

def accumulate(store,counts,key,x,mask):
    store[key]+=torch.stack((x.double().sum(0),x.double().square().sum(0)))
    counts[key]+=mask.sum(0)

def stats(store,counts,N):
    out=dict(training=N)
    for key,(total,ss) in store.items():
        count=counts[key][:,None]
        assert count.min()>0
        mu=total/count;std=(ss/count-mu.square()).clamp_min(0.).sqrt().clamp_min(.001)
        out[key+'_mean']=mu.float()
        out[key+'_std']=std.float()
        out[key+'_count']=counts[key]
    return out

def rows(ds):
    ids=[i for i in ds.available() if all(files(b,i)[1].is_file()for b in (SYNC2,BAR2))]
    assert set(ds.old).issubset(ids)
    assert len({ds.rows[i]['action_hash']for i in ids})==len(ids)
    return ids

def verify(ds,ids,version):
    codes=provenance()
    sums={k:torch.zeros((2,16,6)if k in ('tcp','delta')else (2,2,3),dtype=torch.float64)
          for k in ('tcp','delta',*BAR_KEYS)}
    counts={k:torch.zeros(v.shape[1],dtype=torch.int64)for k,v in sums.items()}
    S=[];B=[]
    for i in ids:
        sm,bm=ready(ds,i,codes)
        s,b=[load(files(base,i)[0])for base in (SYNC2,BAR2)]
        for k in ('episode','action_hash','frames','split','measured'):
            assert s[k]==b[k]==sm[k]==bm[k],(i,k)
        verify_sync(ds,sm,s)
        verify_bar(bm,s,b)
        for key in ('tcp','delta'):
            accumulate(sums,counts,key,s[key],s['mask'])
        for key in BAR_KEYS:
            accumulate(sums,counts,key,b[key],b[key+'_mask'])
        S.append(sm);B.append(bm)
    N=len(ids)
    sstat=stats({k:sums[k]for k in ('tcp','delta')},counts,N)
    bstat=stats({k:sums[k]for k in BAR_KEYS},counts,N)
    count=counts['tcp']
    assert count[0]==count[-1]+N and (count[:-1]==count[0]).all()
    sstat.update(measured=N,count=count,measured_count=count.clone(),leads=LEADS)
    style_counts=[sum(r['style_valid'] and r['style']==k for r in B) for k in range(3)]
    bstat.update(style_count=torch.tensor(style_counts),measured=N)
    codes['generalist_codec_expand_lock']=sha(Path(__file__))
    common=dict(version=version,split='train',count=N,measured=N,episodes=ids,rows=sum(r['frames']for r in S),
                queries=int(count[0]),code_hashes=codes,source_code_sha256=codes['generalist_codec_expand_labels'],
                old_measured=len(ds.old),compact=N-len(ds.old),reduced=sum(r['source']['reduced']for r in B),
                input_hashes={str(p):v for p,v in PINNED.items()})
    sync=dict(common,measured_queries=int(count[0]),leads=LEADS,valid=count.tolist(),measured_valid=count.tolist(),
              views={k:sum(v['views'].get(k,0) for v in S)for k in ('original','dense','edges','approach')},
              max_errors={k:max(r['errors'][k]for r in S)for k in S[0]['errors']},records=S,
              note='Measured training subset only, no estimated base. Existing disjoint temporal union. At image t, tcp denotes both measured arm_link7 origins at t+1 through t+16 in the current t root frame (left then right XYZ, metres). Delta relative to each current wrist. Masked beyond episode. previous_max is discrepancy vs sync-v1, which used estimated base motion on newly imported recordings. Training supervision only.')
    assert sum(sync['views'].values())==sync['queries']
    bar=dict(common,valid_counts={k:counts[k].tolist()for k in BAR_KEYS},style_counts=style_counts,
             active_valid=sum(r['active_valid'] for r in B),style_valid=sum(r['style_valid'] for r in B),
             attribution=dict(Counter(r['contact']['reason']for r in B)),records=B,max_pad_error=max(r['max_pad_error'] for r in B),
             ignored_zero_proprio=sum(r['invalid_q']for r in B),ignored_missing_fixture=sum(r['missing_fixture']for r in B),
             authored_sha256=PINNED[AUTHORED],style_model_sha256=PINNED[MODEL],
             note='Training only. Current measured root frame XYZ metres for same-side moving bars, distal pad collision-box centres (left r_finger, right l_finger) and arm_link7 wrist origins. Offset is pad minus bar, wrist_offset is wrist minus bar. Per-key [queries,2] masks through first 1 s stable opening. Incomplete fixture rows never used. Zero-proprio rows exclude pad and wrist. Active -1 unknown, 0 left, 1 right inferred from 5 observed frames of moving collision-box geometry at opening onset, not contact sensors. Style -1 unknown, 0 left, 1 right-far, 2 right-near with fixed 216 training GMM. Require active_valid or style_valid for corresponding losses. Style probability is posterior of depth component conditional on a clear hand match.')
    return sync,bar,sstat,bstat

def freeze(base,dest,meta,statistics):
    (dest/'train').mkdir()
    for rec in meta['records']:
        src=files(base,rec['episode'])[0];dst=dest/'train'/src.name
        os.link(src,dst)
        assert os.path.samefile(src,dst) and sha(dst)==rec['sha256']
    meta['stats_sha256']=published(dest/'stats.pt',statistics)
    close(statistics,load(dest/'stats.pt'))
    emit(dest/'index.json',meta)
    assert read(dest/'index.json')['episodes']==meta['episodes']
    # Training tensors are now shared inodes, protected against accidental in-place writes.
    for path in [dest/'index.json',dest/'stats.pt',*(dest/'train').glob('*.pt')]:
        path.chmod(path.stat().st_mode & 0o444)
    return sha(dest/'index.json')

def snapshot(version,s,b,ss,bs):
    assert re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,40}',version)
    assert version not in ('v1','v2')
    output=[ROOT/f'{kind}-{version}'for kind in ('sync','bar')]
    assert all(allowed(p)and not os.path.lexists(p)for p in output)
    with contextlib.ExitStack() as st:
        A,C=[Path(st.enter_context(tempfile.TemporaryDirectory(dir=base,prefix='.snapshot-')))for base in (SYNC2,BAR2)]
        sync_digest=freeze(SYNC2,A,s,ss)
        b['sync_index_sha256']=sync_digest
        bar_digest=freeze(BAR2,C,b,bs)
        assert not any(os.path.lexists(p)for p in output)
        A.rename(output[0])
        try:
            C.rename(output[1])
        except Exception:
            output[0].rename(A)
            raise
    for dest,digest in zip(output,(sync_digest,bar_digest)):
        assert sha(dest/'index.json')==digest
        print('Locked',dest,digest,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',help='New version suffix for both paired immutable packages')
    parser.add_argument('--expect',type=int,help='Require this many ready episodes before snapshot')
    args=parser.parse_args()
    torch.set_num_threads(1);ds=Dataset()
    ids=rows(ds)
    if args.snapshot:
        assert args.expect==len(ids),(len(ids),args.expect)
    s,b,ss,bs=verify(ds,ids,args.snapshot or 'staged')
    print('Verified',len(ids),'queries',s['queries'],'reduced',s['reduced'],'valid',b['valid_counts'],
          'style counts',b['style_counts'],'attribution',b['attribution'],'max_pad_error',b['max_pad_error'],
          'max_errors',s['max_errors'],flush=True)
    if args.snapshot:
        snapshot(args.snapshot,s,b,ss,bs)
if __name__=='__main__':
    main()
