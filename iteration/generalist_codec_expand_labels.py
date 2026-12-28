"""Training-only labels for two arms, measured at the unmodified public image query starts."""
from generalist_codec_expand_sources import *
from generalist_codec_sync_data import future, LEADS
from generalist_codec_bar import body_rot, world_handles, robot_bars, fingers, stable_tick
from generalist_codec_open_clear import distances
from generalist_codec_open import GEO, HINGE
from generalist_codec_intent import first
from geometry import fk
from scipy.spatial.transform import Rotation

BAR_KEYS = ('bar','pad','offset','wrist','wrist_offset')

def close(old,new):
    for k,v in old.items():
        if torch.is_tensor(v):
            assert v.dtype==new[k].dtype and torch.equal(v,new[k]), k
        else:
            assert v==new[k], k

def wrist_rotation(raw,j):
    quat = raw['orientation'][j]
    return Rotation.from_quat(quat.reshape(-1,4)).as_matrix().reshape(len(j),2,3,3) @ np.diag([1.,-1.,-1.])

def mode(raw,model):
    # The first sustained 0.62 rad motion defines the successful opening. Identify
    # the final departure from the 1 cm lid-height neighborhood preceding it.
    angle=raw['angle']
    mid=first(angle>.62,8)
    prev=np.flatnonzero(angle[:mid]<=np.arcsin(.01/.698)) if mid>0 else []
    onset=int(prev[-1]+1) if len(prev) else -1
    stable=stable_tick(angle)
    if not (0<onset<mid<=stable<len(angle)):
        raise ValueError(f'No measurable opening sequence {onset} {mid} {stable}')
    event=dict(onset=onset,mid=mid,stable_tick=stable,stop=stable,active=-1,style=-1,
               active_valid=False,style_valid=False,confidence=0.,style_probability=0.)
    index=np.arange(onset,onset+5)
    if not raw['fixture_valid'][index].all():
        return event,dict(reason='missing_onset_pose')
    # Transform measured global finger collision boxes into each moving lid frame.
    f=raw['fixture'][index]
    F=body_rot(f)
    hinge=f[:,:3]+F@(HINGE-np.asarray(GEO['origin']))
    inward=Rotation.from_euler('x',angle[index,None]).as_matrix()@F.transpose(0,2,1)
    c,U,half=fingers(raw['q'][index],raw['wrist'][index],wrist_rotation(raw,index))
    centered=np.einsum('nij,nhfj->nhfi',inward,c-hinge[:,None,None,:])
    rotation=inward[:,None,None]@U
    box=[GEO['lid'][k]for k in ('22','17')]
    dist=np.median(distances(centered,rotation,half,box),axis=0)
    h,finger,bar=map(int,np.unravel_index(np.argmin(dist),dist.shape))
    best=float(dist[h,finger,bar]); other=float(dist[1-h].min())
    y=float((F[0].T@(raw['root'][onset,:3]-hinge[0]))[1])
    audit=dict(hand=h,finger=finger,bar=bar,separation=best,opposite=other,depth=y)
    # Keep alternatives' bilateral geometry even where the active contact is ambiguous.
    if h!=bar or finger!=1-h or other-best<.003 or best>.025:
        return event,dict(audit,reason='ambiguous_contact')
    style=0; probability=1.
    if h==1:
        m=np.asarray(model['centers']); sd=np.asarray(model['std']); mix=np.asarray(model['mass'])
        z=np.log(mix/sd)-.5*((y-m)/sd)**2
        style=int(z.argmax()+1)
        probability=float(1./np.exp(z-z.max()).sum())
    event.update(active=h,style=style,active_valid=True,style_valid=probability>=.6,
                 confidence=probability,style_probability=probability)
    return event,dict(audit,reason='accepted' if probability>=.6 else 'ambiguous_depth')

def sync_labels(ds,i,raw,source):
    row=ds.sync[i]
    old=ds.old_tensor(i,SYNC)
    q=raw['q'];n=len(q)
    start=old['ix'].numpy();count=len(start)
    assert npdigest(start)==row['ix_sha256'] and start[0]==0 and start[-1]==n-16
    assert np.diff(start).min()>=1 and np.diff(start).max()<=16
    root=raw['root'].astype('d');R=body_rot(root);p=root[:,:3]
    world=raw['wrist'].astype('d')
    frames=fk(torch.from_numpy(q))[:,0].numpy()
    public=frames[:,:,:3,3].astype('d')
    now=np.einsum('nji,nhj->nhi',R,world-p[:,None,:])
    public_err=float(np.linalg.norm(now-public,axis=-1).max())
    assert public_err<5.e-6,(i,public_err)
    base=public[start].reshape(count,6)
    assert np.array_equal(base,old['origin'].numpy())
    ix=start[:,None]+np.asarray(LEADS)
    valid=ix<n
    assert np.array_equal(valid,old['mask'].numpy()) and (~valid).sum()==1
    ix=ix.clip(max=n-1)
    target=future(world,R,p,start,ix).astype('f')
    back=np.einsum('qij,qkhj->qkhi',R[start],target.astype('d'))+p[start,None,None,:]
    inverse_err=float(np.linalg.norm(back-world[ix],axis=-1).max())
    assert inverse_err<1.e-6
    tcp=target.reshape(count,16,6)
    delta=(tcp.astype('d')-base[:,None]).astype('f')
    tcp[~valid]=0.; delta[~valid]=0.
    update=dict(old, measured=True,tcp=torch.from_numpy(tcp),delta=torch.from_numpy(delta))
    discrepancy=float(abs(old['tcp'].numpy()-tcp).max())
    if i in ds.old:
        close(old,update)
    reports={k:row[k] for k in ('episode','action_hash','frames','split','starts','ix_sha256','views','valid')}
    reports.update(measured=True,errors=dict(public_max=public_err,world_max=inverse_err,origin_max=0.,
           previous_max=discrepancy),source=source,prior_sync_sha256=row['sha256'])
    return update,reports,frames[start]

def bar_labels(ds,i,raw,sync,frames,source):
    meta,audit=mode(raw,ds.model)
    stop=meta['stable_tick']
    ix=sync['ix'];t=ix.numpy();n=len(t)
    q=raw['q'][t];root=raw['root'][t]
    wrist=frames[:,:,:3,3]
    pad=fingers(q,wrist,frames[:,:,:3,:3])[0][:,[0,1],[1,0]]
    fmask=raw['fixture_valid'][t]
    k=np.flatnonzero(fmask)
    bars=np.zeros((n,2,3),dtype='d')
    # Never index partial fixture arrays at unobserved rows.
    fixture=raw['fixture'][t[k]];angles=raw['angle'][t[k]]
    if len(k):
        bars[k]=robot_bars(root[k],fixture,angles)
    # Independent measured global poses at observation t and relative pad/bar signs.
    recorded=raw['wrist'][t]
    W=wrist_rotation(raw,t)
    measured=fingers(q,recorded,W)[0][:,[0,1],[1,0]]
    R=body_rot(root)
    local=np.einsum('nji,nhj->nhi',R,measured-root[:,None,:3])
    pad_err=float(np.linalg.norm(local-pad,axis=-1).max())
    assert pad_err<6.e-6,(i,pad_err)
    if len(k):
        marker=world_handles(fixture,angles)
        for v,w in [(pad,measured),(wrist,recorded)]:
            expected=np.einsum('nji,nhj->nhi',R[k],w[k]-marker)
            assert abs(v[k]-bars[k]-expected).max()<6.e-6
    valid=torch.from_numpy(np.any(q!=0,axis=1))
    assert not ((~valid)&(ix!=0)).any()
    fixture_ok=torch.from_numpy(fmask)
    approach=ix<=stop
    item={k:sync[k]for k in ('episode','split','action_hash','frames','ix','measured')}
    item.update(meta,approach_mask=approach,proprio_valid=valid,fixture_valid=fixture_ok)
    labels=dict(bar=bars,pad=pad,offset=pad-bars,wrist=wrist,wrist_offset=wrist-bars)
    for k,v in labels.items():
        m=approach.clone()
        if k!='bar': m&=valid
        if k in ('bar','offset','wrist_offset'):m&=fixture_ok
        mask=m[:,None].expand(-1,2).clone()
        tensor=torch.tensor(v,dtype=torch.float32)
        tensor[~mask]=0.
        assert tensor.isfinite().all()
        item[k]=tensor
        item[k+'_mask']=mask
    if i in ds.old:
        close(ds.old_tensor(i,BAR),item)
        previous=ds.style[i]
        assert previous['onset']==meta['onset'] and previous['mid']==meta['mid']
        assert audit['hand']==previous['active'],(i,previous,audit)
        if meta['active_valid']:
            assert previous['style']==meta['style'], (i,previous,audit)
    record={k:item[k]for k in ('episode','split','action_hash','frames','measured')}
    record.update(meta,starts=n,invalid_q=int((~valid).sum()),max_pad_error=pad_err,source=source,
                  missing_fixture=int((~fixture_ok&approach).sum()),contact=audit,
                  index_sha256=ds.sync[i]['ix_sha256'])
    record.update({k+'_count':int(item[k+'_mask'][:,0].sum())for k in BAR_KEYS})
    return item,record

def build(ds,i):
    raw,src=ds.raw(i)
    sync,sm,frames=sync_labels(ds,i,raw,src)
    bar,bm=bar_labels(ds,i,raw,sync,frames,src)
    return sync,sm,bar,bm
