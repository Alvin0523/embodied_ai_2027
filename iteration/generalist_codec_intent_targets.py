"""Train-only long-motion and supported-intent labels. All provenance inherited and checked from targets-v1."""
from generalist_codec_intent import ROOT,read,emit,index,Path,np,Rotation
from generalist_render_targets import TARGET as V1,load,published,sha,allowed,ORIG,OBJECTS
from geometry import fk
import time,torch,sys,hashlib
sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
import h5py
TARGET=V1.parent/'targets-v2'
LEADS=(112,240,352)
ORDER=(3,1,2)
NAMES=['none','sponge','replacement','old']
CHANNELS=['sponge.xyz','replacement.xyz','old.xyz','left_wrist.xyz','right_wrist.xyz','base.xy','base.yaw']
def identity(row):
    n=row['frames']
    by=np.zeros((n,4),dtype=bool)
    unknown=np.zeros(n,dtype=bool)
    unknown[-160:]=True
    for z in row['events']:
        start=z['start'];end=z['release'];last=z['last']
        assert 0<=start<=z['first']<=last<end<=n
        onset=max(0,start-160)
        if z['ambiguous']:
            unknown[onset:end]=True
            continue
        by[onset:min(end,last+7),ORDER[z['object']]]=True
        unknown[min(end,last+7):end]=True
    # Unattributed sustained closures give unreliable labels near a candidate contact.
    for hand,start,end,k,dist,hold in row['rejected']:
        unknown[max(0,start-160):end]=True
    valid=(by.sum(1)<=1)&~unknown
    label=by.argmax(1)
    label[~valid]=0
    assert not by[valid&(label==0)].any()
    for z in row['events']:
        if not z['ambiguous'] and valid[z['first']]:
            assert label[z['first']]==ORDER[z['object']]
    count=np.bincount(label[valid],minlength=4)
    coverage=np.zeros((3,2),dtype='int64')
    for z in row['events']:
        if z['ambiguous']:continue
        coverage[z['object'],1]+=1
        coverage[z['object'],0]+=int(valid[z['start']])
    return torch.from_numpy(label),torch.from_numpy(valid),count,coverage
def long_targets(root,obj,wrist):
    n=len(root)
    p=root[:,:3].astype('d')
    R=Rotation.from_quat(root[:,3:]).as_matrix()
    v=np.concatenate((obj,wrist,p[:,None]),1).astype('d')
    assert v.shape==(n,6,3)
    dst=np.zeros((n,3,18),np.float32)
    for j,t in enumerate(LEADS):
        rel=np.einsum('nji,nkj->nki',R[:-t],v[t:]-v[:-t])
        F=R[:-t].transpose(0,2,1)@R[t:]
        dst[:-t,j,:17]=rel.reshape(n-t,18)[:,:17]
        dst[:-t,j,17]=np.arctan2(F[:,1,0],F[:,0,0])
    mask=np.arange(n)[:,None]+LEADS<n
    assert np.isfinite(dst).all() and not dst[~mask].any()
    return torch.from_numpy(dst),torch.from_numpy(mask)
def audit(raw,out):
    root,obj,wrist,q,actions=raw
    n=len(root)
    R=Rotation.from_quat(root[:,3:]);p=root[:,:3].astype('d')
    q_local=fk(torch.from_numpy(q))[:,0,:,:3,3].numpy().astype('d')
    fk_world=np.einsum('nij,nkj->nki',R.as_matrix(),q_local)+p[:,None]
    eef_err=np.linalg.norm(fk_world-wrist,axis=2).max(0)
    assert (eef_err<5e-6).all(),eef_err
    assert np.array_equal(out['interactive'][:,0,-2:].numpy(),-actions[:,14:16])
    ok=out['long_mask'].numpy();values=out['long'].numpy()
    assert values.shape==(n,3,18) and values.dtype==np.float32 and np.isfinite(values).all()
    assert ok.dtype==bool and not values[~ok].any() and np.array_equal(ok,np.arange(n)[:,None]+LEADS<n)
    error=np.zeros(7)
    for j,t in enumerate(LEADS):
        ok=slice(0,n-t)
        raw=values[ok,j].astype('d')
        d=raw[:,:15].reshape(-1,5,3)
        v=np.concatenate((obj,fk_world),1).astype('d')
        global_pos=np.einsum('nij,nkj->nki',R[:-t].as_matrix(),d)+v[:-t]
        error[:5]=np.maximum(error[:5],np.linalg.norm(global_pos-v[t:],axis=2).max(0))
        base=R[:-t].inv().apply(p[t:]-p[:-t])
        yaw=(R[:-t].inv()*R[t:]).as_euler('xyz')[:,2]
        error[5]=max(error[5],float(abs(base[:,:2]-raw[:,15:17]).max()))
        error[6]=max(error[6],float(abs(yaw-raw[:,17]).max()))
    assert max(error)<5e-6,error
    aux=out['interactive'].numpy()
    v1_obj=(aux[:-112,2,1:28]-aux[:-112,0,1:28]).reshape(-1,3,9)[:,:,:3]
    assert abs(v1_obj-values[:-112,0,:9].reshape(-1,3,3)).max()<1.e-6
    return eef_err,error
def source(r):
    e=r['episode'];n=r['frames'];t0=r['offset'];sl=slice(t0,t0+n)
    path=Path('pilot/original1/galbot_success.hdf5') if e==1 else ORIG/str(e)/'galbot_success.hdf5'
    with h5py.File(path,'r')as f:
        d=f['data/demo_0']
        a=d['actions'][sl]
        assert hashlib.sha256(a.tobytes()).hexdigest()==r['action_hash']
        q=d['obs/joint_pos'][sl];w=d['obs/eef_pos'][sl]
        def state(k):return np.concatenate([d['initial_state/'+k][()],d['states/'+k][()]])[sl]
        body=state('articulation/robot/root_pose')
        obj=np.stack([state('rigid_object/'+k+'/root_pose')[:,:3]for k in OBJECTS],axis=1)
    return body,obj,w,q,a
def process(r,row):
    e=r['episode'];name=f'{e:03}';p=V1/'train'/f'{name}.pt'
    assert row['episode']==e and row['frames']==r['frames'] and r['split']=='train' and r['sha256']==sha(p)
    prev=load(p)
    assert prev['episode']==e and prev['split']=='train' and prev['action_hash']==r['action_hash']
    dst=TARGET/'train'/p.name;stamp=TARGET/'ready'/f'{name}.json'
    body,obj,wrist,q,a=raw=source(r)
    label,mask,count,coverage=identity(row)
    delta,ok=long_targets(body,obj,wrist)
    out=dict(prev,long=delta,long_mask=ok,long_leads=LEADS,identity=label,identity_mask=mask)
    if stamp.exists():
        digest=read(stamp)['sha256']
        assert sha(dst)==digest
    else:digest=published(dst,out)
    copy=load(dst)
    for k,v in out.items():
        if isinstance(v,torch.Tensor):assert torch.equal(copy[k],v),k
        else:assert copy[k]==v,k
    wrist_err,error=audit(raw,copy)
    meta=dict(r,sha256=digest,v1_sha256=r['sha256'],long_counts=ok.sum(0).tolist(),identity_counts=count.tolist(),
              identity_valid=int(mask.sum()),identity_excluded=int((~mask).sum()),identity_start_coverage=coverage.tolist(),
              max_wrist_error=wrist_err.tolist(),max_long_error=error.tolist())
    emit(stamp,meta)
    return meta
def main():
    assert __debug__ and not (TARGET/'index.json').exists()
    torch.set_num_threads(1)
    for k in ('train','ready'):(TARGET/k).mkdir(exist_ok=True,parents=True)
    raw=read(V1/'index.json');doc=ROOT/'events.json';src=read(doc)['records'];entries=index()
    assert raw['records']==entries and len(src)==216
    assert raw['stats_sha256']==sha(V1/'stats.pt')
    stats=load(V1/'stats.pt')
    ordered=[];started=time.monotonic()
    for r,row in zip(entries,src):
        assert allowed(TARGET)
        ordered.append(process(r,row))
        if len(ordered)%20==0 or len(ordered)==1:
            print('Verified',len(ordered),'of 216',round(time.monotonic()-started,1),flush=True)
    totals=torch.zeros((3,18),dtype=torch.float64)
    squares=totals.clone();num=torch.zeros(3,dtype=torch.int64);frequency=torch.zeros(4,dtype=torch.int64)
    for r in ordered:
        path=TARGET/'train'/f"{r['episode']:03}.pt"
        assert sha(path)==r['sha256']
        d=load(path);u=d['long'].double();num+=d['long_mask'].sum(0)
        totals+=u.sum(0);squares+=u.square().sum(0)
        frequency+=torch.bincount(d['identity'][d['identity_mask']],minlength=4)
    assert num.tolist()==[raw['rows']-216*t for t in LEADS]
    assert (frequency>0).all() and int(frequency.sum())==sum(r['identity_valid']for r in ordered)
    mu=totals/num[:,None]
    sd=(squares/num[:,None]-mu.square()).clamp_min(0.).sqrt().clamp_min(.02)
    stats.update(long_mean=mu.float(),long_std=sd.float(),long_count=num,long_leads=LEADS,identity_count=frequency)
    digest=published(TARGET/'stats.pt',stats)
    meta=dict(raw,stats_sha256=digest,source_code_sha256=sha(Path(__file__)),v1_index_sha256=sha(V1/'index.json'),
         events_sha256=sha(doc),long_leads=LEADS,long_channels=CHANNELS,long_counts=num.tolist(),identity_classes=NAMES,
         identity_counts=frequency.tolist(),identity_excluded=raw['rows']-int(frequency.sum()),
         start_coverage_order=['old','sponge','replacement'],identity_start_coverage=np.array([r['identity_start_coverage']for r in ordered]).sum(0),
         max_long_error=np.array([r['max_long_error']for r in ordered]).max(0),
         max_wrist_error=np.array([r['max_wrist_error']for r in ordered]).max(0),
         identity_note='Motion-supported closure from 160 ticks before close through last co-motion plus six ticks or release, whichever comes first. Mask ambiguous or conflicting labels, unattributed sustained closure and its preceding 160 ticks, unsupported carry tails, and last 160 episode ticks. Class none applies to other negatives. Training labels only.',records=ordered)
    emit(TARGET/'index.json',meta)
    print('Locked', {k:v for k,v in meta.items() if k not in raw},flush=True)
if __name__=='__main__':main()
