"""Measured training targets for dual-object transport. Never imported by a policy.
No evaluation windows, rendered samples, controller overrides or outcome-based filtering.
"""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from generalist_codec_intent import raw,index
from generalist_codec_sync_data import h5py
from generalist_trajectory_data import load
from generalist_codec_sync_audit import independent

R=Path('out/recheck')
G=R/'generalist-render'
OUT=R/'generalist-demo-late-v13/train-v1'
SYNC=G/'sync-v18'
LATE=G/'late-v1'
EVENTS=G/'intent/events.json'
BASE_HASH='b8d46827039316ee30169282d9be26c173265d5ad69e5cf04514db47381bd0b8'
LEADS=(4,8,16)
CATEGORIES=('sponge_grasp','sponge_transport','sponge_supported','sponge_release',
            'part_grasp','part_transport','part_supported','part_release')
def sha(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def store(p,x):
    assert not p.exists(),p
    t=p.with_suffix('.partial')
    if p.suffix=='.pt':torch.save(x,t)
    else:t.write_text(json.dumps(x,allow_nan=False,indent=2)+'\n')
    t.replace(p)
def checked(folder,row,lock):
    f=folder/'train'/f"{row['episode']:03d}.pt"
    assert lock['sha256']==sha(f)
    v=load(f)
    for k in ('episode','action_hash','split','frames'):assert v[k]==row[k]==lock[k]
    assert v['split']=='train'
    return v
def rotation(R,x):return np.matmul(R,x[...,None])[...,0]
def yaw(R):return np.arctan2(R[...,1,0],R[...,0,0])
def extract(row,ev,audit,sync):
    a,q,w,f,b,o,lid=raw(row)
    n=len(q);assert n==row['frames']==ev['frames'] and row['offset']==ev['source_offset']
    assert sync['measured'] and sync['split']=='train' and np.array_equal(np.flatnonzero(audit['visual'].numpy()),sync['ix'].numpy())
    ix=sync['ix'].numpy();ix=ix[ix+16<n]
    step=np.asarray(LEADS)
    j=ix[:,None]+step[None]
    B=Rotation.from_quat(b[:,3:]).as_matrix()
    inv=B.swapaxes(-1,-2)
    turn=inv[ix,None]@B[j]
    delta=rotation(inv[ix,None],b[j,:3]-b[ix,None,:3])
    body=np.concatenate((delta[:,:,:2],yaw(turn)[:,:,None]),2)
    wrist=w[:,1];rot=f[:,1]
    wrist_body=rotation(inv,wrist-b[:,:3])
    d_wrist=rotation(inv[ix,None],wrist[j]-wrist[ix,None])
    assert abs(sync['delta'][:len(ix),np.asarray(LEADS)-1,3:].numpy()-d_wrist).max()<3.e-6
    assert abs(sync['origin'][:len(ix),3:].numpy()-wrist_body[ix]).max()<3.e-6
    verify_p,verify_r=independent(a)
    measured_t=rotation(verify_r[ix,None].swapaxes(-1,-2),verify_p[j]-verify_p[ix,None])
    base_gap=np.linalg.norm(delta[:,:,:2]-measured_t[:,:,:2],axis=2)
    cmd_wrist=a[j-1,7:10]
    cmd_gap=np.linalg.norm(cmd_wrist-wrist_body[j],axis=2)
    local_shift=np.linalg.norm(wrist_body[j]-wrist_body[ix,None],axis=2)
    delta_cmd=cmd_wrist-a[ix[:,None]-1,7:10]
    increment_gap=np.linalg.norm(delta_cmd-(wrist_body[j]-wrist_body[ix,None]),axis=2)
    # Reset priors are invalid and never support a held-object example.
    assert not (a[:,15]==0).any()
    close=a[:,15]<0
    g=q[:,69]
    ids=np.arange(n)
    times=ix[:,None]+np.arange(16)[None]
    labels=np.zeros((len(ix),len(LEADS),15),np.float32)
    valid=np.zeros((len(ix),len(LEADS)),bool)
    grip=np.zeros((len(ix),16),bool)
    cat=np.zeros((len(ix),len(CATEGORIES)),bool)
    slip=np.zeros((len(ix),len(LEADS)),np.float32)
    details=[]
    for obj in (1,2):
        pos=o[:,obj,:3]
        rel=rotation(rot.swapaxes(-1,-2),pos-wrist)
        near=(rel[:,0]>=-.35)&(rel[:,0]<=-.20)&(np.linalg.norm(rel[:,1:],axis=1)<.10)
        ready=np.r_[False,close[:-1]]&(g>.4)&(g<1.665)&near
        if obj==1:ready&=audit['held'][:,1].numpy()
        event=np.full(n,-1,np.int32);grasp=np.zeros(n,bool);release=np.zeros(n,bool)
        valid_close=np.zeros(n,bool);valid_release=np.zeros(n,bool)
        for ei,e in enumerate(ev['events']):
            if e['ambiguous'] or e['hand']!=1 or e['object']!=obj:continue
            start,end=e['start'],e['release']
            if start<1 or end>=n or close[start-1] or close[end]:continue
            assert close[start:end].all() and e['first']>=start
            end_obs=min(e['last']+1,end+1,n)
            t=np.arange(e['first'],end_obs)
            t=t[ready[t]]
            if len(t)<8:continue
            # Anchor on an observed supported sequence with little relative slip.
            good=(np.diff(t,n=1)==1)
            if len(good)<7 or np.convolve(good.astype(int),np.ones(7,int),'valid').max()<7:continue
            assert np.all(event[t]<0);event[t]=ei
            if t[0]-start<=48:
                grasp[max(1,start-12):start+1]=True
                valid_close[start:start+1]=True
            # The hand can decelerate at a seat before opening. Never bridge
            # a long unsupported interval after loss of the object.
            if 0<=end-t[-1]<=24:
                release[max(start+1,end-12):end+1]=True
                valid_release[end:end+1]=True
        active=event>=0
        bad=np.r_[0,np.cumsum(~active)]
        drift=np.linalg.norm(rel[j]-rel[ix,None],axis=2)
        # Every intervening 50 Hz reading must show support from the same hand.
        ok=((bad[j+1]-bad[ix,None])==0)&(event[ix,None]==event[j])&(drift<=.015)
        d_pos=rotation(inv[ix,None],pos[j]-pos[ix,None])
        lever=rotation(inv[j],pos[j]-wrist[j])
        vec=np.concatenate((body,d_wrist,d_pos,wrist_body[j],lever),2)
        assert vec.shape==labels.shape and np.isfinite(vec).all()
        assert not (ok&valid).any()
        labels[ok]=vec[ok].astype('f');slip[ok]=drift[ok];valid|=ok
        transported=(np.linalg.norm(d_pos[:,0],axis=1)>=.01)|(np.linalg.norm(body[:,0,:2],axis=1)>=.01)
        # Separate support with little movement, including slow wipe and seating.
        c=(obj-1)*4
        cat[:,c]=grasp[ix]&valid_close[times].any(1)
        cat[:,c+1]=ok[:,0]&transported
        cat[:,c+2]=ok[:,0]&~transported
        cat[:,c+3]=release[ix]&valid_release[times].any(1)
        # Apply timing loss over the physically associated hold and true command
        # transitions. The target sign comes only from the unmodified demonstration.
        grip|=active[times]
        for flag,edges in [(cat[:,c],valid_close),(cat[:,c+3],valid_release)]:
            if not flag.any():continue
            at=edges[times[flag]].argmax(1)
            grip[flag]|=(np.abs(np.arange(16)[None]-at[:,None])<=3)
        details.append(dict(physical=int(active.sum()),close=int(valid_close.sum()),release=int(valid_release.sum()),
              steady=int(ok[:,0].sum()),long=int(ok[:,2].sum())))
    keep=cat.any(1)
    assert not cat[0].any() and keep.any() and np.all(grip[keep].any(1)) and np.isfinite(labels).all()
    qv=ix[keep]
    x=dict(episode=np.full(len(qv),row['episode'],np.int64),ix=qv,course=cat[keep],motion=labels[keep],
           motion_ok=valid[keep],timing=grip[keep],drift=slip[keep],sign=(-a[times[keep],15]).astype(np.float32))
    # Verify true previous-command edges even when they occur at chunk slot zero.
    x['transition']=np.diff(close[np.column_stack([qv-1,times[keep]])],axis=1)
    assert x['transition'].shape==(len(qv),16)
    diag={'base_gap':base_gap,'wrist_absolute_gap':cmd_gap,'wrist_increment_gap':increment_gap,'wrist_shift':local_shift}
    values={k:[v[valid[:,h],h] for h in range(3)] for k,v in diag.items()}
    return x,details,values

def prepare():
    torch.set_num_threads(1)
    assert __debug__ and sha(SYNC/'index.json')==BASE_HASH
    rows=index()
    assert len(rows)==216 and all(r['split']=='train'for r in rows)
    events={r['episode']:r for r in read(EVENTS)['records']}
    assert set(events)==set(r['episode']for r in rows)
    locks={p:{r['episode']:r for r in read(p/'index.json')['records']}for p in (LATE,SYNC)}
    batch=[];stats=[];sources=[];t0=time.monotonic()
    for r in rows:
        i=r['episode'];a,b=[checked(p,r,locks[p][i]) for p in (LATE,SYNC)]
        z,d,diag=extract(r,events[i],a,b);batch.append(z);stats.append(diag)
        sources.append(dict(episode=i,split='train',action_hash=r['action_hash'],windows=len(z['ix']),objects=d))
        if len(sources)%50==0:print(len(sources),'episodes',round(time.monotonic()-t0,2),flush=True)
    fields={k:torch.from_numpy(np.concatenate([z[k]for z in batch])) for k in batch[0]}
    assert len(torch.unique(torch.stack((fields['episode'],fields['ix']),1),dim=0))==len(fields['ix'])
    diag={key:[np.percentile(np.concatenate([s[key][j] for s in stats])*1000,[50,90,99]).round(4).tolist()for j in range(3)]for key in stats[0]}
    n=len(fields['ix'])
    summary=dict(windows=n,episodes=len(rows),selected=fields['course'].sum(0).tolist(),
                 unique_per_pool=[len(fields['episode'][mask].unique())for mask in fields['course'].T],
                 valid_motion=fields['motion_ok'].sum(0).tolist(),
                 transitions_4=[int((mask & fields['transition'][:,:4].any(1)).sum())for mask in fields['course'].T],
                 gaps_mm_q50_q90_q99=diag)
    print(summary,flush=True)
    OUT.mkdir(exist_ok=True,parents=True)
    dest=OUT/'labels.pt'
    store(dest,dict(split='train',categories=CATEGORIES,leads=LEADS,**fields))
    meta=dict(split='train',categories=CATEGORIES,leads=LEADS,summary=summary,sources=sources,
         labels_sha256=sha(dest),inputs={str(p):sha(p)for p in (EVENTS,SYNC/'index.json',LATE/'index.json',Path(__file__))})
    store(OUT/'labels.json',meta)
if __name__=='__main__':prepare()
