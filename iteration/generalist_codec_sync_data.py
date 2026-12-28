"""Synchronised future wrist supervision for 802 training episodes, CPU only."""
from pathlib import Path
import json,hashlib,sys,time
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from generalist_trajectory_data import caches,load,D,J
from generalist_codec_audit import train_rows,load as traces
from generalist_codec_tracks import odometry
from generalist_render_targets import published,sha,allowed,ORIG
from geometry import fk
sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
import h5py
BASE=Path('out/recheck/generalist-render')
TARGET=BASE/'sync-v1'
INPUT=BASE/'targets-v2'
TCP=TARGET/'train'
READY=TARGET/'ready'
LEADS=tuple(range(1,17))
VIEWS=('dense','edges','approach')
def read(p):return json.loads(p.read_text())
def emit(path,payload):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload,default=lambda x:np.asarray(x).tolist(),allow_nan=False,indent=2)+'\n')
    tmp.replace(path)
def groups():
    index=read(INPUT/'index.json')
    measured={r['episode']:r for r in index['records']}
    assert len(measured)==216 and all(r['split']=='train'for r in measured.values())
    return train_rows(),measured,list(caches(VIEWS))
def raw(i,r):
    original=ORIG/str(i)/'galbot_success.hdf5'if i!=1 else Path('pilot/original1/galbot_success.hdf5')
    n=r['frames'];j=r['offset'];sl=slice(j,j+n)
    with h5py.File(original,'r')as f:
        d=f['data/demo_0']
        a=d['actions'][sl]
        assert hashlib.sha256(a.tobytes()).hexdigest()==r['action_hash']
        k='articulation/robot/root_pose'
        root=np.concatenate((d['initial_state/'+k][()],d['states/'+k][()]))[sl].astype('d')
        end=d['obs/eef_pos'][sl].astype('d')
    assert root.shape==(n,7)and end.shape==(n,2,3)
    return Rotation.from_quat(root[:,3:]).as_matrix(),root[:,:3],end
def starts(row,groups):
    e=int(row['episode']);name=f'{e:03}.pt';n=int(row['frames'])
    parts={};contexts=[]
    def add(tag,p,count,meta=None):
        d=load(p)
        ix=d['ix'];assert ix.ndim==1 and len(ix)==count and not d['dev'].any() and (d['episode']==e).all()
        assert (ix.diff()>0).all()
        if meta and 'indices'in meta:assert ix.tolist()==meta['indices']
        contexts.append(d['context'][:,:6].clone())
        parts[tag]=ix.clone()
    add('original',D/name,groups[0][2][e]['old_windows'])
    for name_key,base,index in groups:
        if e not in index:
            assert name_key=='approach'
            continue
        meta=index[e]
        assert meta['split']=='train' and meta['action_hash']==row['action_hash'] and meta['frames']==n
        if meta['new_windows']:add(name_key,base/'aligned-v1'/name,meta['new_windows'],meta)
    ix,order=torch.cat(list(parts.values())).sort()
    assert ix[0]==0 and ix[-1]==n-16 and ix.diff().min()>0 and ix.diff().max()<=16
    return ix.numpy(),torch.cat(contexts)[order].numpy(),{k:len(v)for k,v in parts.items()}
def future(world,mats,pos,t,ix):
    trans=world[ix]-pos[t,None,None,:]
    return np.einsum('qji,qkhj->qkhi',mats[t],trans,optimize=True)
def npdigest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def target(row,measured,vw):
    e=int(row['episode']);n=int(row['frames'])
    record=measured.get(e)
    t,old,counts=starts(row,vw)
    _,a,q,_=traces(row)
    public=fk(torch.from_numpy(q))[:,0,:,:3,3].numpy().astype('d')
    base=public[t].reshape(len(t),6)
    cached_error=abs(base-old).max()
    assert cached_error<2e-6,cached_error
    nxt=t[:,None]+np.asarray(LEADS)
    valid=nxt<n;ix=nxt.clip(max=n-1)
    assert valid[:,:15].all() and (~valid).sum()==1 and not valid[-1,-1]
    yaw,od=odometry(torch.from_numpy(a))
    R0=yaw.numpy()[:-1];p0=od.numpy()[:-1]
    approximate=np.einsum('nji,nhi->nhj',R0,public)+p0[:,None,:]
    y_odom=future(approximate,R0,p0,t,ix)
    # Compare package deltas at leads 4 and 16 against independently aligned existing targets.
    prev=load((INPUT if record else Path('out/recheck/generalist/tracks-v1'))/'train'/f'{e:03}.pt')
    assert prev['split']=='train' and prev['action_hash']==row['action_hash'] and prev['episode']==e
    if record:
        assert record['action_hash']==row['action_hash']
        R,p,world=raw(e,record)
        now=np.einsum('nji,nhj->nhi',R,world-p[:,None,:])
        public_error=np.linalg.norm(public-now,axis=-1).max()
        assert public_error<4.e-6,public_error
        y=future(world,R,p,t,ix)
    else:
        public_error=None
        R=R0;p=p0;world=approximate;y=y_odom
    # Independent inverse transform of every wrist target in the query frame.
    final=y.astype('f').astype('d')
    check=np.einsum('qij,qkhj->qkhi',R[t],final)+p[t,None,None,:]
    residual=np.linalg.norm(check-world[ix],axis=-1).max()
    assert residual<1.e-6,residual
    y=y.reshape(len(t),16,6).astype('f')
    dx=(y.astype('d')-base[:,None]).astype('f')
    y[~valid]=0.;dx[~valid]=0.
    older=prev['world'][t,:2,:6].numpy()
    assert torch.equal(prev['mask'][t,:2],torch.tensor(valid[:,[3,15]]))
    idx=valid[:,[3,15]]
    old_error=abs((dx[:,[3,15]]-older)[idx]).max()
    assert old_error<5e-6,(e,old_error)
    entry=dict(episode=e,action_hash=row['action_hash'],frames=n,split='train',measured=record is not None,leads=LEADS,ix=torch.from_numpy(t),
        origin=torch.from_numpy(base.astype('f')),tcp=torch.from_numpy(y),delta=torch.from_numpy(dx),mask=torch.from_numpy(valid))
    err=dict(public_max=public_error,origin_max=cached_error,world_max=residual,previous_max=old_error)
    meta=dict(episode=e,action_hash=row['action_hash'],frames=n,split='train',measured=record is not None,starts=len(t),
        ix_sha256=npdigest(t),views=counts,valid=valid.sum(0),errors=err)
    return entry,meta
def run():
    assert __debug__
    torch.set_num_threads(1)
    rows,measured,vw=groups()
    rows.sort(key=lambda r:(int(r['episode'])not in measured,int(r['episode'])))
    for base in (TCP,READY):base.mkdir(exist_ok=True,parents=True)
    assert not (TARGET/'index.json').exists()
    code=sha(Path(__file__))
    start=time.monotonic()
    for j,row in enumerate(rows):
        e=int(row['episode'])
        path=TCP/f'{e:03}.pt';done=READY/f'{e:03}.json'
        assert allowed(TARGET)
        if done.exists():
            r=read(done)
            assert r['action_hash']==row['action_hash'] and r['sha256']==sha(path) and r['source_sha256']==code
        else:
            entry,meta=target(row,measured,vw)
            digest=published(path,entry)
            copy=load(path)
            for k,v in entry.items():
                if torch.is_tensor(v):assert torch.equal(copy[k],v)
                else:assert copy[k]==v
            emit(done,dict(meta,source_sha256=code,sha256=digest))
        if j%50==0 or j==215:print(j+1,'of',len(rows),'elapsed',round(time.monotonic()-start,1),flush=True)
    print('Stored',len(rows),flush=True)
if __name__=='__main__':run()
