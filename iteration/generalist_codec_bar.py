"""Action-hash-locked training supervision. Never provide measured scene states to an actor."""
import sys,time,json,hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from generalist_codec_sync_data import TARGET as SYNC,INPUT,load,emit,sha,published,read,allowed,train_rows,ORIG
from generalist_codec_open import HANDLE,HINGE,GEO,fingers
from geometry import fk
BAR=SYNC.parent/'bar-v1'
TRAIN=BAR/'train'
OPEN=SYNC.parent/'opening-v1'
sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
import h5py
def body_rot(p):return Rotation.from_quat(np.array(p[:,3:],dtype='d')).as_matrix()
def world_handles(fixture,angle):
    # Use measured fixture transform at every step. Geometry offsets are intrinsic
    # USD object dimensions. No per-scene location is presumed fixed.
    R=body_rot(fixture)
    lid=Rotation.from_euler('x',-np.array(angle,dtype='d')[:,None]).as_matrix()
    hinge=HINGE-np.array(GEO['origin'])
    local=hinge+np.einsum('nij,hj->nhi',lid,HANDLE)
    return fixture[:,:3,None].transpose(0,2,1)+np.einsum('nij,nhj->nhi',R,local)
def robot_bars(root,fixture,angle):
    W=world_handles(fixture,angle)
    return np.einsum('nji,nhj->nhi',body_rot(root),W-root[:,None,:3])
def stable_tick(z):
    # Offline approximation to the published physical stability condition, based
    # on 50 Hz finite differences, clamped angle and float32 duration accumulation.
    angle=z.astype('f').clip(0,np.float32(np.pi/2))
    speed=np.abs(np.diff(angle))/np.float32(.02)
    still=(angle[1:]>=np.float32(.4*np.pi/2))&(speed<=np.float32(.10))
    held=np.float32(0.)
    for j,ok in enumerate(still,1):
        held=held+np.float32(.02) if ok else np.float32(0.)
        if held>=1.0:return j
    return -1
def load_state(i,r):
    path=Path('pilot/original1/galbot_success.hdf5') if i==1 else ORIG/str(i)/'galbot_success.hdf5'
    n=r['frames'];t0=r['offset'];sl=slice(t0,t0+n)
    with h5py.File(path,'r')as f:
        src=f['data/demo_0']
        a=src['actions'][sl]
        assert hashlib.sha256(a.tobytes()).hexdigest()==r['action_hash']
        def st(k):
            x=np.concatenate((src['initial_state/articulation/'+k][()],src['states/articulation/'+k][()]))[sl]
            assert len(x)==n and np.isfinite(x).all()
            return x
        angle=-st('Chamber001_01/joint_position')[:,0]
        root=st('robot/root_pose')
        fixture=st('Chamber001_01/root_pose')
        q=src['obs/joint_pos'][sl]
        xyz=src['obs/eef_pos'][sl];quat=src['obs/eef_quat'][sl]
    return q,root,fixture,angle,xyz,quat
def collect(i,r,idx):
    assert r['split']==idx['split']=='train' and idx['action_hash']==r['action_hash'] and idx['measured']
    name=f'{i:03}.pt';path=SYNC/'train'/name
    assert sha(path)==idx['sha256']
    sync=load(path);ix=sync['ix'].clone()
    old=load(OPEN/'train'/name);assert old['action_hash']==r['action_hash'] and old['measured']
    q,root,fixture,angle,xyz,quat=load_state(i,r)
    stop=stable_tick(angle)
    assert stop>=old['mid']>0,(i,stop,old['mid'])
    approach=ix<=stop
    n=len(ix);use=ix.numpy()
    full=q[use];state=torch.from_numpy(full)
    valid=state.isfinite().all(1)&state.any(1)
    assert not (~valid&(ix!=0)).any()
    wrist=fk(state)[:,0].numpy()
    assert abs(wrist[:,:,:3,3].reshape(n,6)-sync['origin'].numpy()).max()<1e-6
    c,U,size=fingers(full,wrist[...,:3,3],wrist[...,:3,:3])
    realpad=c[:,[0,1],[1,0]].astype('d')
    realbar=robot_bars(root[use],fixture[use],angle[use])
    offset=realpad-realbar
    # Validate the measured link7 wrist-frame half-turn around X, both support
    # sides, and the sign of pad minus bar independently against raw HDF5.
    raw_R=Rotation.from_quat(quat[use].reshape(-1,4)).as_matrix().reshape(n,2,3,3)@np.diag([1.,-1.,-1.])
    world_pad=fingers(full,xyz[use],raw_R)[0][:,[0,1],[1,0]]
    R=body_rot(root[use])
    actual_pad=np.einsum('nji,nhj->nhi',R,world_pad-root[use,None,:3])
    reference=np.einsum('nji,nhj->nhi',R,world_pad-world_handles(fixture[use],angle[use]))
    err=np.linalg.norm(actual_pad-realpad,axis=-1).max()
    assert err<6e-6 and abs(offset-reference).max()<6e-6,(i,err)
    mask=old['pad_mask'][ix].numpy()
    assert abs((offset-old['pads'][ix].numpy())[mask]).max()<5e-6
    distance=np.linalg.norm(realbar[:,0]-realbar[:,1],axis=-1)
    assert abs(distance-np.linalg.norm(HANDLE[0]-HANDLE[1])).max()<1e-6
    bar_mask=approach[:,None].expand(-1,2).clone()
    pad_mask=bar_mask&valid[:,None]
    offset_mask=bar_mask&pad_mask
    item=dict(episode=i,frames=r['frames'],action_hash=r['action_hash'],split='train',
         stable_tick=int(stop),ix=ix,bar_mask=bar_mask,pad_mask=pad_mask,offset_mask=offset_mask,
         approach_mask=approach,proprio_valid=valid)
    for k,arr in [('bar',realbar),('pad',realpad),('offset',offset)]:
        x=torch.from_numpy(arr).float();x[~item[k+'_mask']]=0.
        assert x.isfinite().all()
        item[k]=x
    meta=dict(episode=i,split='train',action_hash=r['action_hash'],frames=r['frames'],stable_tick=int(stop),starts=n,mid=old['mid'],
          bar_count=int(bar_mask[:,0].sum()),pad_count=int(pad_mask[:,0].sum()),offset_count=int(offset_mask[:,0].sum()),
          invalid_q=int((~valid).sum()),max_pad_error=float(err),sync_sha256=idx['sha256'],index_sha256=idx['ix_sha256'])
    return item,meta
def main():
    torch.set_num_threads(1)
    assert __debug__ and allowed(BAR) and not (BAR/'index.json').exists()
    TRAIN.mkdir(exist_ok=True,parents=True)
    truth=read(INPUT/'index.json')['records']
    views={r['episode']:r for r in read(SYNC/'index.json')['records']if r['measured']}
    hashes={int(r['episode']):r['action_hash']for r in train_rows()}
    assert len(views)==len(truth)==216
    rows=[];start=time.monotonic()
    moments={k:torch.zeros(2,2,3,dtype=torch.float64)for k in ('pad','bar','offset')}
    counts={k:torch.zeros(2,dtype=torch.int64)for k in moments}
    for j,r in enumerate(truth):
        i=r['episode'];assert hashes[i]==r['action_hash'] and allowed(BAR)
        item,meta=collect(i,r,views[i]);path=TRAIN/f'{i:03}.pt';digest=published(path,item)
        data=load(path)
        for k,v in item.items():
            if torch.is_tensor(v):assert torch.equal(v,data[k])
            else:assert v==data[k]
        for k in moments:
            x=data[k].double()
            mask=data[k+'_mask']
            assert not x[~mask].any()
            moments[k]+=torch.stack([x.sum(0),x.square().sum(0)])
            counts[k]+=mask.sum(0)
        rows.append(dict(meta,sha256=digest))
        if j%40==0:print('Verified bars',j+1,round(time.monotonic()-start,1),flush=True)
    stats=dict(training=216)
    for k,(s,ss)in moments.items():
        n=counts[k][:,None];mu=s/n;sd=(ss/n-mu**2).clamp_min(0).sqrt().clamp_min(.001)
        stats.update({k+'_mean':mu.float(),k+'_std':sd.float(),k+'_count':counts[k]})
    digest=published(BAR/'stats.pt',stats)
    for r in rows:assert sha(TRAIN/f"{r['episode']:03}.pt")==r['sha256']
    meta=dict(split='train',count=len(rows),queries=sum(r['starts']for r in rows),valid_counts={k:v.tolist()for k,v in counts.items()},
         ignored_zero_proprio=sum(r['invalid_q']for r in rows),max_pad_error=max(r['max_pad_error']for r in rows),
         source_code_sha256=sha(Path(__file__)),stats_sha256=digest,sync_index_sha256=sha(SYNC/'index.json'),
         authored_sha256=sha(BASE_PATH/'intent/opening/authored.json'),records=rows,
         note='No actor inputs. L/R bar center and L/R supporting distal pad collision-box centers, in metres in robot base frame at each public observation. Signed offset is pad minus bar. Side order is left r_finger, right l_finger in authored link convention. Masks cover approach through first sustained open interval. At all-zero initial joint vectors the bar target remains valid from independent measurement, but pad and offset supervision is conservatively disabled. These all-zero rows can denote valid default pose. Stable tick estimates a physical 1 s stable interval at 50 Hz using angle finite differences, not task score.')
    emit(BAR/'index.json',meta)
    print('Locked',meta['queries'],meta['valid_counts'],meta['ignored_zero_proprio'],meta['max_pad_error'],sha(BAR/'index.json'),flush=True)
BASE_PATH=SYNC.parent
if __name__=='__main__':main()
