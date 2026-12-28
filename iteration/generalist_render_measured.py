"""Derive offline training witnesses and measured motion supervision from original state archives.
Runs only on an explicit training ID with exact agreement to the public retained frames.
No scene state is handed to a controller or inserted into a public observation.
"""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import torch
from generalist_codec_audit import train_rows,load
from generalist_render_features import pose
from geometry import fk,mat,defaults
LEADS=(4,16,48)
ROOT=Path('out/recheck/generalist-render/measured')
def match(q,recorded):
    # Use all 77 channels. Reject starts with repeated or near-identical histories.
    if q.ndim!=2 or recorded.ndim!=2 or recorded.shape[1]!=77:raise ValueError('Expected synchronized joint positions')
    n=len(q);maxoff=len(recorded)-n
    if maxoff<0:raise ValueError('Missing one or more retained training states')
    tol=2.e-6
    best=[]
    probe=np.unique(np.linspace(0,n-1,31).round().astype(int))
    for j in range(maxoff+1):
        err=float(np.abs(recorded[j+probe]-q[probe]).max())
        if err<=tol:
            err=float(np.abs(recorded[j:j+n]-q).max())
            if err<=tol:best.append((j,err))
    if len(best)!=1:raise ValueError(f'Expected exactly one unambiguous frame offset, got {best}')
    return best[0]
def labels(q,actions,root):
    n=len(q)
    assert len(actions)==len(root)==n and root.shape==(n,7)
    assert np.isfinite(root).all() and np.max(abs(np.linalg.norm(root[:,3:],axis=1)-1))<1.e-4
    t=torch.arange(n);u=t[:,None]+torch.tensor(LEADS);ok=u<n;u=u.clamp_max(n-1)
    p=torch.tensor(root[:,:3],dtype=torch.float64)
    R=mat(torch.tensor(root[:,3:],dtype=torch.float64))
    start=fk(torch.from_numpy(q))[:,0,:,:3,3].double()
    wrist=p[:,None]+torch.einsum('nij,nkj->nki',R,start)
    change=torch.einsum('nji,nlkj->nlki',R,wrist[u]-wrist[:,None]).flatten(-2)
    base=torch.einsum('nji,nlj->nli',R,p[u]-p[:,None])
    orientation=R[:,None].transpose(-1,-2)@R[u]
    turn=torch.atan2(orientation[:,:,1,0],orientation[:,:,0,0])
    targets=torch.cat([change.float(),base[:,:,:2].float(),turn[:,:,None].float(),-torch.from_numpy(actions)[u,14:16]],dim=2)
    assert targets.shape==(n,len(LEADS),11) and torch.isfinite(targets).all()
    return dict(world=targets,mask=ok,se2=torch.from_numpy(pose(root)),leads=LEADS)
def compare(ann,old):
    assert ann['leads']==old['leads'] and torch.equal(ann['mask'],old['mask'])
    assert torch.equal(ann['world'][:,:,9:],old['world'][:,:,9:])
    diff=(old['world']-ann['world']).double()
    def stats(a):
        if not a.numel():return []
        return [round(float(x),4) for x in torch.quantile(a.flatten(),torch.tensor([.5,.90,.99],dtype=torch.double))]
    out={}
    for j,l in enumerate(LEADS):
        ok=ann['mask'][:,j]
        moving=ok&(ann['world'][:,j,6:8].norm(dim=1)>.02)
        d=diff[:,j]
        wrist=d[:,:6].reshape(len(d),2,3).norm(dim=2)*1000
        base=d[:,6:8].norm(dim=1)*1000
        out[l]=dict(wrist=stats(wrist[ok]),body=stats(base[ok]),turn=stats(d[ok,8].abs().rad2deg()),
                    moving_count=int(moving.sum()),moving_wrist=stats(wrist[moving]),moving_body=stats(base[moving]),
                    moving_turn=stats(d[moving,8].abs().rad2deg()))
    return out
def read_state(path,ep):
    rows={int(row['episode']):row for row in train_rows()}
    row=rows[ep]
    assert row['split']=='train'
    _,actions,q,_=load(row)
    n=len(q)
    sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
    import h5py
    with h5py.File(path,'r') as f:
        assert f.attrs.get('format_version')==1 and list(f['data'])==['demo_0']
        d=f['data/demo_0']
        robot='articulation/robot/'
        def series(name):
            return np.vstack([d['initial_state/'+robot+name][()],d['states/'+robot+name][()]])
        positions=series('joint_position')
        root=series('root_pose')
        assert len(root)==len(positions)
        aligned=positions-np.asarray(defaults,dtype='f')
        offset,err=match(q,aligned)
        if 'obs/joint_pos' in d:assert np.array_equal(d['obs/joint_pos'][offset:offset+n],q)
        if 'actions' in d:assert hashlib.sha256(d['actions'][offset:offset+n].tobytes()).hexdigest()==row['action_hash']
        seed_pose=root[0].copy()
        root=root[offset:offset+n].copy()
    data=labels(q,actions,root)
    old=torch.load(Path('out/recheck/generalist/tracks-v1/train')/f'{ep:03}.pt',map_location='cpu',weights_only=True,mmap=True)
    assert old['split']=='train' and old['episode']==ep and old['action_hash']==row['action_hash']
    stats=compare(data,old)
    data.update(action_hash=row['action_hash'],episode=ep,split='train')
    report=dict(episode=ep,action_hash=row['action_hash'],offset=offset,max_joint_error=err,
                orig_frames=len(positions)-1,retained=n,initial_xyzw=seed_pose.tolist(),retained_origin=root[0].tolist(),
                se2_retained=data['se2'][0].tolist(),errors=stats,
                note='Absolute differences against command-integrated tracks-v1. Per lead [p50,p90,p99]. Translational errors in mm and angular errors in degrees. Moving selects measured root translation above 20 mm. Only labels are computed.')
    return data,report
def main():
    torch.set_num_threads(1)
    assert __debug__ and len(sys.argv) in (1,3)
    ep,path=(1,'pilot/original1/galbot_success.hdf5') if len(sys.argv)==1 else (int(sys.argv[1]),sys.argv[2])
    ann,report=read_state(path,ep)
    ROOT.mkdir(parents=True,exist_ok=True)
    file=ROOT/f'{ep:03}.pt'
    if not file.exists():
        tmp=file.with_suffix('.tmp')
        torch.save(ann,tmp);tmp.replace(file)
        file.with_suffix('.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    else:
        old=torch.load(file,map_location='cpu',weights_only=True)
        for k in ('world','mask','se2'):assert torch.equal(ann[k],old[k])
    print('Verified',ep,report['offset'],report['max_joint_error'],report['errors'])
if __name__=='__main__':main()
