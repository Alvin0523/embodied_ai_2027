"""Measured supervision for training only, no inference dependencies.
All future poses are expressed in the querying observation's measured root frame.
"""
from pathlib import Path
import sys,json,time,hashlib
import torch,numpy as np
from scipy.spatial.transform import Rotation
from generalist_render_archive import ROOT,ORIG,BASE,indexed,read,sha,emit,states
from generalist_codec_audit import train_rows
from geometry import mat,defaults
from night_start import allowed

TARGET=ROOT.parent/'targets-v1'
TRAIN=TARGET/'train'
READY=TARGET/'ready'
LEADS=(0,48,112)
WORLD=(4,16,48)
OBJECTS=('spongebody','Chamber002_01','Chamber002')
def load(p):return torch.load(p,mmap=True,map_location='cpu',weights_only=True)
def published(path,value):
    tmp=path.with_suffix('.tmp')
    torch.save(value,tmp);tmp.replace(path)
    return sha(path)
def indices():
    ids=list(map(int,(ORIG/'batch2.list').read_text().split()))
    rows,ix=indexed()
    assert len(ids)==215 and set(ids)==set(rows)
    one=next(r for r in train_rows() if int(r['episode'])==1)
    rows[1]=one
    assert len(rows)==216 and len(set(r['action_hash'] for r in rows.values()))==216
    return [1]+ids,rows
def source(i,r):
    assert r['split']=='train' and int(r['episode'])==i
    m=ROOT/f'{i:03}.pt'
    if i==1:
        original=Path('pilot/original1/galbot_success.hdf5')
        offset=read(m.with_suffix('.json'))['offset']
        assert offset==8 and r['batch']=='1'
        source_sha=sha(original)
    else:
        witness=read(ROOT/'ready'/f'{i:03}.json')
        original=ORIG/str(i)/'galbot_success.hdf5'
        assert witness['episode']==i and witness['split']=='train' and r['batch']=='2'
        assert witness['action_hash']==r['action_hash'] and witness['sha256']==sha(m)
        offset=witness['source_offset']
        source_sha=witness['source_sha256']
        assert source_sha==sha(original)
    prev=load(m)
    assert prev['episode']==i and prev['action_hash']==r['action_hash'] and prev['split']=='train'
    assert prev['leads']==WORLD
    n=int(r['frames'])
    sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
    import h5py
    with h5py.File(original,'r') as f:
        assert f.attrs['format_version']==1 and list(f['data'])==['demo_0']
        d=f['data/demo_0']
        def v(name):
            a=np.concatenate([d['initial_state/'+name][()],d['states/'+name][()]])[offset:offset+n]
            assert len(a)==n and np.isfinite(a).all(),name
            return a
        actions=d['actions'][offset:offset+n]
        assert hashlib.sha256(actions.tobytes()).hexdigest()==r['action_hash']
        joint=v('articulation/robot/joint_position')-np.asarray(defaults,dtype='f')
        assert np.array_equal(joint,d['obs/joint_pos'][offset:offset+n])
        root=v('articulation/robot/root_pose')
        obj=np.stack([v('rigid_object/'+k+'/root_pose') for k in OBJECTS],axis=1)
        chamber=v('articulation/Chamber001_01/joint_position')
        assert chamber.shape==(n,5)
        lid=-chamber[:,0]
    # Retain the physical angle, without thresholding or assigning a discrete task stage.
    assert lid.min()>-.05 and lid.max()<1.64
    grip=-actions[:,14:16]
    assert (abs(grip)==1).all()
    return root,obj,lid,grip,prev,source_sha,offset
def make(root,obj,lid,grip,prev):
    n=len(root)
    assert root.shape==(n,7) and obj.shape==(n,3,7)
    for pos in (root,obj):
        assert np.max(abs(np.linalg.norm(pos[...,3:],axis=-1)-1))<1e-4
    R=mat(torch.tensor(root[:,3:],dtype=torch.float64));p=torch.tensor(root[:,:3],dtype=torch.float64)
    objs=torch.tensor(obj,dtype=torch.float64);axis=mat(objs[:,:,3:])
    idx=torch.arange(n)[:,None]+torch.tensor(LEADS)
    valid=idx<n
    ix=idx.clamp_max(n-1)
    xyz=torch.einsum('nji,nlkj->nlki',R,objs[ix][...,:3]-p[:,None,None])
    rot=R.transpose(-2,-1)[:,None,None]@axis[ix]
    feature=torch.cat((xyz,rot[...,:2,:].flatten(-2)),dim=-1).flatten(-2)
    y=torch.cat((torch.from_numpy(lid)[ix][...,None],feature.float(),torch.from_numpy(grip)[ix]),dim=-1)
    assert y.shape==(n,3,30) and torch.isfinite(y).all()
    assert torch.equal(y[:,1,-2:],prev['world'][:,2,9:])
    assert torch.equal(valid[:,1],prev['mask'][:,2])
    y[~valid]=0.
    world=prev['world'].clone();world[~prev['mask']]=0.
    return dict(prev,world=world,interactive=y,interactive_mask=valid,interactive_leads=LEADS)
def check(out,root,obj,lid,grip):
    n=len(root)
    R=Rotation.from_quat(root[:,3:]).as_matrix()
    p=root[:,:3].astype('d')
    objrot=Rotation.from_quat(obj[...,3:].reshape(-1,4)).as_matrix().reshape(n,3,3,3)
    axis=out['se2'].numpy()
    assert np.max(abs(axis[:,0]-(root[:,1]+.85)))<1e-6
    assert np.max(abs(axis[:,1]-(.4-root[:,0])))<1e-6
    assert np.max(abs(np.arctan2(-R[:,0,0],R[:,1,0])-axis[:,2]))<1e-6
    for key,mask,leads in [('interactive','interactive_mask',LEADS),('world','mask',WORLD)]:
        z=out[key].numpy();ok=out[mask].numpy()
        assert ok.dtype==bool and z.dtype==np.float32 and np.isfinite(z).all() and not z[~ok].any()
        assert np.array_equal(ok,np.arange(n)[:,None]+leads<n)
        for j,t in enumerate(leads):
            assert np.array_equal(z[:n-t,j,-2:],grip[t:])
    y=out['interactive'].numpy()
    residual_pos=0.;residual_rot=0.
    for j,t in enumerate(LEADS):
        use=slice(0,n-t)
        assert np.array_equal(y[use,j,0],lid[t:])
        packed=y[use,j,1:28].reshape(n-t,3,9).astype('d')
        xyz=packed[...,:3]
        rows=packed[...,3:].reshape(n-t,3,2,3)
        axes=np.concatenate((rows,np.cross(rows[:,:,0],rows[:,:,1])[:,:,None,:]),axis=-2)
        recovered=(R[use,None]@xyz[...,None])[...,0]+p[use,None]
        recovered_axes=R[use,None]@axes
        residual_pos=max(residual_pos,float(abs(recovered-obj[t:,:,:3]).max()))
        residual_rot=max(residual_rot,float(abs(recovered_axes-objrot[t:]).max()))
    assert residual_pos<2e-6 and residual_rot<2e-6
    return residual_pos,residual_rot
def process(i,r):
    dest=TRAIN/f'{i:03}.pt';ready=READY/f'{i:03}.json'
    if ready.exists():
        a=read(ready)
        assert a['sha256']==sha(dest) and a['action_hash']==r['action_hash'] and a['episode']==i
        return a
    root,obj,lid,grip,prev,source_sha,offset=source(i,r)
    out=make(root,obj,lid,grip,prev)
    digest=published(dest,out)
    rp,ro=check(load(dest),root,obj,lid,grip)
    meta=dict(episode=i,split='train',frames=len(root),action_hash=r['action_hash'],offset=offset,source_sha=source_sha,
              sha256=digest,max_xyz_err=rp,max_rot_err=ro,angle_range=[float(lid.min()),float(lid.max())],
              interactive_counts=out['interactive_mask'].sum(0).tolist(),world_counts=out['mask'].sum(0).tolist())
    emit(ready,meta)
    return meta
def summarize(rows):
    assert len(rows)==216
    stats={};sums={};counts={}
    for r in rows:
        p=TRAIN/f"{r['episode']:03}.pt"
        assert sha(p)==r['sha256']
        d=load(p)
        for key,mask in [('interactive','interactive_mask'),('se2',None),('world','mask')]:
            x=d[key].double()
            ok=d[mask] if mask else torch.ones(len(x),dtype=torch.bool)
            assert not x[~ok].any()
            moments=torch.stack([x.sum(0),x.square().sum(0)])
            sums[key]=sums.get(key,0)+moments
            counts[key]=counts.get(key,0)+ok.sum(0)
    for key,(total,ss) in sums.items():
        n=counts[key][...,None]
        mu=total/n
        sd=(ss/n-mu.square()).clamp_min(0.).sqrt().clamp_min(.02)
        stats[key+'_mean']=mu.float();stats[key+'_std']=sd.float();stats[key+'_count']=counts[key]
    assert counts['se2'].item()==1234846
    for key,leads in [('interactive',LEADS),('world',WORLD)]:
        assert counts[key].tolist()==[1234846-216*t for t in leads]
    assert stats['se2_mean'].shape==(3,) and stats['interactive_std'].shape==(3,30)
    stats.update(training=216,leads=WORLD,interactive_leads=LEADS)
    return stats
def run():
    assert __debug__ and sys.argv[1:] in (['--ready'],['--follow'])
    torch.set_num_threads(1)
    ids,rows=indices();start=time.monotonic();done={}
    for p in (TRAIN,READY):p.mkdir(exist_ok=True,parents=True)
    while time.monotonic()-start<2700:
        before=len(done)
        for i in ids:
            if i in done or (i!=1 and not (ROOT/'ready'/f'{i:03}.json').exists()):continue
            assert allowed(TARGET) and allowed(ROOT)
            done[i]=process(i,rows[i])
            if len(done)%10==0:print('Validated target rows',len(done),i,flush=True)
        if len(done)>before:
            emit(TARGET/'progress.json',dict(completed=len(done),expected=len(ids),rows=sum(m['frames']for m in done.values())))
            print('Measured state targets',len(done),'of',len(ids),flush=True)
        if len(done)==len(ids):
            ordered=[done[i]for i in ids]
            stats=summarize(ordered)
            digest=published(TARGET/'stats.pt',stats)
            meta=dict(split='train',count=len(ids),rows=stats['se2_count'].item(),stats_sha256=digest,source_code_sha256=sha(Path(__file__)),
                      interactive_leads=LEADS,leads=WORLD,interactive_counts=stats['interactive_count'].tolist(),world_counts=stats['world_count'].tolist(),
                      max_xyz_error=max(r['max_xyz_err'] for r in ordered),max_rot_error=max(r['max_rot_err'] for r in ordered),
                      object_sequence=OBJECTS,records=ordered)
            emit(TARGET/'index.json',meta)
            print('COMPLETE',{k:v for k,v in meta.items()if k!='records'},flush=True)
            return
        if sys.argv[1:]!=['--follow']:return
        time.sleep(12)
    raise RuntimeError('Still waiting for upstream training material')
if __name__=='__main__':run()
