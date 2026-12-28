"""Extract the locked three-stream GR00T representation for offline observer losses only."""
import os,json,time
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from generalist_render_alignment import observed,predicted,info
from generalist_render_assess import mae,stats
from night_generalist_render import PROJECT,ROOT,sha,emit

V2=ROOT/'v2'
NIGHT=ROOT.parent/'night-generalist-render-v2'
CAMS=('first_person_camera_rgb','left_hand_camera_rgb','right_hand_camera_rgb')
BATCH=8
def load(p):return torch.load(p,mmap=True,map_location='cpu',weights_only=True)
def publish(folder,name,data):
    tmp=folder/(name+'.part')
    torch.save(data,tmp)
    dest=folder/name
    tmp.replace(dest)
    return sha(dest)
def pose(root):
    yaw=Rotation.from_quat(root[:,3:]).as_euler('xyz')[:,2]-np.pi/2
    return np.stack([root[:,1]+.85,.4-root[:,0],np.arctan2(np.sin(yaw),np.cos(yaw))],1).astype('f')
def audit(folder,part):
    import sys
    sys.path.append(str(PROJECT/'ecm2027_sim_track/.venv/lib/python3.12/site-packages'))
    import h5py
    with h5py.File(V2/'input'/part/'states.hdf5','r') as f:
        xyz=f['data/demo_0/states/rigid_object/spongebody/root_pose'][:,:3]
    with np.load(V2/'input'/part/'reference.npz') as z:ref={k:z[k] for k in z.files}
    with np.load(folder/'capture.npz') as z:obs={k:z[k] for k in z.files}
    initial=np.flatnonzero(ref['kind']=='nominal');repeat=np.flatnonzero(ref['kind']=='repeat')
    variant=np.flatnonzero(np.isin(ref['kind'],['train','heldout']))
    root=obs['root_xyzw'];nominal=ref['nominal_index'];dt=obs['elapsed_s']
    assert len(variant)==1152 and len(initial)==len(repeat)==11 and len(obs['q'])==1174
    validation=dict(position_max_m=float(abs(root[:,:3]-ref['requested_root_xyzw'][:,:3]).max()),
      quaternion_max=float(abs(root[:,3:]-ref['requested_root_xyzw'][:,3:]).max()),
      q_max=float(abs(obs['q']-ref['q']).max()),internal_q_max=float(obs['q_check'].max()),
      fixture_max=float(obs['object_pose_check'].max()))
    assert max(validation.values())<1.e-4,validation
    report=dict(readback=validation,render_s=float(dt[-1]),render_fps=float((len(dt)-1)/(dt[-1]-dt[0])),rgb={})
    for camera in CAMS:
        img=obs[camera]
        assert img.dtype==np.uint8 and img.shape==(1174,*ref[camera].shape[1:])
        base=mae(img[initial],ref[camera])
        rep=mae(img[initial],img[repeat])
        changed=np.concatenate([mae(img[ii],img[nominal[ii]]) for ii in np.array_split(variant,12)])
        report['rgb'][camera]=dict(original=stats(base),repeat=stats(rep),varied=stats(changed))
        assert np.median(base)<36 and np.median(rep)<16 and np.quantile(changed,.05)>0
    hp=obs[CAMS[0]]
    projected=np.stack([predicted(q,p,x) for q,p,x in zip(obs['q'],root,xyz)])
    actual=np.stack([observed(rgb) for rgb in hp])
    error=np.linalg.norm(actual-projected,axis=1)
    report['landmark']={k:info(error[ref['kind']==k]) for k in ('train','heldout','nominal')}
    report['floor_intensity']=stats(np.median(hp[:,145:191,500:622].mean(3),axis=(1,2)))
    for k in ('train','heldout'):
        r=report['landmark'][k]
        assert r['n']>=.85*sum(ref['kind']==k) and r['median']<3 and r['p95']<9,r
    emit(folder/'alignment.json',report)
    print('State and projection checks',report,flush=True)
    return obs,ref,report
def build(model,rgb,q,batch=BATCH):
    from night_start import allowed
    xs=[]
    for j in range(0,len(q),batch):
        if j%128==0:
            assert allowed(NIGHT) and allowed(ROOT) and allowed(V2)
            print('Native row',j,'of',len(q),flush=True)
        raw=torch.from_numpy(q[j:j+batch].copy())
        v=model.build({k:rgb[k][j:j+batch] for k in CAMS},raw)
        assert set(v)=={'att','image','vl','state'}
        xs.append({k:x.detach().cpu() for k,x in v.items()})
    values={k:torch.cat([x[k] for x in xs]) for k in xs[0]}
    values['raw']=torch.from_numpy(q.copy()).float()
    assert values['vl'].shape==(len(q),231,2048) and values['vl'].dtype==torch.bfloat16
    assert values['state'].shape==(len(q),132) and (values['image'].sum(1)==192).all()
    for v in values.values():
        for chunk in v.split(32):assert torch.isfinite(chunk).all()
    return values
def feature_lock(model):
    # Original train episode 1 views are used only for an extraction equivalence witness.
    from generalist_approach import read_first
    path=PROJECT/'out/joint-pilot'
    f=path/'frames/001.npz'
    rgb={k:read_first(f,k,8).copy() for k in CAMS}
    gold=load(path/'features/001.pt')
    v=build(model,rgb,gold['raw'][:8].numpy())
    for k in ('raw','image','att','state'):assert torch.equal(gold[k][:8],v[k]),k
    def checks(mask):
        a=v['vl'][mask].reshape(8,-1).float()
        b=gold['vl'][:8][mask].reshape(8,-1).float()
        return float(torch.nn.functional.cosine_similarity(a,b,dim=1).min())
    minima=[checks(v['image'].bool()),checks(torch.ones_like(v['image'],dtype=torch.bool))]
    assert min(minima)>.98,minima
    return minima
def bundle(x,idx):
    return {k:v[idx].contiguous() for k,v in x.items()}
def labels(root,ticks):
    return dict(root_xyzw=torch.from_numpy(root.copy()),se2=torch.from_numpy(pose(root)),
                source_observation=torch.from_numpy(np.asarray(ticks,dtype=np.int64)))
def spatial(v):
    chunks=[]
    for h,m in zip(v['vl'].split(32),v['image'].split(32)):
        gx=h[m.bool()].reshape(len(h),3,2,4,2,4,2048).float().mean((3,5))
        chunks.append(torch.nn.functional.layer_norm(gx,(2048,)))
    return torch.cat(chunks)
def ridge(train,heldout,anchor):
    def data(pair):
        v,d=pair
        return spatial(v),d['se2'].double()
    a,y=data(train);b,t=data(heldout);c,u=data(anchor)
    n=len(a);eval_y=torch.cat([t,u]);x=torch.cat([a,b,c])
    pred={'nominal':torch.zeros_like(eval_y)}
    for k,v in [('head',x[:,0]),('all',x)]:
        v=v.flatten(1).clone();v-=v[:n].mean(0)
        v/=v[:n].square().sum(1).mean().sqrt()
        kernel=(v@v[:n].T).double()
        mu=y.mean(0)
        w=torch.linalg.solve(kernel[:n]+.1*torch.eye(n,dtype=torch.double),y-mu)
        pred[k]=mu+kernel[n:]@w
    out={}
    for k,p in pred.items():
        def met(mask):
            err=(p-eval_y)[mask]
            return dict(n=len(err),mean_xy_mm=round(float(err[:,:2].norm(dim=1).mean()*1000),3),
                        mean_yaw_deg=round(float(err[:,2].abs().mean().rad2deg()),3))
        out[k]=dict(heldout=met(slice(0,len(t))),original=met(slice(len(t),None)),
            heldout_zero=met(torch.where(heldout[1]['source_observation']==0)[0]),
            heldout_other=met(torch.where(heldout[1]['source_observation']!=0)[0]))
    return out,dict(actual=eval_y,**pred)
def extract(folder,part):
    from joint_features import Whole
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    start=time.perf_counter()
    obs,ref,metrics=audit(folder,part)
    model=Whole()
    assert not model.net.training and not any(p.requires_grad for p in model.net.parameters())
    lock=feature_lock(model)
    print('Original training token equivalence',lock,flush=True)
    packs={};hashes={}
    for split,count in [('train',1024),('heldout',128),('original',11)]:
        if split=='original':
            i=np.flatnonzero(ref['kind']=='nominal')
            features=build(model,ref,ref['q'][i]);z=labels(ref['requested_root_xyzw'][i],ref['source_observation'][i])
        else:
            i=np.flatnonzero(ref['kind']==split)
            features=build(model,{k:obs[k][i] for k in CAMS},obs['q'][i]);z=labels(obs['root_xyzw'][i],ref['source_observation'][i])
        assert len(i)==count and (z['se2'][:,:2].abs()<.1).all()
        packs[split]=(features,z)
        sub=folder/split;sub.mkdir(exist_ok=True)
        for key,obj in [('features.pt',features),('labels.pt',z)]:
            hashes[split+'/'+key]=publish(sub,key,obj)
    results,pred=ridge(packs['train'],packs['heldout'],packs['original'])
    hashes['readout.pt']=publish(folder,'readout.pt',pred)
    metrics.update(native_cos=lock,readout=results,files=hashes,processing_seconds=time.perf_counter()-start)
    return metrics
