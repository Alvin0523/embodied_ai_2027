"""Independent, CPU-only validation and loader for the state-only observer experiment.
Features and targets are separate. No serving path or autonomous actions are defined.
"""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
from scipy.spatial.transform import Rotation
PROJECT=Path(__file__).resolve().parents[1]
ROOT=PROJECT/'out/recheck/generalist-render/v2'
NIGHT=ROOT.parent.parent/'night-generalist-render-v2'
def digest(p):
    with p.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def load(p):return torch.load(p,mmap=True,weights_only=True,map_location='cpu')
def location():
    j=(NIGHT/'job.id').read_text().strip()
    assert j.isdigit()
    return ROOT/j
def training_parts():
    """Only training measurements and supervision. No frame IDs, actions or held-outs."""
    d=location()
    assert (d/'verified.json').exists()
    checked=read(d/'verified.json')
    for i in ['0','1']:
        p=d/i
        assert checked['shards'][i]['summary_sha256']==digest(p/'summary.json')
        rec=read(p/'summary.json')
        for k in ['features.pt','labels.pt']:assert rec['files']['train/'+k]==digest(p/'train'/k)
        f=load(p/'train/features.pt')
        target=load(p/'train/labels.pt')['se2']
        assert set(f)=={'raw','image','att','vl','state'} and target.shape==(1024,3)
        yield f,target
def check_feature(f,n):
    assert set(f)=={'raw','image','att','vl','state'}
    assert f['raw'].shape==(n,77) and f['state'].shape==(n,132)
    assert f['vl'].shape==(n,231,2048) and f['vl'].dtype==torch.bfloat16
    assert f['att'].shape==f['image'].shape==(n,231)
    assert (f['image'].sum(1)==192).all()
    for tensor in f.values():
        assert len(tensor)==n
        for part in tensor.split(32):assert torch.isfinite(part).all()
def independent_se2(root):
    p=root.numpy().astype('d')
    R=Rotation.from_quat(p[:,3:]).as_matrix()
    heading=np.arctan2(-R[:,0,0],R[:,1,0])
    return np.stack([p[:,1]+.85,.4-p[:,0],heading],1)
def verify():
    torch.set_num_threads(1)
    d=location();plan=read(ROOT/'plan.json')
    assert plan==read(NIGHT/'plan.json') and len(plan)==2
    assert [int(v['partition']) for v in plan]==[0,1]
    for k,sha in plan[0]['files'].items():assert digest(PROJECT/k)==sha,k
    allroots=[];published={};anchor=None
    for spec in plan:
        i=str(spec['partition']);base=d/i;meta=read(base/'summary.json')
        summary_sha=digest(base/'summary.json')
        assert meta['plan_sha']==digest(ROOT/'plan.json')
        assert spec['model_sha']==meta['model_sha'] and min(meta['native_cos'])>.98
        assert digest(base/'capture.npz')==meta['capture_sha256']
        assert meta['job']==d.name and meta['partition']==int(i)
        for k,sha in meta['files'].items():assert digest(base/k)==sha,k
        validate={}
        with np.load(ROOT/'input'/i/'reference.npz') as r,np.load(base/'capture.npz') as obs:
            roots=obs['root_xyzw'];q=obs['q']
            assert np.max(np.abs(roots-r['requested_root_xyzw']))<1.e-4
            assert np.max(np.abs(q-r['q']))<1.e-4
            for key,n in [('train',1024),('heldout',128),('original',11)]:
                idx=np.flatnonzero(r['kind']==('nominal' if key=='original' else key))
                assert len(idx)==n
                p=base/key
                f=load(p/'features.pt');lab=load(p/'labels.pt')
                check_feature(f,n)
                assert set(lab)=={'root_xyzw','se2','source_observation'}
                assert np.array_equal(lab['source_observation'].numpy(),r['source_observation'][idx])
                if key=='original':
                    expected=r['requested_root_xyzw'][idx]
                    qs=r['q'][idx]
                    if anchor is None:anchor=f
                    else:
                        for k in ('raw','image','att','state'):assert torch.equal(anchor[k],f[k])
                        assert float(torch.nn.functional.cosine_similarity(anchor['vl'].flatten(1).float(),f['vl'].flatten(1).float()).min())>.98
                else:
                    expected=roots[idx];qs=q[idx]
                assert np.array_equal(lab['root_xyzw'].numpy(),expected)
                assert np.array_equal(f['raw'].numpy(),qs)
                se2=independent_se2(lab['root_xyzw'])
                assert np.max(np.abs(se2-lab['se2'].numpy()))<1.e-6
                if key!='original':
                    assert np.all(np.abs(se2)<[.10,.10,np.pi/18])
                    allroots.append(expected[:,:2])
                if key=='heldout':val=lab['se2'].double()
                if key=='original':org=lab['se2'].double()
                validate[key]=dict(rows=n,source_rows=sorted(set(int(t) for t in lab['source_observation'].tolist())),
                                   target_mean=se2.mean(0).tolist(),target_sd=se2.std(0).tolist())
        pred=load(base/'readout.pt')
        assert torch.equal(pred['actual'],torch.cat([val,org]))
        for name in ('all','head','nominal'):
            for key,selection in [('heldout',slice(0,128)),('original',slice(128,None))]:
                diff=(pred[name]-pred['actual'])[selection]
                xerr=float(diff[:,:2].norm(dim=1).mean()*1000)
                yerr=float(diff[:,2].abs().mean().rad2deg())
                assert abs(xerr-meta['readout'][name][key]['mean_xy_mm'])<.001
                assert abs(yerr-meta['readout'][name][key]['mean_yaw_deg'])<.001
        published[i]=dict(summary_sha256=summary_sha,verified=validate,readout=meta['readout'],
                          appearance=meta['floor_intensity'],projection=meta['landmark'])
        print('Verified',i,meta['native_cos'],meta['render_s'],meta['readout'],flush=True)
    unique=len(np.unique(np.concatenate(allroots),axis=0))
    assert unique==2304
    audit=dict(job=d.name,train=2048,holdout=256,unique_xy=unique,shards=published,
       note='Both shards originate in training episode 1. The held-out poses are synthetic and must remain excluded from training. Eleven original control observations are shared across partitions. This verifies observation readback and sensor representation, not trajectory feasibility.')
    tmp=d/'verified.tmp';tmp.write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
    tmp.replace(d/'verified.json')
    print('Ready',d/'verified.json',flush=True)
if __name__=='__main__':verify()
