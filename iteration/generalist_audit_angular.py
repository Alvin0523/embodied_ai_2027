"""Measure previous-command reliability from synchronized observations. No policy calls."""
from generalist_audit_drift import TICKS,WINDOWS,BASE,D,read,write,load,digest,npz
from geometry import fk,mat
from pathlib import Path
import numpy as np
import torch

def sample(q,a):
    measured=fk(torch.tensor(q))[:,0].numpy().astype(float)
    pose=a[:,:14].reshape(len(a),2,7).astype(float)
    rot=mat(torch.from_numpy(pose[:,:,3:])).numpy()
    ref=measured[:,:,:3,:3]
    now=rot[TICKS]
    prev=rot[TICKS-1]
    def angle(r,s):
        return np.rad2deg(np.arccos(np.clip(((r*s).sum((-1,-2))-1)/2,-1,1)))
    def gap(x,y):return np.linalg.norm(x-y,axis=2)*1000
    pos=measured[:,:,:3,3]
    u=pose[TICKS,:,:3]
    v=pose[TICKS-1,:,:3]
    # Distinguish the discontinuity when refreshing a command from motion within an open chunk.
    internal=np.stack([angle(rot[TICKS+j],rot[TICKS+j-1]) for j in (1,2,3)]).mean(0)
    steps=dict(deg_lag=angle(ref,prev),deg_prior=angle(now,prev),deg_measured=angle(now,ref),
               mm_lag=gap(pos,v),mm_prior=gap(u,v),mm_measured=gap(u,pos),internal=internal)
    return np.stack(list(steps.values()),axis=-1)

def training():
    path=D/'angular-train.npz'
    if path.is_file():
        with np.load(path) as f:return f['data']
    rows=read(BASE/'night-generalist-approach/train/index.json')['episodes']
    data=[]
    for r in rows:
        assert r['split']=='train'
        _,a,q=load(int(r['episode']))
        assert not q[0].any() and digest(a)==r['action_hash']
        data.append(sample(q[TICKS],a))
    assert len(data)==131
    values=np.stack(data)
    np.savez(path,data=values)
    return values

def live(folder):
    d=Path(folder)
    z=npz(d,'robot')
    t=np.searchsorted(z['tick'],TICKS)
    assert np.array_equal(z['tick'][t],TICKS)
    cmd=npz(d,'trace')['cmd']
    prior=z['prev'][t]
    assert np.allclose(cmd[TICKS-1,:16],prior[:,:16],atol=1.e-6,rtol=0.)
    return sample(z['q'][t],cmd)

def longrun(mask):
    # Maximum continuous time above the threshold, in control ticks.
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
    return int(np.max(edges[:,1]-edges[:,0],initial=0)*4)

def summarize(x,ref):
    result={}
    for label,mask in WINDOWS.items():
        z=x[:,mask]
        v={}
        for j,k in enumerate(('angle_lag','angle_jump','angle_to_command','mm_lag','mm_jump','mm_to_command','angle_inside_chunk')):
            quantity=z[:,:,:,j]
            threshold=np.percentile(ref[:,mask][:,:,:,j],95,axis=0)
            high=quantity>threshold
            mean_by_trial=np.median(quantity,axis=1)
            v[k]=dict(p50_p90_p99=np.round(np.percentile(quantity,[50,90,99],axis=(0,1)),4).tolist(),
                above_train_p95=np.round(high.mean((0,1)),4).tolist(),
                trial_median=np.round(mean_by_trial,4).tolist(),
                continuous_ticks_above_train_p95=[[longrun(h[:,hand]) for hand in (0,1)] for h in high])
        result[label]=v
    return result

def main():
    torch.set_num_threads(1)
    ref=training()
    groups={'v1':[],'v2':[]}
    ids={'v1':[],'v2':[]}
    for prefix,name in [('live','v1'),('trial','v2')]:
        for archive in sorted(D.glob('night-generalist-'+prefix+'-*.json')):
            for row in read(archive)['rows']:
                if row['source_reviewed']:
                    ids[name].append(row['folder'])
                    groups[name].append(live(row['folder']))
    profile={'train':summarize(ref,ref)}
    for key,parts in groups.items():
        if parts:profile[key]=summarize(np.stack(parts),ref)
    write('angular.json',dict(ids=ids,profile=profile,
        note='At query t, lag is the geodesic angle or XYZ difference between last accepted command t-1 and measured wrist at t. Jump is from previous command to current. Live current commands are model outputs, and never references for expert accuracy.'))
    for k,v in profile.items():
        for w in ('early','contact'):
            data=v[w]
            print(k,w,[(p,data[p]['p50_p90_p99'][0],data[p]['above_train_p95']) for p in ('angle_lag','angle_jump','angle_to_command','mm_lag')])
if __name__=='__main__':main()

