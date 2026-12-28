"""Train and public rollout reset checks without running a policy."""
import sys
from pathlib import Path
import av
import numpy as np
import torch
from generalist_codec_audit import train_rows,load,save
from generalist_codec_check import read_first,FRAMES
from generalist_codec_tracks import quant
from generalist_data import D
from generalist_codec import accepted,fk
from ground_data import CAMS

def metrics(q,b):
    x=fk(q)[:,0,:,:3,3]
    neutral=fk(torch.zeros(1,77))[:,0,:,:3,3]
    return dict(n=len(q),base_l2=quant(b.norm(dim=1)),base_over_02=float((b.norm(dim=1)>.02).float().mean()),
                q_all_zero=int((q==0).all(1).sum()),wrist_mm_to_zero=quant((x-neutral).norm(dim=-1)*1000),
                passive_max=quant(q[:,6:46].abs().amax(1)),arm_max=quant(q[:,50:65].abs().amax(1)),
                left_grip=quant(q[:,65]),right_grip=quant(q[:,69]))

def original(row):
    assert row['split']=='train' and int(row['episode'])==1
    _,a,q,_=load(row)
    sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
    import h5py
    with h5py.File('pilot/original1/galbot_success.hdf5','r') as f:
        x=f['data/demo_0']
        assert np.array_equal(a,x['actions'][8:8+len(a)])
        assert np.array_equal(q,x['obs/joint_pos'][8:8+len(a)])
        start=accepted(torch.from_numpy(x['obs/actions'][8]))[16:]
        d=FRAMES/'001.npz'
        media={}
        with np.load(d) as z:
            ix=z['ix']
            picks=np.linspace(0,len(ix)-1,11).round().astype(int)
            for key in CAMS:
                frames=z[key][picks]
                source=x['obs/'+key]
                diffs=[]
                for t,frame in zip(ix[picks],frames):
                    base=t+8
                    options=source[base-3:base+4]
                    diff=np.mean(np.abs(options.astype(np.float32)-frame),axis=(1,2,3))
                    diffs.append(diff)
                diffs=np.stack(diffs)
                media[key]=dict(offsets=list(range(-3,4)),mean_per_offset=diffs.mean(0),best_per_row=np.argmin(diffs,axis=1)-3,
                                nominal_within_1_gray_of_min=int((diffs[:,3]<=diffs.min(1)+1.).sum()))
    return dict(base_before_first_retained=start,ix=ix[picks],media=media)

def run():
    torch.set_num_threads(1)
    rows=train_rows()
    q=[];b=[];lane=[];truth=[];edges=[]
    for r in rows:
        d=torch.load(D/f"{int(r['episode']):03}.pt",mmap=True,weights_only=True,map_location='cpu')
        assert not d['dev'].any() and d['ix'][0]==0
        q.append(d['context'][0,18:95].clone())
        b.append(d['target'][0,0,18:21].clone())
        truth.append(d['target'][0,:4,18:21].clone())
        lane.append(int(r['batch']))
        edges.append(d['ix'][:4].clone())
    q,b,lane,truth,edges=[torch.stack(x) if x is not lane else torch.tensor(x) for x in [q,b,lane,truth,edges]]
    src=dict(all=metrics(q,b),by_batch={str(k):metrics(q[lane==k],b[lane==k]) for k in range(1,5)},
             t4_included=int((edges==4).any(1).sum()),t8_included=int((edges==8).any(1).sum()),
             starts=edges[:2],mean_base=b.mean(0),std_base=b.std(0))
    root=Path('out/recheck')
    dev=[]
    for p in sorted(root.glob('night-generalist-live-*/[0-9]*/[0-9]*/robot.npz')):
        with np.load(p) as d:
            qi=d['q'][0].copy()
            assert not d['prev'][0].any()
        with np.load(p.parent/'trace.npz') as d:
            action=d['cmd'][0].copy()
        dev.append((qi,action))
    qr=torch.from_numpy(np.stack([d[0] for d in dev]))
    ar=torch.from_numpy(np.stack([d[1] for d in dev]))
    br=accepted(ar)[:,16:19]
    live=metrics(qr,br)
    live.update(command=br,unique_q=len(qr.unique(dim=0)))
    stats=torch.load(D/'stats.pt',map_location='cpu',weights_only=True)
    gap=(qr[:,None]-q[None])/stats['hs'][18:95]
    live['closest_context_norm']=quant(gap.norm(dim=-1).amin(1))
    base_first=truth.mean(1)
    corr={}
    # Fit a training-only ridge diagnostic to assess whether reset joints can reveal motion.
    for name,idx in [('all',list(range(77))),('passive',list(range(6,46))),('arm',list(range(50,65)))]:
        pred=[];gt=[];mean=[]
        for k in range(5):
            test=torch.arange(len(q))%5==k
            x=q[:,idx].double()
            x=(x-x[~test].mean(0))/x[~test].std(0).clamp_min(1.e-6)
            x=torch.cat((x,torch.ones(len(x),1)),1)
            y=base_first.double()
            w=torch.linalg.solve(x[~test].T@x[~test]+torch.eye(x.shape[1])*20.,x[~test].T@y[~test])
            pred.append(x[test]@w);gt.append(y[test]);mean.append(y[~test].mean(0).expand(int(test.sum()),-1))
        p,g,z=map(torch.cat,(pred,gt,mean))
        corr[name]=dict(mse=float((p-g).square().mean()),mean_mse=float((z-g).square().mean()),
                        r2=float(1-(p-g).square().sum()/(z-g).square().sum()))
    h5=original(next(r for r in rows if int(r['episode'])==1))
    save('reset.json',dict(train=src,dev=live,ridge_5fold_train=corr,h5=h5))
    print('TRAIN',src['all'],'t4',src['t4_included'],'t8',src['t8_included'])
    print('LIVE',live,'RIDGE',corr)
    print('HDF5',h5)
if __name__=='__main__':run()
