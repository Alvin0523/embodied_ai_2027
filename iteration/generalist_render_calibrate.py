"""Train-only calibration check. Hold out complete sponge-pose groups on real reset anchors."""
import numpy as np,torch
from pathlib import Path
from generalist_render_verify import read,location
from generalist_render_combined import get,real_queries
from night_generalist_render import PROJECT,emit

def metrics(err):
    e=err[:,:2].norm(dim=1)*1000
    a=err[:,2].abs().rad2deg()
    return [round(float(v),3) for v in (e.mean(),a.mean(),e.quantile(.95),a.quantile(.95))]
def folds():
    p=PROJECT/'out/recheck/generalist-render'
    rows=read(p/'targets-v1/index.json')['records']
    samples=[r['episode'] for r in rows if r['offset']==0]
    assert len(samples)==131
    geom=np.array([read(p/'measured/ready'/f'{i:03}.json')['geometry']['sponge']['initial'] for i in samples])
    unique,group=np.unique(geom.round(5),axis=0,return_inverse=True)
    perm=np.random.default_rng(749112).permutation(len(unique))
    return torch.from_numpy(perm[group]%5),len(unique)
def run():
    torch.set_num_threads(1)
    d=location()
    orig=real_queries()
    states,num=folds()
    train=[get(d,i,'train') for i in (0,1)];test=[get(d,i,'heldout')for i in (0,1)]
    x,y=[torch.cat([v[i] for v in train+test+[orig]])for i in (0,1)]
    assert len(y)==2435 and orig[1].abs().max()<1.e-6
    assert states.unique().numel()==5
    tr=torch.arange(2048);te=torch.arange(2048,2304);real=torch.arange(2304,len(y))
    outcome={}
    for camera,z in [('head',x[:,0]),('all',x)]:
        vec=z.flatten(1)
        vec=vec-vec[:2048].mean(0)
        vec=vec/vec[:2048].square().sum(1).mean().sqrt()
        G=(vec@vec.T).double()
        K=G[:2048,:2048]+.1*torch.eye(2048,dtype=torch.double)
        # Common synthetic domain normalizer. Additional real anchors receive the same scale.
        inv=torch.linalg.cholesky(K)
        mu=y[:2048].mean(0)
        alpha=torch.cholesky_solve(y[:2048]-mu,inv)
        raw=mu+G[:,:2048]@alpha
        coupling=G[:,real]-G[:,:2048]@torch.cholesky_solve(G[:2048,real],inv)
        def update(weight,mask):
            ix=real[mask]
            z=coupling[ix][:,mask]+(.1/weight)*torch.eye(len(ix),dtype=torch.double)
            beta=torch.linalg.solve(z,y[ix]-raw[ix])
            return raw+coupling[:,mask]@beta
        values={'synthetic_only':dict(heldout=metrics(raw[te]-y[te]),original=metrics(raw[real]-y[real]))}
        for wt in (1.,8.):
            pred=torch.zeros_like(y[real])
            for k in range(5):
                indices=states==k
                pred[indices]=update(wt,~indices)[real[indices]]
            full=update(wt,torch.ones_like(states,dtype=torch.bool))
            values['anchor_'+str(wt)]=dict(heldout=metrics(full[te]-y[te]),original=metrics(pred-y[real]))
        print(camera,num,'groups',values,flush=True)
        outcome[camera]=values
    emit(d/'calibration.json',dict(metrics='mean XY mm, mean yaw degrees, P95 XY mm, P95 yaw degrees',
        folds=5,sponge_poses=num,results=outcome,
        note='Synthetic training draws all use one training episode. Additional 131 real training anchors have exactly the same target, so only held-out synthetic performance distinguishes real calibration from a constant predictor. Real anchors are tested in folds grouped by their initial sponge transform. No held-out simulation or policy was queried.'))
if __name__=='__main__':run()
