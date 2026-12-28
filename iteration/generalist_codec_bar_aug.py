"""Verify synthetic training-only camera observations and read out root-frame bar locations."""
from generalist_codec_bar import *
from generalist_render_verify import location,training_parts,digest
from generalist_trajectory_data import caches,J,D
from torch.nn.functional import layer_norm
AUG=BAR/'aug'
OFF=(0,12,24,48,80,112,-64,-32,-16,0,16,48)
def head(v,take):
    z=v['vl'][take]
    m=v['image'][take].bool()
    assert (m.sum(1)==192).all()
    return layer_norm(z[m].reshape(len(z),3,4,2,4,2,2048)[:,0].float().mean((2,4)),(2048,)).flatten(1)
def aug():
    d=location();checked=read(d/'verified.json')
    assert d.name=='95331' and checked['train']==2048
    original=Path('pilot/original1/galbot_success.hdf5')
    with h5py.File(original,'r')as f:
        z=f['data/demo_0']
        def st(k):
            name='articulation/Chamber001_01/'+k
            return np.concatenate((z['initial_state/'+name][()],z['states/'+name][:30]))
        scene=st('root_pose');theta=-st('joint_position')[:,0];q=z['obs/joint_pos'][:31]
    parts=[]
    for i,(features,se2)in enumerate(training_parts()):
        label=load(d/str(i)/'train/labels.pt')
        src=label['source_observation'].numpy();actual=label['root_xyzw'].numpy()
        assert set(src)==set(range(0,32,4))and np.allclose(q[src],features['raw'].numpy(),atol=1.e-4)
        assert np.max(abs(theta[src]))<.01
        bars=robot_bars(actual,scene[src],theta[src])
        rec=read(d/str(i)/'summary.json')['readback']
        assert max(rec.values())<1.e-4
        X=torch.cat([head(features,b)for b in torch.arange(len(src)).split(32)])
        parts.append(dict(x=X,y=torch.tensor(bars),src=label['source_observation'],shard=torch.full((len(src),),i)))
    return {k:torch.cat([p[k] for p in parts])for k in parts[0]}
def demos():
    data=read(BAR/'index.json')['records'];views=list(caches(('dense','edges','approach')))
    rows=[];start=time.monotonic()
    for i,record in enumerate(data):
        e=record['episode']
        if e==1:continue
        name=f'{e:03}.pt'
        y=load(TRAIN/name)
        assert y['split']=='train' and record['sha256']==sha(TRAIN/name)
        op=load(OPEN/'train'/name)
        pre=torch.tensor(OFF[:6]);near=op['onset']+torch.tensor(OFF[6:])
        assert near.min()>=0
        schedule=torch.cat([pre,near])
        # Remove duplicated requests, preserving split membership only for unique queries.
        target,inv=schedule.unique(sorted=True,return_inverse=True)
        paths=[(J/name,D/name)]+[(p/'features'/name,p/'aligned-v1'/name)for _,p,idx in views if e in idx and idx[e]['new_windows']]
        groups=[(p,load(m)['ix'])for p,m in paths];order=torch.cat([b for _,b in groups]).argsort()
        ix=torch.cat([b for _,b in groups])[order]
        assert torch.equal(ix,y['ix'])
        at=torch.searchsorted(ix,target,right=True)-1
        use,indices=at.unique(return_inverse=True)
        assert y['bar_mask'][use].all() and (target-ix[at]).max()<16
        ids,back=order[use].unique(return_inverse=True)
        seq=[];offset=0
        for p,b in groups:
            take=ids[(ids>=offset)&(ids<offset+len(b))]-offset;offset+=len(b)
            if not len(take):continue
            f=load(p);assert torch.equal(f['ix'],b)and(f['episode']==e).all()
            seq.append(head(f,take))
        x=torch.cat(seq)[back];t=ix[use]
        role=op['active']
        rows.append(dict(x=x,y=y['bar'][use].double(),ep=torch.full_like(t,e),role=torch.full_like(t,role),
             ix=t,offset=t-op['onset'],first=torch.full_like(t,int(not y['proprio_valid'][0]))))
        if i%60==0:print(i,round(time.monotonic()-start,1),flush=True)
    return {k:torch.cat([p[k]for p in rows])for k in rows[0]}
def main():
    torch.set_num_threads(1);AUG.mkdir(exist_ok=True,parents=True)
    for name,func in [('synthetic',aug),('actual',demos)]:
        dest=AUG/f'{name}.pt'
        if not dest.exists():
            data=func()
            published(dest,data)
        print(name,len(load(dest)['y']),flush=True)
    a=load(AUG/'actual.pt');s=load(AUG/'synthetic.pt')
    assert a['ep'].unique().numel()==215 and (a['ep']!=1).all()
    x=torch.cat((a['x'],s['x']));g=(x@x.T)/x.shape[1]
    assert g.isfinite().all() and (g.diag()-.999).abs().max()<.012
    published(AUG/'grams.pt',g.double())
    print('Ready',g.shape,flush=True)
if __name__=='__main__':main()
