"""Independent CPU geometry checks of a fixed wrist frame over the full 16-tick horizon."""
import numpy as np,torch,sys
from generalist_audit_v4 import bases,flatten,six_to_rotation,units,TRACK,CACHE,unpack,require,read,write,digest,digest_file
from geometry import fk

STATS=TRACK/'fixed-poses.pt'
PINS={'iteration/generalist_spatial_codec.py':'31f6df08fe98398917069eb9c169eefbea3f5b748c07d4da2a64b14478210373',
      'iteration/generalist_spatial_stats.py':'01b51e995afaa53f916802c7bd39aafbb949e3e1ce67d372bd55d0234690477b',
      str(STATS):'85246f2936dbab326a06eeb1eb3bbe9b52d4f42a2c06b76dd73b207faff31a47'}

def stats():
    sums={};squared={};n=0
    def update(k,x):
        sums[k]=sums.get(k,0)+x.sum(axis=0)
        squared[k]=squared.get(k,0)+np.square(x).sum(axis=0)
    for row in read(CACHE/'manifest.json'):
        if row['split']!='train':continue
        i=int(row['episode'])
        d=unpack(CACHE/f'{i:03}.pt')
        track=unpack(TRACK/'train'/f'{i:03}.pt')
        assert track['split']=='train' and track['action_hash']==row['action_hash'] and not d['dev'].any()
        ix=d['ix']
        prior=track['feedback'][ix].numpy()
        y=d['target'].numpy()
        x=d['context'].numpy()
        p,r,u,v=bases(x[:,18:95],prior,ix.numpy()==0)
        target=six_to_rotation(y[:,:,6:18])
        n+=len(y)
        update('p',np.column_stack((u-p,prior[:,14:16],flatten(r.swapaxes(-2,-1)@v))))
        for label,origin,basis in [('meas',p,r),('cmd',u,v)]:
            delta=y[:,:,:6].astype(float)-origin[:,None]
            rotated=basis[:,None].swapaxes(-2,-1)@delta.reshape(len(y),16,2,3,1)
            local=basis[:,None].swapaxes(-2,-1)@target
            update(label,np.concatenate((delta,flatten(local)),axis=-1))
            update(label+'_tool',np.concatenate((rotated.reshape(len(y),16,6),flatten(local)),axis=-1))
    saved=unpack(STATS)
    assert n==saved['n']==165913
    errors={}
    for name,val in sums.items():
        avg=val/n
        std=np.sqrt(np.maximum(0.,(squared[name]-val**2/n)/(n-1)))
        if name=='p':std=np.maximum(std,.003)
        else:
            std[:,:6]=np.maximum(std[:,:6],.0015)
            std[:,6:]=np.maximum(std[:,6:],.004)
        for suffix,m in [('s',std),('m',avg)]:
            key=name+suffix
            errors[key]=float(abs(saved[key].numpy()-m).max())
    print('Checked pose moments',n,errors,flush=True)
    require(max(errors.values())<1.e-6,'pose moments mismatch')
    write('spatial-moments.json',dict(stats_sha=digest_file(STATS),windows=n,errors=errors))


def physical(flow,robot,prior_pos,prior_rot,tool):
    code=flow['code']
    raw=flow['raw']
    prior=flow['prior']
    n=len(robot['q'])
    require(raw.dtype==code.dtype==prior.dtype==np.float32 and
            raw.shape==code.shape==(n,16,24) and np.isfinite(raw).all() and np.isfinite(code).all(),'prediction ledger')
    require(prior.shape==(n,19) and np.array_equal(prior,robot['prev']),'previous command drift')
    p,r,u,v=bases(robot['q'],prior,np.arange(n)==0)
    origin=u if prior_pos else p
    basis=v if prior_rot else r
    offsets=raw[:,:,:6].astype(float)
    if tool:
        offsets=(basis[:,None]@offsets.reshape(n,16,2,3,1)).reshape(n,16,6)
    xyz=origin[:,None]+offsets
    rotation=basis[:,None]@six_to_rotation(raw[:,:,6:18])
    delta=float(abs(xyz-code[:,:,:6]).max())
    angular=float(abs(flatten(rotation)-code[:,:,6:18]).max())
    body=float(abs(units(code[:,:,18:21].astype(float))-raw[:,:,18:21]).max())
    require(delta<1.e-6,'wrong XYZ or basis')
    require(angular<4.e-6,'wrong orientation anchor or composition')
    require(body<1.e-6,'incorrect base velocity inversion')
    require(np.array_equal(raw[:,:,21:24],code[:,:,21:24]),'grip or wheel-null mismatch')
    return dict(raw_sha256=digest(raw),prior_sha256=digest(prior),max_xyz_error=delta,max_rotation_error=angular,max_body_error=body)


def tests():
    from scipy.spatial.transform import Rotation
    from generalist_pose_codec import features
    from generalist_spatial_codec import encode,absolute
    rng=np.random.default_rng(294)
    n=17
    q=rng.normal(0,.14,(n,77)).astype('f')
    prev=rng.normal(0,.5,(n,19)).astype('f')
    for j in (3,10):prev[:,j:j+4]/=np.linalg.norm(prev[:,j:j+4],axis=1,keepdims=True)
    prev[0]=0
    context=np.zeros((n,490),dtype='f')
    p,r,_,_=bases(q,prev,np.arange(n)==0)
    context[:,:6]=p
    context[:,6:18]=flatten(r)
    y=rng.normal(0,.1,(n,16,24)).astype('f')
    y[:,:,6:18]=flatten(Rotation.random(32*n,random_state=rng).as_matrix().reshape(n,16,2,3,3))
    robot=dict(q=q,prev=prev)
    x=torch.from_numpy(context)
    z=torch.from_numpy(prev)
    target=torch.from_numpy(y)
    reversed_sign=z.clone()
    for j in (3,10):reversed_sign[:,j:j+4]*=-1
    assert torch.equal(features(x,z),features(x,reversed_sign))
    count=0
    from itertools import product
    for p,r,tool in product((False,True),repeat=3):
            src=dict(prior_pos=p,prior_rot=r,tool=tool)
            raw=encode(target,x,z,p,r,tool)
            code=absolute(raw,x,z,p,r,tool)
            assert torch.allclose(code,target,rtol=1.e-6,atol=4.e-6)
            assert torch.equal(code,absolute(raw,x,reversed_sign,p,r,tool))
            flow=dict(code=code.numpy(),raw=raw.numpy(),context=context,prior=prev.copy())
            physical(flow,robot,**src)
            for key,at in [('raw',(3,2,0)),('raw',(0,0,7)),('raw',(5,1,9)),('code',(2,15,12)),
                   ('code',(1,6,17)),('code',(1,6,18)),('raw',(0,6,20)),('raw',(4,7,21)),
                   ('code',(1,6,22)),('code',(7,3,23)),('prior',(0,7)),('prior',(3,10))]:
                data=flow[key]
                old=data[at].copy()
                data[at]+=.01
                try:physical(flow,robot,**src)
                except ValueError:count+=1
                else:raise AssertionError('mutation accepted')
                finally:data[at]=old
            for key in ('prior_pos','prior_rot','tool'):
                other=src.copy();other[key]=not src[key]
                try:physical(flow,robot,**other)
                except ValueError:count+=1
                else:raise AssertionError('anchor change accepted')
    assert count==120
    print('Verified all eight reference combinations, quaternion signs and 120 corruption probes.')

if __name__=='__main__':
    torch.set_num_threads(1)
    for k,v in PINS.items():require(digest_file(k)==v,'unreviewed source '+k)
    tests()
    if '--stats' in sys.argv:stats()

