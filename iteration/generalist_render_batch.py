"""Training-only, coverage-balanced camera rerenders. Separate state rows for synthetic validation."""
from generalist_render_prepare import (PROJECT,SOURCE,ROOT,POSE,Q,JOINT_DEFAULT_POS,CAMS,sha,emit,load_record,states_at,varied,check)
from pathlib import Path
import hashlib,sys,json,h5py
import numpy as np
from scipy.spatial.transform import Rotation

OUT=ROOT/'v2'
TRAIN=(0,4,8,12,16,20,24,28)
VAL=(0,6,14,26)
TIMES=tuple(sorted(set(TRAIN+VAL)))
ROWS=1024+128+2*len(TIMES)
def schedule(shard):
    assert shard in (0,1)
    rng=np.random.default_rng(539211+shard)
    seq=[]
    for t in TIMES:
        seq.append((t,'nominal',None))
        for split,anchors,n in [('train',TRAIN,128),('heldout',VAL,32)]:
            if t not in anchors:continue
            # Independent random stratification. State and appearance assignments cannot
            # identify a pose. Held-out offsets never occur in the training losses.
            u=np.stack([rng.permutation(n) for _ in range(3)],axis=1)+rng.uniform(.05,.95,(n,3))
            offsets=(u*(2./n)-1.)*[.099,.099,np.deg2rad(9.9)]
            seq.extend((t,split,offset+[.40,-.85,np.pi/2]) for offset in offsets)
        seq.append((t,'repeat',None))
    assert len(seq)==ROWS
    return seq

def make(shard,src):
    dest=OUT/'input'/str(shard)
    dest.mkdir(parents=True,exist_ok=True)
    refs={t:states_at(src,t) for t in TIMES}
    items=[];q=[];ticks=[];tag=[];nom=[]
    for t,split,xyz in schedule(shard):
        base,joints=refs[t]
        row=dict(base)
        if xyz is not None:
            old=base[POSE]
            delta=xyz-np.r_[old[:2],Rotation.from_quat(old[3:]).as_euler('xyz')[2]]
            row[POSE]=varied(old,delta)
        if split=='nominal':anchor=len(items)
        items.append(row);q.append(joints);ticks.append(t);tag.append(split);nom.append(anchor)
    req=np.stack([p[POSE] for p in items])
    limits=check(req)
    with h5py.File(dest/'states.tmp','w') as f:
        f.attrs['format_version']=1
        data=f.create_group('data')
        data.attrs['env_args']=src.parent.attrs['env_args']
        data.attrs['total']=len(items)
        demo=data.create_group('demo_0')
        demo.attrs['num_samples']=len(items)
        src.file.copy(src['initial_state'],demo,'initial_state')
        group=demo.create_group('states')
        for k in items[0]:
            a=np.stack([p[k] for p in items])
            assert np.isfinite(a).all()
            if k!=POSE: assert np.array_equal(a,a[nom])
            group.create_dataset(k,data=a)
    (dest/'states.tmp').replace(dest/'states.hdf5')
    np.savez(dest/'reference.npz',source_observation=ticks,kind=tag,q=np.stack(q),nominal_index=nom,
        requested_root_xyzw=req,**{name:src['obs/'+name][list(TIMES)] for name in CAMS})
    print('Training only',shard,'rows',len(items),'limits',limits,flush=True)
def verify():
    row=load_record()
    allxy=[]
    with h5py.File(SOURCE,'r') as src:
        orig=src['data/demo_0']
        assert hashlib.sha256(orig['actions'][8:8+int(row['frames'])].tobytes()).hexdigest()==row['action_hash']
        for part in range(2):
            dest=OUT/'input'/str(part)
            with h5py.File(dest/'states.hdf5','r') as f,np.load(dest/'reference.npz') as z:
                d=f['data/demo_0']
                assert d.attrs['num_samples']==ROWS and set(d)=={'initial_state','states'}
                tag=z['kind'];ticks=z['source_observation']
                assert np.array_equal(tag,np.asarray([s for _,s,_ in schedule(part)]))
                assert np.array_equal(ticks,np.asarray([t for t,_,_ in schedule(part)]))
                roots=z['requested_root_xyzw'];check(roots)
                assert np.array_equal(roots,d['states/'+POSE][()])
                joints=d['states/'+Q][()]-np.asarray(JOINT_DEFAULT_POS,dtype='f')
                assert np.array_equal(joints,z['q'])
                for t in TIMES:
                    state,q=states_at(orig,t)
                    sel=np.flatnonzero(ticks==t)
                    assert np.array_equal(q,joints[sel[0]]) and np.all(q==joints[sel])
                    for k,val in state.items():
                        vals=d['states/'+k][sel[0]:sel[-1]+1]
                        if k==POSE:vals=vals[[0,-1]]
                        assert (vals==val).all()
                for split,n in (('train',1024),('heldout',128)):
                    sel=tag==split
                    assert sel.sum()==n
                    allxy.append(roots[sel,:2])
                for name in CAMS:assert np.array_equal(z[name],orig['obs/'+name][list(TIMES)])
    assert len(np.unique(np.concatenate(allxy),axis=0))==2304
    print('Verified 2048 train, 256 held-out unique XY, 44 excluded references',flush=True)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--prepare'],['--check'])
    if sys.argv[1]=='--prepare':
        assert not (ROOT.parent/'night-generalist-render-v2/job.id').exists()
        load_record()
        with h5py.File(SOURCE,'r') as src:
            assert src.attrs['format_version']==1
            for i in range(2):make(i,src['data/demo_0'])
        emit(OUT/'input/source.json',dict(source='train',episode=1,action_hash=load_record()['action_hash'],
          train=TRAIN,heldout=VAL,all_source_states=TIMES,rows_per_shard=ROWS,cameras=CAMS,
          note='Unique synthetic perturbations from one training episode. Held-out data checks observer pose calibration and remains outside optimizer updates. Rows do not imply actions or feasible trajectories.'))
    verify()
