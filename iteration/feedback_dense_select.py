import numpy as np, json, h5py, hashlib
from collections import Counter
from pathlib import Path

ROOT=Path('out/recheck/generalist-train-original')
REVISION='b53d7a5b1ff5e9b401d2e0cb1cd4f138e9afbb59'
def eligible(episode,base=ROOT):
    src=base/str(episode)
    raw=src/'galbot_success.hdf5'
    meta=json.loads((src/'source.json').read_text())
    if meta.get('split')!='train' or meta.get('revision')!=REVISION or meta['episode']!=episode:return 'split'
    if not raw.is_file():return 'absent'
    s=meta['files'][raw.name]
    if raw.stat().st_size!=s['size']:return 'incomplete'
    with h5py.File(raw,'r')as f:
        d=f['data/demo_0']
        params=json.loads(f['data'].attrs['env_args'])
        n=len(d['actions'])
        if params.get('enable_full_local_scene',True) or params.get('seed',-1)!=0:return 'scene'
        if d['actions'].shape!=(n,20) or 'joint_targets' not in d:return 'format'
        if any(d['joint_targets/joint_'+key+'_target'].shape!=(n,308) for key in ('vel','pos','effort')):return 'drives'
        obj=d['states/rigid_object']
        chamber=obj['Chamber002/root_pose'][24,:3]
        sponge=obj['spongebody/root_pose'][:,:3]-chamber
        jaw=d['states/articulation/robot/joint_position'][:,69]
        x,y,z=sponge.T
        h=z+.183
        mask=(abs(x)<.22)&(y>.282)&(y<.332)&(h>.08)&(h<.275)&(jaw>.85)&(jaw<1.665)
        if not mask.any():return 'no-close'
        changes=np.diff(np.r_[0,mask,0].astype('i'))
        intervals=sorted([(int(end-start),int(start)+1)for start,end in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1))if end-start>=32],reverse=True)
        if not intervals:return 'short'
        for length,t in intervals:
            if t<95 or t+90>=n:continue
            # Require 12 consecutive trajectory states in free space, 36-88 steps before the episode approaches +Y.
            for b in range(60,89,4):
                cut=t-b
                sl=slice(cut-1,cut+11)
                distances=np.stack([.344-abs(x[sl]),.347-abs(y[sl]),h[sl]],axis=-1)
                free=(distances.min(axis=1)>.102)|(h[sl]>.39)
                if not free.all() or not (.12<y[cut-1]<.28):continue
                if not ((jaw[cut-1:t+83]>.85)&(jaw[cut-1:t+83]<1.665)).all():continue
                stop=t+80
                cmd=d['actions'][cut:stop]
                if not (cmd[:,15]<0).all():continue
                r=d['states/articulation/robot/root_pose'][t-1,:]
                if not np.isfinite(r).all() or np.max(abs(r[3:5]))>.02:continue
                reach=d['obs/eef_pos'][t,1]-chamber
                return dict(episode=episode,source=str(raw),sha256=s['sha256'],frames=n,cut=cut,entry=t,stop=stop,span=length,
                   x=float(x[t-1]),y=float(y[t-1]),height=float(h[t-1]),grip=float(jaw[t-1]),yaw=float(2*np.arctan2(r[5],r[6])),
                   offset=float(np.linalg.norm(reach-sponge[t-1])),drive=float(np.abs(cmd[-80:,16:]).max()))
        return 'no-free'

def scan():
    cnt=Counter()
    rows=[]
    for p in sorted(ROOT.glob('*/source.json')):
        if not p.parent.name.isdecimal():continue
        result=eligible(int(p.parent.name))
        if isinstance(result,str):cnt[result]+=1
        else:rows.append(result)
    return cnt,rows

def choose(rows,count=8):
    """Diverse postures within two common base headings, with little wheel motion near contact."""
    valid=[v for v in rows if v['episode']!=103 and v['span']>=60 and v['drive']<.01]
    final=[]
    for direction in (0,1):
        eligible=sorted((v for v in valid if int(v['yaw']>.8)==direction),key=lambda v:v['episode'])
        assert len(eligible)>=count
        # k-centre initialization from the median example in each heading.
        z=np.array([[r[k]for k in ('x','height','grip','offset','yaw')]for r in eligible])
        z=(z-np.median(z,axis=0))/np.array([.11,.042,.1,.016,.36])
        taken=[int(np.argmin(np.linalg.norm(z,axis=1)))]
        for _ in range(count-1):
            dist=np.linalg.norm(z[:,None,:]-z[taken][None,:,:],axis=-1).min(axis=1)
            taken.append(int(np.argmax(dist)))
        assert len(set(taken))==count
        final.append([eligible[i]for i in taken])
    return [r for pair in zip(*final) for r in pair]

def ramp(t,entry):
    # 320 ms smooth ramp to a 6 mm lower wrist target. Release over the
    # final 320 ms to leave the boundary commands unchanged.
    x=min(1.,max(0.,min(t-entry+16,entry+79-t)/16.))
    return float(.5-.5*np.cos(x*np.pi))

def perturb(commands,spec,arm):
    """One assisted height perturbation with no action changes along the wall normal."""
    assert arm in ('nominal','lower')
    a=commands.copy()
    cut,entry,stop=map(spec.__getitem__,('cut','entry','stop'))
    assert 60<=entry-cut<=88 and stop==entry+80 and a.shape==(stop-cut,20)
    if arm=='lower':
        a[:,9]-=.006*np.array([ramp(t,entry)for t in range(cut,stop)])
    delta=a-commands
    assert np.isfinite(a).all() and np.all(delta[:entry-cut-15]==0) and not delta[-1].any()
    assert not np.delete(delta,9,axis=1).any()
    assert delta.max()<=0 and delta.min()>=-.006001 and abs(np.diff(delta[:,9])).max()<.0006
    return a

def order(episode,repeat):
    base=('nominal','lower')
    return base[::-1] if (int(hashlib.sha256(str(episode).encode()).hexdigest(),16)+repeat)%2 else base

def check_source(r):
    path=Path(r['source'])
    assert path==ROOT/str(r['episode'])/'galbot_success.hdf5'
    assert r==eligible(r['episode'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
    with h5py.File(path,'r')as f:
        d=f['data/demo_0']
        n=r['frames']
        a=d['actions'][()]
        assert a.shape==(n,20) and np.isfinite(a).all() and np.array_equal(a[:-1],d['obs/actions'][1:])
        assert np.max(abs(d['joint_targets/joint_vel_target'][:,232:236]-d['processed_actions'][:,16:]))<.00001
        for key in ('pos','vel','effort'):
            v=d['joint_targets/joint_'+key+'_target'][()]
            assert v.shape==(n,308) and np.isfinite(v).all()
        original=a[r['cut']:r['stop']]
        assert np.array_equal(perturb(original,r,'nominal'),original)
        assert np.isclose((original-perturb(original,r,'lower')).max(),.006,atol=1.e-6)
    assert order(r['episode'],0)==order(r['episode'],1)[::-1]

if __name__=='__main__':
    cnt,rows=scan()
    print('screened',cnt,len(rows))
    selected=choose(rows)
    assert len(set(r['sha256']for r in selected))==len(selected)==16
    for r in selected:
        print(r['episode'],r['cut'],r['entry'],round(r['yaw'],2),r['frames'],flush=True)
        check_source(r)
