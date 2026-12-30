"""Offline TRAIN cache aligned to observed lid motion, no rollout or dev data.

State labels are recorded after the preceding action. The public cameras,
end effectors and measured joints provide the runtime coordinate frame.
"""
"""Align TRAIN observations and held part centers for a supervised install pose estimator.
This job stays offline. No simulator source code or development poses are used.
"""
import sys;sys.path.append('ecm2027_sim_track')
from generalist_codec_approach_audit import Overlay,PILOT,RECOVERY,h5py,INDEX,LOCK,sha
import json,torch,numpy as np
ds=Overlay([PILOT,RECOVERY,RECOVERY/'retry'])
assert sha(INDEX)==LOCK
index={r['episode']:r for r in json.loads(INDEX.read_text())['records']}
rows=torch.load('out/recheck/frontier-late/geometry-windows.pt',weights_only=True,mmap=True,map_location='cpu')
training=[r for r in rows if not r['dev']]
def read_source(ep):
    path,m,src=ds.source(ep,verify=False)
    assert src==index[ep]['source'] and index[ep]['split']=='train'
    return path,src

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
from scipy.spatial.transform import Rotation as R
D=Path('out/recheck/field')

examples=np.load(D/'expert.npz')['labels']
grasp={int(item[0]):int(item[5])for item in examples}
def sample(r):
    ep=int(r['ep'])
    if ep==159:return 'excluded'
    path,src=read_source(ep)
    shift=int(src['source_offset'])
    with h5py.File(path,'r') as f:
        d=f['data/demo_0']
        j=int(r['j'])+shift
        g=grasp[ep]+shift
        key='states/articulation/Chamber001_01'
        if key not in d or key+'/joint_position' not in d:return 'no_label'
        h=d[key]
        assert 0<g<j<len(d['actions'])
        assert d['actions'][j-1,15]<0 and d['actions'][j,15]>0
        angle=-h['joint_position'][j-1:,0]
        if len(angle)<70 or angle[0]<.9 or angle[-1]>.12:return 'incomplete'
        onset=np.flatnonzero(angle<np.max(angle)-.055)
        end=np.flatnonzero(angle<.055)
        if not len(onset) or not len(end):return 'never'
        peak=np.argmax(angle)
        onset=onset[onset>=peak]
        if not len(onset):return 'start'
        i0=onset[0]
        if i0<60 or i0+10>=end[0]:return 'short'
        # Align the approach, a dense contact window, first crossings,
        # and the actual final retreat. No runtime phase clock is stored.
        levels=np.array([1.45,1.35,1.22,1.10,.94,.79,.63,.48,.31,.16,.06])
        clock=[i0+np.flatnonzero(angle[i0:]<l)[0] for l in levels]
        n=len(angle)-2
        ticks=np.r_[np.rint(np.linspace(0,i0-55,21)).astype(int),i0+np.arange(-50,27,2),
                   clock,end[0]+np.array([1,5,10,20,30,45,60,80])].clip(0,n)
        tt,ii=np.unique(np.r_[g,ticks+j],return_inverse=True)
        def col(name):return d[name][tt][ii]
        pos=col('obs/eef_pos');q=col('obs/eef_quat');joints=col('obs/joint_pos')
        actions=col('actions')
        assert pos.ndim==3 and pos.shape[1:]==(2,3)
        assert np.isfinite(pos).all() and np.isfinite(q).all()
        old=np.full(3,np.nan)
        if 'root_pose' in h:old=h['root_pose'][j-1,:3]
        elif 'initial_state/articulation/Chamber001_01/root_pose' in d:
            old=np.asarray(d['initial_state/articulation/Chamber001_01/root_pose']).reshape(-1,7)[0,:3]
        elif 'states/rigid_object/Chamber002/root_pose' in d:
            old=d['states/rigid_object/Chamber002/root_pose'][min(48,g-1),:3]
        return dict(ep=ep,t=ticks,offset=i0,angle=angle[ticks],body=joints,
                    wrist=pos,quat=q,action=actions,fixture=old)
def main():
    assert not (D/'lid-contact-TRAIN.npz').exists()
    cases=[];counts=Counter()
    with ThreadPoolExecutor(3) as pool:
        for j,x in enumerate(pool.map(sample,training)):
            if isinstance(x,str):counts[x]+=1
            else:cases.append(x)
            if j%100==0:print(j,len(cases),counts,flush=True)
    assert len(cases)>500 and len(cases)==len(set(c['ep']for c in cases))
    data={k:np.stack([r[k]for r in cases])for k in cases[0]}
    print('fixture annotations',np.isfinite(data['fixture']).all(axis=1).sum())
    with (D/'lid-contact-TRAIN.npz').open('xb') as out:np.savez(out,**data)
    print('training episodes',len(cases),counts,'window shape',data['t'].shape)
if __name__=='__main__':main()
