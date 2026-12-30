"""Independent TRAIN approach check on 586 episodes outside the 216 source set.

No sealed examples, object states, hidden labels, or simulation. For stress
testing, assume old-role imagery is always fresh, class probability 1 and
no wrist veto. Only measured pose and command checks limit activations.
"""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from generalist_codec import accepted
from hybrid_center import Lateral,FIT
from hybrid_center_fit import INDEX,sha,D
sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
import h5py

ROOT=Path('out/recheck/generalist-render')
IDX=ROOT/'bar-v18/index.json'
def read(p):return json.loads(p.read_text())


def check(rr):
    sid=rr['episode']
    src=rr['source']
    assert rr['split']=='train' and src['origin']=='compact'
    paths=[ROOT/f'{d}/compact/{sid}' for d in ('recover-tree-batch/retry','recover-tree-batch','recover-tree-pilot','archives-v1')]
    p=next(p for p in paths if (p/'source.json').exists() and sha(p/'source.json')==src['sidecar_sha256'])
    start=src['source_offset']
    with h5py.File(p/'galbot_success.hdf5','r')as h:
        z=h['data/demo_0']
        a=z['actions'][start:start+rr['frames']]
        assert hashlib.sha256(a.tobytes()).hexdigest()==rr['action_hash']
        edges=np.flatnonzero(np.diff(np.r_[False,a[:,15]<0,False])).reshape(-1,2)
        # Label only by the first sustained right-hand command after opening.
        pick=next(((i,j)for i,j in edges if j-i>=30 and i>rr['onset']),None)
        if not pick:return dict(episode=sid,missing=True)
        i,j=map(int,pick)
        s=i-64
        assert s>=1
        q,p,r=[z['obs/'+k][start+s:start+min(i+140,j)]for k in ('joint_pos','eef_pos','eef_quat')]
    axis=Rotation.from_quat(r[:,1]).as_matrix()[:,:,0]
    tip=p[:,1]-.21*axis
    lift=(tip[64:,2]-tip[64,2]).max()
    contact=bool(np.max(q[64:,69])>1.1 and lift>.05)
    x=np.r_[1,axis[64]]
    model=Lateral()
    error=1000*(x@model.coef-tip[64])
    prior=accepted(torch.as_tensor(a[s-1:i])).numpy()
    active=[]
    for k,t in enumerate(range(s,i,4)):
        index=t-s
        obs=dict(joint_pos=q[index],eef_pos=p[index],eef_quat=r[index],
                 gripper_pos=q[index,[65,69]],actions=prior[index],
                 right_hand_camera_rgb=np.full((12,18,3),k+1,dtype=np.uint8))
        obs['right_hand_camera_rgb'][0,0]=0
        pred=a[t:t+16]
        out=model.apply(obs,pred,False,0.,lambda _:1.)
        if out is not pred:
            active.append(t-i)
            break
    return dict(episode=sid,missing=False,contact_proxy=contact,delta_mm=error.tolist(),
                grip=i,trigger=active[0] if active else None)


def main():
    torch.set_num_threads(1)
    fit=read(FIT)
    idx=read(IDX)
    assert idx['split']=='train' and idx['count']==802 and sha(INDEX)==fit['index']
    used={v['episode']for v in read(INDEX)['records']}
    labels=[r for r in idx['records']if r['episode']not in used]
    assert len(used)==216 and len(labels)==586
    rows=[check(r)for r in labels]
    result={}
    for name,mask in [('first',lambda r:True),('lift_proxy',lambda r:r['contact_proxy'])]:
        valid=[r for r in rows if not r['missing'] and mask(r)]
        xy=np.array([r['delta_mm'][:2]for r in valid])
        triggered=[r['episode']for r in valid if r['trigger'] is not None]
        result[name]=dict(n=len(valid),triggered=triggered,xy_percentiles_mm=np.percentile(np.linalg.norm(xy,axis=1),[50,90,99]).tolist())
    print(result)
    (D/'center-train-check.json').write_text(json.dumps(dict(index=sha(IDX),fit=sha(FIT),summary=result,rows=rows),indent=2)+'\n')


if __name__=='__main__':main()
