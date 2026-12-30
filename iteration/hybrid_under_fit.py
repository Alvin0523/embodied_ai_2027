"""Train a conditional vertical approach prior on the labeled training split.
Only public joint and wrist samples are extracted for fitting. Training labels
supply the acting hand and a landmark for the start of the lid lift.
From the project root run .train-env/bin/python -B iteration/hybrid_under_fit.py
"""
import hashlib,json,sys
from pathlib import Path
import numpy as np

D=Path('out/recheck/claude-evidence')
R=Path('out/recheck/generalist-render')
U=R/'intent/opening'
TRAIN=R/'targets-v1/index.json'
IDX=R/'bar-v18/index.json'
LABELS=Path('out/recheck/generalist-audit/human-support-v20.npz')
CACHE=D/'under-train.npz'
FILE=D/'under-fit.json'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def collect():
    sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
    import h5py
    auth=read(U/'authored.json')['right_gripper_l']
    from hybrid_under import pads
    x=read(IDX)
    assert x['split']=='train' and x['count']==802
    hints={r['episode']:r for r in x['records']}
    labels=np.load(LABELS)
    assert labels['index'].item()==sha(IDX)
    active={int(e):int(v)for e,v in zip(labels['episode'],labels['active'])}
    ids=[];hands=[];values=[]
    for r in read(TRAIN)['records']:
        i=r['episode'];meta=hints[i]
        assert r['split']==meta['split']=='train' and r['action_hash']==meta['action_hash']
        h=active[i]
        p=Path('pilot/original1/galbot_success.hdf5')if i==1 else Path(f'out/recheck/generalist-train-original/{i}/galbot_success.hdf5')
        k=meta['source']['source_offset']+meta['onset'];assert k>100
        span=slice(k-100,k+1)
        with h5py.File(p,'r')as f:
            src=f["data/demo_0/obs"]
            q,w,rot=[src[name][span] for name in ('joint_pos','eef_pos','eef_quat')]
        m=np.flatnonzero(labels['episode']==i).item()
        assert np.array_equal(q[-5],labels['q'][m,4]) and np.array_equal(w[-5],labels['w'][m,4]) and np.array_equal(rot[-5],labels['r'][m,4])
        xyz,axis=pads(q,w,rot,auth)
        ids.append(i);hands.append(h);values.append(np.c_[xyz,axis,q[:,69]])
    assert len(ids)==len(set(ids))==216
    np.savez(CACHE,episode=ids,hand=hands,values=np.stack(values),idx=sha(IDX),train=sha(TRAIN),labels=sha(LABELS),links=sha(U/'authored.json'))

def fit(data):
    # The coordinate anchor is an empirical pad location, with no fixture
    # geometry or object pose. Only measured approaches from below are modeled.
    center=np.median(data[:,-5,:3],axis=0)
    x=data[:,:,:3]-center
    grid=np.arange(.04,.101,.010)
    rows=[]
    for g in grid:
        profiles=[]
        for a in x:
            j=np.flatnonzero((abs(a[:,0])<.08)&(abs(a[:,1]+g)<.007)&(abs(a[:,2])<.09)&(np.r_[np.zeros(4),a[4:,1]-a[:-4,1]]>=-.005))
            if len(j):
                # Median across nearby frames avoids extra votes for slow demos.
                profiles.append(float(np.median(a[j,2])))
        if len(profiles)<50:raise ValueError('insufficient opening examples')
        q=np.quantile(profiles,[.1,.5,.75,.9])
        rows.append([g,len(profiles),*(center[2]+q)])
    return dict(center=center.tolist(),support=len(data),profile=np.asarray(rows).tolist())

def main():
    D.mkdir(exist_ok=True,parents=True)
    if not CACHE.exists():collect()
    z=np.load(CACHE);mask=z['hand']==1
    assert len(z['episode'])==216 and mask.sum()==178
    assert [str(z[k])for k in ('idx','train','labels','links')]==[sha(x)for x in (IDX,TRAIN,LABELS,U/'authored.json')]
    fit_data=fit(z['values'][mask])
    fit_data.update(split='train',format=1,source={k:str(z[k])for k in ('idx','train','labels','links')},
        robot=read(U/'authored.json')['right_gripper_l'],episode_ids=z['episode'][mask].tolist())
    FILE.write_text(json.dumps(fit_data,indent=2)+'\n')
    print('TRAIN',fit_data['support'],fit_data['center'],sha(FILE))
    print(np.round(fit_data['profile'],5))
if __name__=='__main__':main()
