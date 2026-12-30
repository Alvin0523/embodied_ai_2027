"""Public robot-only cues for late right-hand contacts. No simulator state.

Unlike the live protocol, demonstration tables omit world eef_pos. We retain
the wrist-tip FK at the original sustained grip and integrate the 20D wheel
commands at the project's control interval as a fallible displacement proxy.
"""
from concurrent.futures import ThreadPoolExecutor
import torch
import numpy as np

from frontier_late_cache import O,split_ids
from geometry import fk,mat
from ground_data import load, record, velocity


def signals(a,q,g,start):
    # Same sensor proxy as wipe_anchor and same legacy base conversion as travel().
    # At index t, odometry has consumed only commands through t-1.
    v=velocity(a[g:-1]).astype('d')
    yaw=np.r_[0,np.cumsum(v[:,2])*.02]
    c,s=np.cos(yaw),np.sin(yaw)
    step=np.c_[v[:,0]*c[:-1]-v[:,1]*s[:-1],v[:,0]*s[:-1]+v[:,1]*c[:-1]]
    displacement=np.vstack((np.zeros((1,2)),np.cumsum(step,axis=0)*.02))
    # Compute the original grip pose once, then current and recent wrist poses.
    ticks=np.arange(start-12,len(a)-3)
    poses=fk(torch.from_numpy(q[np.r_[g,ticks]]))[:,0,1].numpy()
    finger_axis=poses[:,:,0][:,:3]
    tip=poses[:,:3,3]-.21*finger_axis
    local=tip[1:]
    k=ticks-g
    x,y=local[:,:2].T
    world=local.copy()
    world[:,:2]=np.c_[c[k]*x-s[k]*y,s[k]*x+c[k]*y]+displacement[k]
    delta=world-tip[0]
    xy=np.linalg.norm(delta[:,:2],axis=1)
    last=a[ticks-1]
    expected=last[:,7:10]-.21*mat(torch.from_numpy(last[:,10:14])).numpy()[:,:,0]
    error=local-expected
    diff=world[12:]-world[9:-3]
    lag=np.linalg.norm(error,axis=1)
    # q[69] is the driven right gripper with a zero default. Use t-1 to avoid
    # any ambiguity about same-timestamp contact data in the demonstration.
    z=local[:,2]
    recent=np.lib.stride_tricks.sliding_window_view(z,13)
    return np.column_stack([
        q[ticks[12:]-1,69],xy[12:],delta[12:,2],z[12:],
        np.linalg.norm(diff,axis=1), diff[:,2],lag[12:],error[12:,2],
        finger_axis[13:,2],np.linalg.norm(v[k[12:]-1],axis=1),
        z[12:]-z[:-12],recent.max(1)-z[12:],
        local[12:,0],local[12:,1]]).astype('f')


def episode(r):
    ep=r['ep']
    assert record(ep)['split']==('dev' if r['dev'] else 'train')
    with np.load('out/finish/cache/%03d.npz'%ep) as z:
        assert int(z['v'])==r['v'] and int(z['episode'])==ep
        g=int(z['g'])
    root,a,q=load(ep)
    assert g+30<r['v'] and (a[g:g+30,15]<0).all()
    return r,a,q,g


def main():
    torch.set_num_threads(1)
    rows=torch.load(O/'grip-windows.pt',weights_only=True,mmap=True,map_location='cpu')
    assert len(rows)==730 and {r['ep'] for r in rows if r['dev']}==set(split_ids())
    out=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for n,(r,a,q,g) in enumerate(pool.map(episode,rows)):
            start=r['v']+1
            data=signals(a,q,g,start)
            assert len(data)==len(r['prev']) and np.isfinite(data).all()
            if n%100==0:
                # Causality check by removing future commands and joint readings.
                stop=(start+len(a))//2
                partial=signals(a[:stop],q[:stop],g,start)
                assert np.allclose(data[:len(partial)],partial,atol=1e-6)
                print('geometry',n,flush=True)
            row={k:r[k] for k in ('ep','dev','v','i','j','prev','block')}
            row['x']=torch.from_numpy(data)
            out.append(row)
    torch.save(out,O/'geometry-windows.pt')


if __name__=='__main__':
    main()
