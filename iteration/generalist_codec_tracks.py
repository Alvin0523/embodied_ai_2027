"""Training-only future wrist labels and an independent calibration audit.

No simulator state enters the label function. It consumes public demonstration
controls, measured joints and indices. Original measured base transforms and
archived public trajectories are used only to quantify its error in this file.
"""
from pathlib import Path
import sys
import torch
import numpy as np
from geometry import fk,mat
from generalist_codec import accepted
from generalist_codec_audit import train_rows,load,save
from generalist_codec_check import ARCHIVE,RUNS

LEADS=(4,16,36,72)
def odometry(commands):
    """Integrate body-frame commands into an arbitrary planar frame at 50 Hz."""
    velocity=accepted(commands)[:,16:].double()
    v=velocity[:,:2]/50.
    yaw=torch.cat([v.new_zeros(1),torch.cumsum(velocity[:,2]/50,0)])
    # Velocity is re-applied every physics substep. Midpoint approximates the four substeps.
    angle=yaw[:-1]+.375*velocity[:,2]/50
    co,si=angle.cos(),angle.sin()
    delta=torch.stack((co*v[:,0]-si*v[:,1],si*v[:,0]+co*v[:,1]),-1)
    xy=torch.cat((v.new_zeros(1,2),delta.cumsum(0)))
    R=torch.eye(3,dtype=v.dtype).unsqueeze(0).repeat(len(yaw),1,1)
    R[:,0,0]=R[:,1,1]=yaw.cos()
    R[:,1,0]=yaw.sin();R[:,0,1]=-yaw.sin()
    pos=torch.cat((xy,v.new_zeros(len(xy),1)),1)
    return R,pos
def transform(point,at,to,R,p):
    world=(R[to,None]@point[...,None]).squeeze(-1)+p[to,None]
    return (R[at,None].transpose(-1,-2)@(world-p[at,None])[...,None]).squeeze(-1)
def labels(q,commands,t,leads=LEADS):
    """Current-root 3D future wrist displacements and mask for a training loss."""
    assert len(q)==len(commands) and not q.is_cuda and not commands.is_cuda
    future=t[:,None]+t.new_tensor(leads)
    valid=future<len(q)
    idx=torch.cat([t[:,None],future.clamp_max(len(q)-1)],1)
    ids,back=idx.unique(return_inverse=True)
    wrist=fk(q[ids])[:,0,:,:3,3].double()[back]
    r,p=odometry(commands)
    result=transform(wrist[:,1:],idx[:,:1],idx[:,1:],r,p)-wrist[:,:1]
    return result.float().flatten(-2),valid
def quant(x):
    return [round(float(y),6) for y in x.flatten().quantile(x.new_tensor([.5,.9,.99]))]
def audit(q,a,R,p,stride):
    m=fk(q)[:,0].double()
    pose=m[:,:,:3,3]
    axis=m[:,:,:3,0]
    # The offset is a proxy for a working point, not a measured finger contact.
    points=torch.cat([pose,pose-.21*axis],1)
    odR,odp=odometry(a)
    odR,odp=odR[::stride],odp[::stride]
    result={}
    for lead in LEADS:
        assert lead%stride==0
        lag=lead//stride
        start=torch.arange(len(q)-lag)
        end=start+lag
        future=points[end]
        actual=transform(future,start,end,R,p)
        expected=transform(future,start,end,odR,odp)
        if stride==1:
            label,valid=labels(q,a,start,(lead,))
            assert valid.all() and (label[:,0].double().unflatten(-1,(2,3))+pose[start]-expected[:,:2]).abs().max()<3.e-6
        plain=1000*(future-actual).norm(dim=-1)
        corrected=1000*(expected-actual).norm(dim=-1)
        shifted=(plain.amax(1)>.02*1000)
        result[lead]=dict(n=len(start),displaced=int(shifted.sum()),wrist_mm=quant(corrected[:,:2]),
                          proxy_mm=quant(corrected[:,2:]),raw_mm=quant(plain))
        if shifted.any():
            result[lead].update(moving_corrected_mm=quant(corrected[shifted]),moving_raw_mm=quant(plain[shifted]))
    return result
def demo():
    row=next(r for r in train_rows() if int(r['episode'])==1)
    _,a,q,_=load(row)
    sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
    import h5py
    with h5py.File('pilot/original1/galbot_success.hdf5','r') as f:
        demo=f['data/demo_0']
        assert np.array_equal(a,demo['actions'][8:8+len(a)])
        root=torch.tensor(demo['states/articulation/robot/root_pose'][7:7+len(q)],dtype=torch.float64)
    return audit(torch.from_numpy(q),torch.from_numpy(a),mat(root[:,3:]),root[:,:3],1)
def live(path):
    with np.load(path/'robot.npz') as d:
        q,p,r=[torch.tensor(d[k],dtype=torch.float64) for k in ('q','p','r')]
        stride=int(d['stride']) if 'stride' in d else int(d['tick'][1]-d['tick'][0])
    with np.load(path/'trace.npz') as d:
        a=torch.from_numpy(d['cmd'])
    assert len(q)*stride==len(a) and stride==4
    T=fk(q)[:,0,0].double()
    B=(mat(r[:,0])*q.new_tensor([1.,-1.,-1.]))@T[:,:3,:3].transpose(-1,-2)
    offset=p[:,0]-(B@T[:,:3,3:4]).squeeze(-1)
    return audit(q,a,B,offset,stride)
def main():
    torch.set_num_threads(1)
    report=dict(quantiles='P50 P90 P99',units='millimetres',
        moving='Samples where omitting the root change displaces any wrist or offset point over 20 mm.',
        demonstration=demo(),development={})
    print('demo',report['demonstration'],flush=True)
    for path in [ARCHIVE/run for run in RUNS]+[Path(f'out/recheck/night-generalist-live-{k}/{job}/0') for k,job in [('a',94602),('b',94619)]]:
        d=live(path)
        report['development'][str(path)]=d
        print(path,d[16],flush=True)
    save('tracks.json',report)
if __name__=='__main__':main()
