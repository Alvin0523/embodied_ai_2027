"""Offline moving-base FK audit. The measured training root is evidence only.

Uses the one local original HDF5 training trajectory and three previously
recorded public development streams. No simulator or policy is run.
"""
from pathlib import Path
import sys
import numpy as np
import torch
from generalist_codec_audit import train_rows,load,save
from generalist_codec import accepted,fk,mat
from generalist_codec_check import RUNS,ARCHIVE
from geometry import defaults

def tensor(x):return torch.as_tensor(np.asarray(x),dtype=torch.float64)
def summary(x):
    q=x.flatten().quantile(x.new_tensor([.5,.9,.99,1.]))
    return dict(zip(['p50','p90','p99','max'],q.tolist()))
def angle(A,B):
    # ||A-B||_F = 2*sqrt(2)*sin(theta/2) for rotation matrices.
    return 2*torch.asin(((A-B).norm(dim=(-1,-2))/(8.**.5)).clamp_max(1)).rad2deg()
def apply(R,t,xyz):
    return t+(R@xyz[...,None]).squeeze(-1)
def error(x,y):return (x-y).norm(dim=-1)*1000
def measure(q,p,r,prev,root=None,post=None):
    T=fk(q)[:,0].double()
    pos=T[:,:,:3,3]
    R=T[:,:,:3,:3]
    E=mat(r)
    # The observation frame's local Y and Z axes have the opposite orientation.
    corrected=E*E.new_tensor([1.,-1.,-1.])
    independent_R=corrected@R.transpose(-1,-2)
    independent_t=p-(independent_R@pos[...,None]).squeeze(-1)
    # Derive a base transform from the opposite arm only, then predict this arm.
    cross_R=independent_R.flip(1)
    cross_t=independent_t.flip(1)
    cross_pos=apply(cross_R,cross_t,pos)
    cross_angle=angle(cross_R@R,corrected)
    if root is None:
        root_R=cross_R
        root_t=cross_t
    else:
        root_R=mat(root[:,None,3:])
        root_t=root[:,None,:3]
    world_p=apply(root_R,root_t,pos)
    world_r=root_R@R
    xyz_gap=error(world_p,p)
    deg_gap=angle(world_r,corrected)
    gap_bad_axis=angle(world_r,E)
    lagged=apply(root_R.roll(1,0),root_t.roll(1,0),pos)
    speed=prev[:,16:18].norm(dim=-1)
    yaw=prev[:,18].abs()
    methods=dict(position_mm=xyz_gap,angle_deg=deg_gap,cross_arm_mm=error(cross_pos,p),
                 cross_arm_deg=cross_angle,missing_axis_deg=gap_bad_axis,lagged_root_mm=error(lagged,p))
    if post is not None:
        next_p=apply(mat(post[:,None,3:]),post[:,None,:3],pos)
        methods['one_tick_ahead_root_mm']=error(next_p,p)
    noninitial=torch.arange(len(q))>0
    result={}
    for name,mask in dict(all=noninitial,moving=noninitial&((speed>.1)|(yaw>.1)),
                          turning=noninitial&(yaw>.1),static=noninitial&(speed<.01)&(yaw<.01)).items():
        if not mask.any():continue
        metrics={k:summary(x[mask]) for k,x in methods.items()}
        assert metrics['position_mm']['max']<.005 and metrics['angle_deg']['max']<.0005
        assert metrics['missing_axis_deg']['p50']>179.9
        result[name]=dict(observations=int(mask.sum()),**metrics)
    assert 'moving' in result and 'static' in result
    return result

def demo():
    row=next(r for r in train_rows() if int(r['episode'])==1)
    _,a,q,_=load(row)
    sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
    import h5py
    with h5py.File('pilot/original1/galbot_success.hdf5','r') as f:
        x=f['data/demo_0'];off=8
        at=slice(off,off+len(a))
        before=slice(off-1,off+len(a)-1)
        assert np.array_equal(x['actions'][at],a) and np.array_equal(x['obs/joint_pos'][at],q)
        assert np.array_equal(x['obs/actions'][at],x['actions'][before])
        joint=x['states/articulation/robot/joint_position'][before]
        assert np.array_equal(joint-np.asarray(defaults,np.float32),q)
        path='states/articulation/robot/root_pose'
        pre=tensor(x[path][before])
        post=tensor(x[path][at])
        prev=accepted(tensor(x['obs/actions'][at]))
        measures=measure(tensor(q),tensor(x['obs/eef_pos'][at]),tensor(x['obs/eef_quat'][at]),prev,pre,post)
    return dict(episode=1,rows=len(a),offset=off,stride=1,basis='independent root and both wrists',
                match_previous_commands=True,pre_step_joint_error=0.,metrics=measures)
def live(run):
    path=ARCHIVE/run
    with np.load(path/'robot.npz') as f:
        q,p,r,prev=[tensor(f[k]) for k in ('q','p','r','prev')]
        stride=int(f['stride'])
    return dict(source=run,rows=len(q),stride=stride,basis='opposite arm infers base from public observations',
                metrics=measure(q,p,r,prev))
def main():
    torch.set_num_threads(1)
    result=dict(train=demo(),development=[live(run) for run in RUNS],
                units='position mm and angle degrees',
                conditions='Previous speed >0.1 m/s or yaw >0.1 rad/s for moving. Both under 0.01 for static. First observation omitted.',
                caveat='Only training episode 1 supplies independent measured base poses. Public development observations permit a two-arm consistency check.')
    save('base-frames.json',result)
    for r in [result['train']]+result['development']:
        print(r.get('source','demo'))
        for label,m in r['metrics'].items():
            print(label,m['observations'],{k:round(x['max'],7) for k,x in m.items() if isinstance(x,dict)})
if __name__=='__main__':main()
