"""Single available raw training demo and archived rollout pose checks for command integration."""
import sys
from pathlib import Path
import torch,numpy as np
from generalist_codec import accepted,fk
from geometry import mat
from generalist_codec_domain_motion import ROOT,save,integrate
from generalist_codec_audit import train_rows,load
def error(q,commands,world,rot,ticks):
    theta=np.unwrap(np.arctan2(rot[:,1,0],rot[:,0,0]))
    c,s=np.cos(theta[0]),np.sin(theta[0])
    delta=(world[:,:2]-world[0,:2])@np.array([[c,-s],[s,c]])
    real=np.c_[delta,theta-theta[0]]
    velocity=accepted(torch.from_numpy(commands)).numpy()[:,16:]
    pred=integrate(velocity)[ticks]
    err=pred-real
    return np.c_[ticks,np.linalg.norm(err[:,:2],axis=1)*1000,abs(np.rad2deg(err[:,2])),pred,real]
def demo():
    row=next(r for r in train_rows() if int(r['episode'])==1)
    _,a,q,_=load(row)
    sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
    import h5py
    with h5py.File('pilot/original1/galbot_success.hdf5','r') as f:
        raw=f['data/demo_0']
        assert np.array_equal(a,raw['actions'][8:8+len(a)])
        x=raw['states/articulation/robot/root_pose'][:]
    rot=mat(torch.from_numpy(x[:,3:])).numpy()
    print('demo world',[(i,x[i,:2],np.rad2deg(np.arctan2(rot[i,1,0],rot[i,0,0])))for i in (0,7)])
    return error(q,a,x[7:7+len(q),:3],rot[7:7+len(q)],np.arange(len(q)))
def live(path):
    z=np.load(path/'robot.npz')
    q,p,r=[torch.tensor(z[k],dtype=torch.float64) for k in ('q','p','r')]
    a=np.load(path/'trace.npz')['cmd']
    ticks=np.arange(len(q))*4
    T=fk(q)[:,0,0].double()
    R=(mat(r[:,0])*q.new_tensor([1.,-1.,-1.]))@T[:,:3,:3].transpose(-1,-2)
    base=p[:,0]-(R@T[:,:3,3:4]).squeeze(-1)
    return error(q,a,base.numpy(),R.numpy(),ticks)
def main():
    torch.set_num_threads(1)
    steps=np.array([0,4,16,24,48,96,144,160,240,360,600,800])
    z=demo()[steps,:]
    print('demo',np.round(z[:,:3],2).tolist())
    print('demo 160 estimate and actual',z[7,3:])
    traces=[]
    for k in json_records():
        d=live(Path(k))
        if d[-1,0]>=800:traces.append(d[steps//4])
    t=np.asarray(traces)
    out={}
    for quant in (.05,.5,.95):
        e=np.quantile(t[:,:,1:3],quant,axis=0)
        print('live',len(t),quant,np.round(e,2).tolist())
        out[str(quant)]=e
    save('domain-drift.json',dict(steps=steps,demo=z,live=out,live_count=len(t),units='ticks, norm xy error mm, absolute yaw error deg, predicted and actual SE(2) motion [x m, y m, yaw rad]'))
def json_records():
    import json
    return [r['key'] for r in json.loads((ROOT/'domain.json').read_text())['records'] if r['group'] in ('6361','5523')]
if __name__=='__main__':main()
