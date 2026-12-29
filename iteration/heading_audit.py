"""Recover achieved root motion from two independently observed wrists. Offline only."""
from pathlib import Path
import json,torch,numpy as np
from geometry import fk,mat,base
from progress_watch import O,atomic
def measure(folder):
    z=np.load(folder/'robot.npz')
    q,p,r=[torch.tensor(z[k]) for k in ('q','p','r')]
    stride=int(z['stride'])
    a=torch.tensor(np.load(folder/'trace.npz')['cmd'])
    w=fk(q)[:,0]
    # On this simulator the reported TCP rotations carry a local half turn
    # around X relative to link7. Check both wrists and their independent
    # position baseline below, so a convention change fails visibly.
    rb=(mat(r)*r.new_tensor([1,-1,-1]))@w[...,:3,:3].transpose(-1,-2)
    xyz=p-(rb@w[...,:3,3:])[...,0]
    pos_error=(xyz[:,0]-xyz[:,1]).norm(dim=-1)
    yaw=np.unwrap(np.arctan2(rb.numpy()[...,1,0],rb.numpy()[...,0,0]),axis=0)
    angle_error=np.abs(np.angle(np.exp(1j*(yaw[:,0]-yaw[:,1]))))
    if pos_error.max()>.01 or np.rad2deg(angle_error.max())>1:
        raise ValueError((folder.name,'wrists do not agree',float(pos_error.max()),float(np.rad2deg(angle_error.max()))))
    xy=((xyz.mean(1)-xyz[0].mean(0))@rb[0,0])[:,:2].numpy()
    delta=np.rad2deg(yaw-yaw[0]).mean(1)
    # Check the angles against just the positions with roll and pitch removed.
    diff=(w[:,0,:3,3]-w[:,1,:3,3]).numpy()
    measured=(p[:,0]-p[:,1]).numpy()
    planar=np.linalg.norm(diff[:,:2],axis=1)
    mask=(planar>.3)&(np.abs(diff[:,2])<.1)&(np.arange(len(p))*stride<=160)
    direction=lambda u:np.arctan2(u[:,1],u[:,0])
    residual=np.angle(np.exp(1j*(direction(measured)-direction(diff)-yaw[:,0])))
    if not mask.any() or np.median(np.abs(np.rad2deg(residual[mask])))>1:
        raise ValueError((folder.name,'position baseline disagreement'))
    cmd=np.r_[0,base(a)[:,2].cumsum(0).numpy()]*180/np.pi/50
    times=[t for t in (0,20,40,60,80,100,120,160,200,300,400,500,600,800) if t<len(q)*stride]
    rows={str(t):np.round(np.r_[xy[t//stride],delta[t//stride],cmd[t],np.rad2deg((q[t//stride]-q[0])[[48,49,52]].numpy())].astype(float),3).tolist() for t in times}
    return dict(max_wrist_disagreement_mm=round(float(1000*pos_error.max()),5),max_wrist_disagreement_deg=round(float(np.rad2deg(angle_error.max())),5),reset_yaw_deg=float(np.rad2deg(yaw[0,0])),steps=rows)
if __name__=='__main__':
    results={}
    for f in sorted(Path('out/approach-study/confirm/hcheck').glob('*/robot.npz')):
        if not (f.parent/'summary.json').exists():continue
        results[f.parent.name]=measure(f.parent)
        print(f.parent.name,'history' if '/hfit/' in json.loads((f.parent/'summary.json').read_text())['fit'] else 'original',results[f.parent.name]['steps']['160'][:4])
    if results:atomic(O/'GalBot-measured-approach.json',json.dumps(dict(note='New resets, separate from the two video examples. Each row gives measured forward and left travel in metres, measured and commanded yaw change in degrees relative to reset and changes in joints 48, 49 and 52 in degrees.',runs=results),indent=2))
