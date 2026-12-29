"""Fit right-wrist corrections in the hand frame on close windows. Preserve the episode split."""
from pathlib import Path
import numpy as np,cv2
F=Path('out/finish')
def basis(wrist,R,z):
    a,b,area=wrist
    depth=np.sqrt(1000/max(area,40))
    u=(a-55)/15;v=(b-50)/15;h=(z-.957)/.08
    return np.r_[1,u,v,depth-1,h,R[2],u*depth,v*depth,u*h,v*h,h*(depth-1)]
def run():
    from sponge_motion import green
    cv2.setNumThreads(1)
    import torch as th
    d=th.load(F/'data.pt',weights_only=True,mmap=True,map_location='cpu')
    t=d['until'].numpy();x=d['x'].numpy();ep=d['episode'].numpy()
    y=d['target'].numpy();dev=d['dev'].numpy()
    data=[]
    for end in np.flatnonzero(t==0):
        for j in range(max(0,end-12),end+1):
            if ep[j]!=ep[end] or t[j]!=4*(end-j):continue
            pos=green(d['im'][j,1].numpy())
            if pos is None or pos[2]<105:continue
            R=x[j,12:18].reshape(2,3)
            R=np.vstack([R,np.cross(R[0],R[1])])
            target=y[end,0,3:6].copy()
            if end>j:
                # Move the future target into the base frame at capture.
                vel=y[j:end,:4,18:21].reshape(-1,3)
                yaw=np.r_[0.,np.cumsum(vel[:,2]/50)]
                c=np.cos(yaw);s=np.sin(yaw)
                u,v=vel[:,:2].T
                target[:2]=np.array([[c[-1],-s[-1]],[s[-1],c[-1]]])@target[:2]+np.array([(u*c[:-1]-v*s[:-1]).sum(),(u*s[:-1]+v*c[:-1]).sum()])/50
            local=R.T@(target-x[j,3:6])
            data.append((basis(pos,R,x[j,5]),local,dev[j],ep[j],t[j]))
    X,Y,val,e,dt=map(np.stack,zip(*data))
    assert not set(e[val])&set(e[~val]) and len(set(e[val]))>15
    def solve(weights):
        return np.linalg.solve(X.T@(X*weights[:,None])+np.eye(X.shape[1])*.2,X.T@(Y*weights[:,None]))
    weights=(~val).astype(float)
    for i in range(4):
        fit=solve(weights)
        err=np.linalg.norm(X@fit-Y,axis=1)
        weights=(~val)*np.minimum(1,.025/(err+1e-6))
    print('windows',len(Y),'train',len(set(e[~val])),'dev',len(set(e[val])))
    stats=[]
    for near in (0,12,48):
        ix=val&(dt<=near)
        a=np.percentile(np.linalg.norm(Y[ix],axis=1),[50,90])*1000
        b=np.percentile(err[ix],[50,90])*1000
        print(near,ix.sum(),a.round(2),b.round(2))
        stats.append(np.r_[near,ix.sum(),a,b])
    assert np.isfinite(fit).all() and stats[-1][-2]<stats[-1][-4]
    np.savez(F/'sponge-servo.npz',fit=fit,stats=stats,train=len(set(e[~val])),dev=len(set(e[val])))
if __name__=='__main__':run()
