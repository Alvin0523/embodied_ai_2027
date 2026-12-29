"""Use a retained grasp and a registered disk to estimate a fresh placement.

The public model has no trajectory, demonstration ID, success signal, or
simulator attribute. Public grasp memory is captured once after jaw closure.
"""
from pathlib import Path
import json,numpy as np
from scipy.spatial.transform import Rotation
D=Path('out/recheck/field')
def xfeatures(p0,r0,r,g,center):
    # Current orientation and aperture plus the fully observable pickup pose.
    offset=(center-(p0-.26*r0[...,0]))*15.
    rel=np.einsum('...ji,...j->...i',r0,offset)
    shape=p0.shape[:-1]
    def flat(x):return x.reshape(shape+(9,))
    col=lambda v:np.asarray(v).reshape(shape+(1,))
    return np.concatenate([np.ones(shape+(1,)),flat(r.swapaxes(-2,-1)),col((g-1.59)*20.),
                           offset,rel,flat(r0),flat(r@r0.swapaxes(-2,-1))],axis=-1)
def features(p0,a0,R,g,mu,mode):
    feat=xfeatures(p0,a0,R,g,mu)
    body=feat[...,:11]
    if mode==0:return body
    if mode==1:return feat
    # Curvature and articulation terms in the measured hand frame.
    offset=feat[...,11:14]
    return np.concatenate([feat,offset[...,None,:].repeat(3,axis=-2).reshape(feat.shape[:-1]+(9,))*feat[...,1:10],
                 feat[...,1:10]*feat[...,10:11],feat[...,14:17]*feat[...,10:11]],axis=-1)

def limit(d,c):
    return d*min(1.,c/max(1e-10,np.linalg.norm(d)))

def level(ref,n,cap):
    v=ref@n
    turn=np.cross(v,[0.,0.,1.])
    if v[2]<.65 or np.linalg.norm(turn)<1e-6:return ref
    q=np.arccos(np.clip(v[2],-1.,1.))
    return Rotation.from_rotvec(turn*min(q,cap)/np.linalg.norm(turn)).as_matrix()@ref

class Placement:
    def __init__(self,grip,verifier,old,mode):
        assert mode in ('mount','balance','level')
        self.mode=mode
        self.mount=np.array(old,copy=True)
        self.adjusted=False
        self.delta=None
        self.normal=None
        self.memory=None
        self.samples=[]
        disk=getattr(verifier,'center',None)
        if disk is not None and np.linalg.norm(disk[:2]-old[:2])<.098:
            self.mount[:2]=disk[:2]
            self.adjusted=True
        if mode=='mount' or not grip or not self.adjusted:return
        self.p0=p=np.array(grip['wrist'])
        self.a0=a=np.array(grip['axes'])
        self.g0=g=float(grip['angle'])
        if not (1.<g<1.665 and np.isfinite(np.r_[p,a.ravel(),g]).all()):return
        db=json.loads((D/'install-offset-v1.json').read_text())
        assert db['split']=='train' and db['episodes']==306 and db['folds']==5
        f=db['models'][db['selected']]
        assert f['grip_tick']==28 and f['mode']==2
        self.center=np.array(f['mu'])
        self.dist=float(np.linalg.norm(p-.26*a[:,0]-self.center))
        if self.dist>.22:return
        self.memory=np.array(f['w'])
        if mode=='level':
            w=json.loads((D/'install-level-v1.json').read_text())
            assert w['split']=='train' and w['grasp_tick']==28 and w['episodes']==306
            u=features(p,a,a,g,np.array(w['mu']),1)[:26]@np.array(w['rotation'])
            if np.linalg.norm(u)>.65:self.normal=u/np.linalg.norm(u)
    def orient(self,ref):
        return ref if self.normal is None else level(ref,self.normal,.21)
    def goal(self,t,tip,obs,stage):
        use=self.mount.copy()
        if self.memory is None or stage not in ('carry','lower'):return use
        R=Rotation.from_quat(obs['eef_quat'][1]).as_matrix()*[1.,-1.,-1.]
        g=float(obs['gripper_pos'][1])
        x=features(self.p0,self.a0,R,g,self.center,2)
        d=R@(x@self.memory)
        if not np.isfinite(d).all() or np.linalg.norm(d)>.17 or d[2]>-.03:
            return use
        shift=limit(d[:2],.045)
        if self.delta is None:self.delta=shift
        else:self.delta+=limit(.28*(shift-self.delta),.003)
        use[:2]-=self.delta
        self.samples.append(dict(tick=t,held_offset=d.tolist(),tip_goal=use.tolist(),
                           target=self.mount.tolist(),estimated=(tip+d).tolist(),phase=stage))
        return use

def tracking(out,local,q,now,prior):
    # Limit only the new displacement. Keep the commanded motion inside the
    # feedback envelope, leaving the independent robot-side rejection active.
    for f in (1.,.75,.5,.25,0.):
        xyz=prior+f*(out[7:10]-prior)
        if abs(now[2]-xyz[2]+.21*q[2,0])<=.090 and np.linalg.norm(local-xyz)<=.111:
            out[7:10]=xyz
            return True
    return False
