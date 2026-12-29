"""Observation-only pre-grasp planning for the mobile GalBot.

Project small changes of the sponge approach through the seven-joint arm
Jacobian. Rotation about the gripper closing axis leaves jaw alignment and
the tracked object center invariant. Final image/servo checks are external.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R
from tray_geometry import arms,default,transform
ARM=arms[1]
IDX=np.array([j for j,*_ in ARM[-7:]])
LO,HI=np.radians([[-172.13,-92.13,-167.13,-107.13,-167.13,-42.13,-88.13],
                  [172.13,92.13,167.13,147.13,167.13,47.13,88.13]])
BIAS=np.asarray(default)[IDX]
def differential(q):
    T=transform(q,ARM[:-7])
    axes=[];points=[]
    for i,a,axis,b in ARM[-7:]:
        T=T@a
        axes.append(T[:3,:3]@axis)
        points.append(T[:3,3])
        z=np.eye(4)
        z[:3,:3]=R.from_rotvec(np.array(axis)*(q[i]+default[i])).as_matrix()
        T=T@z@b
    axes=np.asarray(axes)
    J=np.r_[np.cross(axes,T[:3,3]-points).T,axes.T]
    return T,J

def select(q,rot,offset,mode):
    """Choose least tilt providing wrist clearance. No simulator FK calls."""
    T,J=differential(q)
    joint=q[IDX]+BIAS
    # Public differential-IK sensitivity. Re-evaluated by measured servo
    # error and the camera before a close, never sent as joint positions.
    dls=J.T@np.linalg.inv(J@J.T+.05**2*np.eye(6))
    cases=[]
    for amount in (.0,.04,.08,.12,.16):
        tilt=rot@R.from_rotvec([0.,-amount,0.]).as_matrix()
        move=(rot-tilt)@offset
        dx=np.r_[move,R.from_matrix(tilt@rot.T).as_rotvec()]
        delta=dls@dx
        nxt=joint+delta
        reserve=np.minimum(nxt-LO,HI-nxt)
        cases.append((amount,reserve[5],delta[4],delta[6],reserve.min(),np.linalg.norm(move)))
    valid=[c for c in cases if c[4]>=-.003 and c[2]>=-.008 and c[3]>=-.008 and c[5]<.045]
    desired=.102 if mode!='deep' else .185
    selected=min(valid,key=lambda c:(max(0.,desired-c[1]),c[0])) if valid else cases[0]
    return float(selected[0]),[[float(x)for x in row] for row in cases]

class Approach:
    def __init__(self,mode):
        assert mode in ('grasp','deep','center','place','pocket')
        self.mode=mode
        self.choice=None
        self.pitch=0.
        self.reposition=False
        self.settled=False
        self.moving=False
        self.origin=None
        self.requested=None
    def plan(self,hand,t,obs,rot,wrist,cur,target):
        q=np.asarray(obs['joint_pos'])
        azimuth=np.arctan2(-rot[1,0],-rot[0,0])
        if (self.choice is None and .045<azimuth<.445 and q[62]<-.64 and q[60]<-.01 and
                q[64]<-.05 and np.linalg.norm(cur[:2]-target[:2])<.16
                and (R.from_matrix(wrist.T@rot)).magnitude()<.32
                and cur[2]-target[2]>.050 and obs['gripper_pos'][1]<.45):
            self.choice,options=select(q,rot,hand.track.offset,self.mode)
            self.reposition=bool(self.choice and self.mode in ('center','place','pocket'))
            if self.reposition and self.mode in ('center','pocket'):
                # Nearby training lifts retain lateral reach. Keep the
                # learned lift in x,z and omit the inward shift on this branch.
                hand.lift=hand.lift.copy()
                hand.lift[1]=0.
            hand.record(t,'pregrasp',pitch=self.choice,azimuth=float(azimuth),
                        distal=q[[60,62,64]].tolist(),candidates=options)
        if not self.choice:return rot
        if cur[2]-target[2]>.034:self.pitch=min(self.choice,self.pitch+.023)
        return rot@R.from_rotvec([0.,-self.pitch,0.]).as_matrix()

    def adjust(self,hand,t,goal,drive,obs):
        if not self.reposition or self.settled:return drive
        if self.pitch+.001<self.choice:return drive
        base=hand.track.base
        if self.origin is None:
            self.origin=base[:2,3].copy()
            # Pick a nearby reach inside the expert range. Translation
            # changes which arm posture reaches the same observed sponge.
            self.requested=goal[:2].clip([.300,-.346],[.435,-.286])
            hand.record(t,'workspace',local=goal[:2].tolist(),aim=self.requested.tolist())
        if (np.linalg.norm(base[:2,3]-self.origin)>.120 or
            obs['gripper_pos'][1]>=.45):
            # Keep the learned path and workspace bounds as a fallback.
            self.settled=True
            hand.record(t,'workspace bound')
            return drive
        e=goal[:2]-self.requested
        gap=float(np.linalg.norm(e))
        if gap<.008 or self.moving and gap<.011:
            self.settled=True
            hand.record(t,'workspace settled',gap=gap,actual=goal[:2].tolist())
            return np.zeros(2)
        self.moving=True
        return e*min(2.8,.098/max(1.e-6,gap))

    def carry(self,anchor,hand,t):
        if self.mode!='pocket' or not self.reposition or not self.settled:return
        # Do not undo the open-hand base adjustment as soon as the loaded
        # carry starts. Only the high approach uses this extra lateral reach.
        # The close-range alignment controller has its own independent fit.
        low=anchor.z['low'].copy()
        before=float(low[1])
        low[1]=min(low[1],-.230)
        anchor.z=dict(anchor.z,low=low)
        hand.record(t,'maintain reach',previous=before,center=float(low[1]))
