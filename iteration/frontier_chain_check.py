"""Archived sensor tests for joining motion components. No policy score inferred."""
import cv2,numpy as np
from types import SimpleNamespace as Stub
from unittest.mock import patch
import frontier_chain as c
from frontier_wipe import source,read,CAMS

class Fixture:
    def __init__(self,s,prefix,unbound):
        self.m=object()
        self.carried=read(__import__('pathlib').Path(s['source'])/'summary.json')
        self.seq=prefix
        self.finish=Stub(close_tick=None,allow_tick=None,seat=Stub(lost=False))
        self.grasp_tick=self.carry_tick=self.release_tick=None
        self.s=s
        self.i=0
        self.unbound=unbound
    def predict(self,obs):
        t=self.i
        if t==self.carried['carry_tick']:
            self.carry_tick=t
            self.grasp_tick=self.carried['grasp_tick']+4*self.unbound
        if t==self.s['release_tick']:self.release_tick=t
        if t==self.s['permit']:self.finish.allow_tick=t
        if t==self.s['next_grip']:self.finish.close_tick=t
        self.i+=4
        return self.seq[t:t+4]

class SimulatedHandoff:
    def __init__(self,backbone,anchor,close,cmd,history):
        assert len(cmd)==len(history)
        self.cmd=cmd
        self.backbone=backbone
    def predict(self,obs):
        a=self.cmd[-1].copy()
        a[:,16:]=0.
        self.cmd.append(a)
        return a

def check(i):
    folder,s,spec,prefix=source(i)
    close=s['next_grip']
    v=cv2.VideoCapture(str(next(folder.rglob('right_hand_camera_rgb.mp4'))))
    frames={}
    v.set(1,close-4)
    for t in range(close-4,close+161):
        if t%4: v.grab();continue
        ok,img=v.read()
        assert ok
        frames[t]=img[:,:,::-1].copy()
    v.release()
    robot=dict(np.load(folder/'robot.npz'))
    a=np.load(folder/'trace.npz')['cmd']
    for fault in ('none','stale','lost','wrong_grasp','tray_lost'):
        p=Fixture(s,a,fault=='wrong_grasp')
        model=c.Chain(p)
        with patch.object(c,'LiveWipe',SimulatedHandoff):
            for t in range(0,close+161,4):
                obs={k:robot[j][t//4].copy() for j,k in zip(('q','p','r','g'),('joint_pos','eef_pos','eef_quat','gripper_pos'))}
                when=close if t>=close and fault=='stale' else t
                obs[CAMS[2]]=frames.get(when,frames[close-4])
                if t>=close+88 and fault=='lost':obs['gripper_pos'][1]=1.71
                if t==close and fault=='tray_lost':p.finish.seat.lost=True
                out=model.predict(obs)
                if not model.block and model.wipe is None:assert np.array_equal(out,a[t:t+4])
                if model.block:
                    assert not out[:,16:].any()
                    if fault in ('wrong_grasp','tray_lost'):assert (out[:,15]>0).all()
            if fault=='none':
                assert model.wipe and model.wipe.backbone is p.m and model.start==close+124 and model.confirmed
                assert np.array_equal(np.concatenate(model.cmd)[:len(prefix)],prefix)
            else:assert model.block and model.wipe is None
            print(s['scene'],fault,model.block or model.start)
if __name__=='__main__':
    cv2.setNumThreads(1)
    check(0);check(2)
