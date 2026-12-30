"""CPU preflight, no task or renderer. Use public pre-close wrist and head images."""
from types import SimpleNamespace
from copy import deepcopy
import cv2
import numpy as np
from intent_wipe import AdjustedTransfer, source, CAMS, MAX_RAD, MAX_XYZ, Rotation, wrist, UP_TICKS


def step(model,obs):
    w=model.wipe
    def predict(obs):
        t=len(w.cmd)*4
        out=w.prefix[t:t+4] if t<w.cut else np.tile(w.cmd[-1][-1],(4,1))
        w.cmd.append(out.copy())
        return out
    w.predict=predict
    return model.predict(obs)


def check():
    for i in (0,2):
        folder,s,spec,prefix=source(i)
        t0=s['next_grip']
        assert not np.any(prefix[t0:,16:])
        z=np.load(folder/'robot.npz')
        cams={k:cv2.VideoCapture(str(next(folder.rglob(k+'.mp4')))) for k in (CAMS[0],CAMS[2])}
        for c in cams.values():
            c.set(1,t0-16)
        observations=[]
        for t in range(t0-16,t0+1,4):
            obs=dict(joint_pos=z['q'][t//4],gripper_pos=z['g'][t//4],eef_pos=z['p'][t//4])
            for k,c in cams.items():
                obs[k]=c.read()[1][:,:,::-1].copy()
                for _ in range(3):
                    c.grab()
            observations.append(obs)
        for c in cams.values():
            c.release()
        for deep in (False,True):
            w=SimpleNamespace(prefix=prefix,cmd=list(prefix[:t0-16].reshape(-1,4,20)),close=t0,cut=len(prefix))
            model=AdjustedTransfer(w,deep)
            for obs in observations:
                cmd=step(model,obs)
            p=model.pivot
            print('Preclose replay',s['scene'],deep,p.correct,p.abort,getattr(p,'goal',None))
            assert p.abort is None
            if i==2:
                assert p.close==t0 and not p.correct and np.array_equal(cmd,prefix[t0:t0+4])
                continue
            assert p.correct and p.close is None and w.close==t0+4 and (cmd[:,15]>0).all()
            stale=deepcopy(p)
            for t in range(t0+4,t0+20,4):
                assert stale.live(t,cmd[-1],obs)[15]>0
            assert stale.abort and stale.close is None
            # Kinematics-only sequence. Give the controller fresh aligned
            # evidence solely to exercise its motion and bounds, never a score.
            def sensor(t,obs):
                last=w.cmd[-1][-1]
                pose=np.eye(4)
                pose[:3,3]=last[7:10]
                pose[:3,:3]=Rotation.from_quat(last[10:14]).as_matrix()
                xyz=pose[:3,3]+pose[:3,:3]@p.offset
                return pose,xyz,np.array([54.,50.,820.]),0.
            p.sense=sensor
            for t in range(t0+4,t0+132,4):
                step(model,obs)
                if p.close is not None:
                    break
            assert not p.abort and p.close==t and w.cut==t+UP_TICKS and model.gate.close==t
            issued=np.concatenate(w.cmd)
            a=issued[t0-1:]
            assert np.linalg.norm(np.diff(a[:,7:10],axis=0),axis=1).max()<=MAX_XYZ+1e-6
            rot=Rotation.from_quat(a[:,10:14])
            assert (rot[:-1].inv()*rot[1:]).magnitude().max()<=MAX_RAD+1e-6
            assert np.array_equal(issued[:t0],prefix[:t0]) and (issued[t0:t,15]>0).all() and (issued[t:,15]<0).all()
            lifted=deepcopy(obs)
            lifted['gripper_pos'][1]=1.2
            for tick in range(t+4,w.cut,4):
                out=step(model,lifted)
                assert (out[:,15]<0).all() and not np.any(out[:,16:])
            assert out[-1,9]-cmd[-1,9]>.25
            print('Synthetic tracking and stale-abstention passed',t,w.cut)


if __name__=='__main__':
    cv2.setNumThreads(1)
    check()
