"""CPU-only kinematic transition checks. No simulator score or evaluation data."""
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from hybrid_install import Install,_rot

class Seat:
    def __init__(self,ok):self.ok=ok;self.calls=0
    def observe(self,obs):
        self.calls+=1
        return self.ok and self.calls>=5

class Route:
    def __init__(self,*args):self.clear=0;self.release=args[2]
    def capture(self,obs,t):
        if t>self.release and abs(obs['gripper_pos'][1])<.45 and obs['eef_pos'][1,2]>.08:
            self.clear+=1
        else:self.clear=0

def trial(fault='',prefix=20):
    start=np.array([.48,-.12,.86])
    old=np.array([.60,.14,1.07])
    axis=Rotation.from_euler("y",-np.pi/2).as_matrix()
    prev=np.zeros(20,dtype=np.float32)
    prev[6]=1.
    prev[7:10]=start+.21*axis[:,0]+[0,0,.14]
    prev[10:14]=Rotation.from_matrix(axis).as_quat()
    prev[14:16]=[1.,-1.]
    cmd=[np.repeat(prev[None],4,0) for _ in range(prefix)]
    history=[(1.58,1.11)]*prefix
    found=dict(start=start,old=old,visual=[dict(visual_class='replacement')]*3,
               peak=start[2]+.14,close=4*prefix-16,release=4*prefix-48,held=6,orientation=axis)
    checker=Seat(fault!='invisible')
    ctrl=Install(found,cmd,history,verifier=checker)
    xyz=np.zeros(3)
    def plant(obs):return tips.copy(),hand.copy(),xyz.copy(),np.eye(3)
    with patch('hybrid_install._measured',plant),patch('night_close_policy.Approach',Route):
        for k in range(451):
            a=cmd[-1][-1]
            xyz[:2]+=.08*np.array([a[16]+a[17],a[17]-a[16]])*.5
            hand=a[7:10].astype(float).copy()
            tip=xyz+hand-.21*_rot(a)[:,0]
            if ctrl.stage=='lower' and fault!='float' and tip[2]<old[2]+.058:
                hand[2]+=old[2]+.058-tip[2]
                tip[2]=old[2]+.058
            if fault=='miss' and k==1:hand[0]+=.16
            tips=np.stack([np.array([.2,-.7,1.36]),tip])
            value=.1 if (a[15]>0 and fault!='jam') or fault=='empty' else 1.58
            obs=dict(gripper_pos=np.array([.1,value]),joint_pos=np.zeros(77),
                     eef_pos=np.array([[0,0,0],[0.,0.,tip[2]-old[2]-.058]]),eef_quat=np.zeros((2,4)))
            row=ctrl.predict(obs)
            assert row.shape==(4,20) and len(cmd)==len(history)
            if ctrl.release is None:assert np.all(row[:,15]<0)
            if ctrl.failed or ctrl.done:break
    print('plant',fault or 'loaded',len(cmd)-prefix,ctrl.stage,ctrl.reason,ctrl.support,checker.calls)
    if not fault:
        assert ctrl.done and ctrl.seated and ctrl.route.clear>=13 and ctrl.release<ctrl.exit_tick
        assert ctrl.support==2 and checker.calls>=13
    else:
        assert ctrl.failed and not ctrl.done
        if fault in ('float','miss','empty'):assert ctrl.release is None
    return np.concatenate(cmd[prefix:])

if __name__=='__main__':
    assert np.allclose(trial(),trial(prefix=171))
    for f in ('float','jam','miss','invisible','empty'):trial(f)
    print('PASS CPU installation gates and history invariance')
