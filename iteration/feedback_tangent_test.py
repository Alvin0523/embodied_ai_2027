"""Check entry observations, simulated free movement and existing vetoes. No contact predictions."""
from types import SimpleNamespace
from pathlib import Path
import numpy as np,sys,json,hashlib
from scipy.spatial.transform import Rotation as R
from feedback_reach_lookahead import Lookahead
from feedback_press_retry import Again,heading
from unittest.mock import patch
from hybrid_launch import plan_for
from feedback_pair_worker import cases
from galbot_client.hybrid_backend import Profile

def predict(entry,model,owner,*,block=None):
    # Contact-free forecast. The gripper and base remain held.
    q=np.asarray(entry['q'])
    pose,_=model.fk(q)
    origin=pose[:3,3].copy()
    frame=np.asarray(entry['frame'])
    point=np.asarray(entry['point'])
    base=point+.21*np.asarray(entry['now'])[:,0]-frame@origin
    saved=np.asarray(entry['prev'])
    local=saved.copy()
    pressure=SimpleNamespace(phase='exit',age=100,halt=None,wall_touch=0,side_load=entry['ref'],
        load=entry['ref'],bottom=point[2]-.095,origin=point-[.24,0.,0.],depart=point-[.075,0.,0.])
    w=SimpleNamespace(near=SimpleNamespace(total=0.),pressure=pressure,done=False,failed=None,
        gate=SimpleNamespace(retained=lambda:block!='grip'),sides=None,
        departure=SimpleNamespace(history=[],since=None),_stage=lambda x:None)
    owner.first=point+[entry['release'],0.,0.]
    owner.confirmed_slide=(block!='detection')
    owner.shear_check=owner.protect_retry=True
    owner.wall_pivot=(block!='old')
    t=entry['t']
    for j in range(16):
        pose,jac=model.fk(q)
        now=frame@pose[:3,:3]*[1.,-1.,-1.]
        tip=base+frame@pose[:3,3]-.21*now[:,0]
        goal=R.from_quat(local[10:14])
        desired=frame@goal.as_matrix()*[1.,-1.,-1.]
        angle=R.from_matrix(now.T@desired).magnitude()
        lag=np.linalg.norm(local[7:10]-pose[:3,3])
        actual=heading(now);request=heading(desired)
        released=entry['release']+point[0]-tip[0]
        if not (-2.908<q[54]<-2.45 and 2.<q[60]<2.89 and -.725<q[62]<-.495 and
                abs(q[64])<.59 and .407<actual<.638 and .41<request<.638 and
                .023<released<.103 and lag<.020 and angle<.105):
            owner.finish(t+4*j,'pose limit')
            break
        w.diag=t+4*j
        sample=dict(entry['gate'],tick=w.diag)
        obs=dict(joint_pos=q,eef_quat=[R.identity().as_quat(),R.from_matrix(now).as_quat()])
        if block=='stale' and j==1:sample['tick']-=4
        if block=='moving' and j==2:w.near.total=.0001
        if block=='gap' and j==2:tip[0]+=.022
        if block=='base':local[16]=.04
        tips=np.stack((tip+[0.,.4,0.],tip))
        with patch('feedback_press_retry._measured',return_value=(tips,pose[:3,3],base,frame)):
            out=owner.apply(w,obs,local,local,sample)
        if block in ('grip','detection','base'):
            assert out is local and owner.started is None
            return
        if block=='old':
            assert owner.log[-1]['action']=='pitch' and owner.free_pitch is None
            return
        assert np.array_equal(local[:7],out[:7]) and np.array_equal(local[14:],out[14:])
        if owner.free_pitch is not None:
            assert np.linalg.norm(local[7:10]-out[7:10])<=.001051
        if owner.closed:break
        local=out
        q=model._step(q,pose,jac,local[7:10],R.from_quat(local[10:14]).as_matrix())
    if block:
        assert owner.closed and not owner.rearmed and owner.log[-1]['action'] in (
                'stale sample','folded pivot clearance','unload guard'),owner.log[-1]
        return
    assert owner.rearmed and owner.closed and w.near.keep_unloaded_pose
    assert owner.log[-1]['action']=='rearm' and owner.log[-2]['ready']==3
    assert owner.log[-2]['drift']<.0035 and .008<owner.log[-2]['observed']<.032
    assert abs(owner.spent-.020)<1.e-7


def main(path):
    table=plan_for('whole-tangent')
    assert table==[dict(k,wall_pivot=True) for k in plan_for('whole-shear')]
    assert len(table)==len(set(r['scene']for r in table))==20
    for k in range(10):assert cases(table,k)==(2*k,2*k+1)
    opts=dict(wall='verified',surface_checks=True,shear_check=True,wall_pivot=True)
    Profile(**opts)
    assert not Profile().wall_pivot
    for bad in [dict(wall_pivot=1),dict(shear_check=False),dict(finger_clearance=True),dict(free_roll=True)]:
        try:Profile(**{**opts,**bad})
        except ValueError:continue
        raise AssertionError(bad)
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='83aa8198ce8f2b41cce4fc873bf85c52d95f37b55570a300cd4545d7a4d9d488'
    records=json.loads(path.read_text())
    model=Lookahead(json.loads(Path("iteration/kinematics.json").read_text()),[0,0,1],[0,0],.01)
    for item in records:
        for veto in (None,'grip','detection','stale','base','gap','moving','old'):
            predict(item,model,Again(pitch_retry=True),block=veto)
    print(len(records),'forecast checks with retained grip, view, pose and motion vetoes passed')


if __name__=='__main__':
    main(Path(sys.argv[1]))
