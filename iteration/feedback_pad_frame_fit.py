"""Calibrate the chamber-frame wrist direction on one vote per TRAIN trial.

Use the positive-X side, a forward base, and the upright grasp family. Exclude
the orthogonal grasp family because those demonstrations approach with the
other pair of pad edges. No trial number, state or score is used at runtime.
"""
from pathlib import Path
import numpy as np,json
from scipy.spatial.transform import Rotation
from feedback_pad_fit import X,L,C
D=Path('out/recheck/field')

def fit():
    assert len(L)==800
    axis=X[:,14:17]
    tip=X[:,11:14]-.21*axis
    rel=tip[:,:2]-C
    ok=(X[:,1]>1.03)&(X[:,1]<1.28)&(X[:,23]>.94)&(axis[:,1]>.04)&(axis[:,2]>.93)
    ok&=(tip[:,2]<1.09)&(tip[:,2]>.865)&(np.abs(rel[:,1])<.25)&(rel[:,0]>.06)&(rel[:,0]<.32)
    ok&=(-X[:,17]>np.cos(np.pi/4))&(X[:,18]<0)&(axis[:,0]<0)
    ids=np.searchsorted(L[:,4],np.flatnonzero(ok),side='right')-1
    assert ids.min()>=0 and len(np.unique(ids))>=50
    poses=X[ok]
    view=np.arctan2(poses[:,23],poses[:,22])
    units=np.c_[view,poses[:,14:17],poses[:,1]]
    votes=np.array([np.median(units[ids==i],axis=0) for i in np.unique(ids)])
    q=np.percentile(votes,[20,50,80,90],axis=0)
    default=json.loads(Path('out/recheck/night-roll/fit.json').read_text())
    # Project the median wrist roll into a common overhead approach frame,
    # once near each of the upper heading quantiles of this demonstration mode.
    canonical=Rotation.from_euler('z',q[:,0:1]).as_matrix()
    jaw=canonical@np.array(default['gripper_axis'])
    shaft=canonical@np.array(default['axis'])
    result=dict(kind='train',episodes=len(votes),frames=len(poses),quantiles=[20,50,80,90],
                fields=['heading_rad','shaft_x','shaft_y','shaft_z','grip'],
                q=q.tolist(),jaw=jaw.tolist(),shaft=shaft.tolist())
    print('n',len(votes),'heading',np.degrees(q[:,0]).round(2),'jaw angles',np.degrees(np.arctan2(-jaw[:,1],-jaw[:,0])).round(2))
    print('axes',shaft.round(3),'/ median measured',q[1,1:4])
    path=D/'pad-frame-v1.json'
    if path.exists():assert json.loads(path.read_text())==result
    else:path.write_text(json.dumps(result,indent=2))
if __name__=='__main__':fit()
