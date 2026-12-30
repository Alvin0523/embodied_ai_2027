"""Extract fixed transforms from the supplied asset. No environment observations."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R
sys.path[:0]=['ecm2027_sim_track','ecm2027_sim_track/examples/policy_docker']
from robofinals.distributed.chamber_schema import JOINT_NAMES,JOINT_DEFAULT_POS

def transform(p,r):
    t=np.eye(4)
    t[:3,:3]=r.as_matrix()
    t[:3,3]=p
    return t

def frame(j,i):
    q=j.GetAttribute('physics:localRot'+i).Get()
    return transform(j.GetAttribute('physics:localPos'+i).Get(),R.from_quat([*q.GetImaginary(),q.GetReal()]))

def export():
    from pxr import Usd
    stage=Usd.Stage.Open(str(next(Path('ecm2027_sim_track/robofinals/data/assets').glob('galbot*/usd/*usda')).resolve()))
    chain=[]
    for name in ['leg_joint'+str(i) for i in range(1,6)]+['head_joint1','head_joint2']:
        j=stage.GetPrimAtPath('/galbot_one_golf/joints/'+name)
        axis=np.eye(3)['XYZ'.index(j.GetAttribute('physics:axis').Get())]
        chain.append((JOINT_NAMES.index(name),frame(j,'0'),axis,np.linalg.inv(frame(j,'1'))))
    dest=Path('out/finish/head.json')
    dest.write_text(json.dumps([list(JOINT_DEFAULT_POS),[[int(i),a.tolist(),axis.tolist(),b.tolist()] for i,a,axis,b in chain]],default=float))
if __name__=='__main__':export()
