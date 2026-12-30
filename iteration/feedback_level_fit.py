"""Predict the insert's normal in the gripper frame using measured pickup state, before placement."""
from feedback_install_fit import D,features
from hybrid_drop_fit import fit
from scipy.spatial.transform import Rotation
import json,numpy as np
def unit(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-6)
def estimate(p0,a0,g0,mu):
    return features(p0,a0,a0,g0,mu,1)[...,0:26]
def train():
    db=np.load(D/'replacement-expanded-TRAIN.npz')
    m=db['truth'];ids=db['ep'][m]
    assert len(ids)==306
    pose=db['wrist'][m,1];rot=db['rot'][m,1];g=db['angle'][m,1]
    stop=6
    shaft=Rotation.from_quat(db['object'][m,stop,3:]).as_matrix()[:,:,2]
    wanted=np.einsum('nji,nj->ni',db['rot'][m,stop],shaft)
    def model(mask):
        mu=np.median((pose-.26*rot[:,:,0])[mask],axis=0)
        x=estimate(pose,rot,g,mu)
        return mu,fit(x[mask],wanted[mask]),x
    v=np.empty_like(wanted)
    for i in range(5):
        test=ids%5==i
        mu,w,x=model(~test)
        v[test]=unit(x[test]@w)
    mu,w,x=model(np.ones(len(ids),bool))
    def stats(q):
        return np.percentile(np.rad2deg(np.arccos(np.clip(np.einsum('ni,ni->n',q,wanted),-1,1))),[50,80,90]).round(2).tolist()
    result=dict(split='train',episodes=len(ids),grasp_tick=28,rotation=w.tolist(),mu=mu.tolist(),predicted_degrees=stats(v),unchanged_degrees=stats(rot[:,2,:]),shaft_degrees=stats(np.tile([1.,0.,0.],(len(ids),1))))
    print({k:x for k,x in result.items()if 'degrees' in k})
    with (D/'install-level-v1.json').open('x')as f:json.dump(result,f,indent=2)
if __name__=='__main__':train()
