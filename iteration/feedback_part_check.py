from feedback_part import GraspFrame
from hybrid_drop_fit import build,fit
from pathlib import Path
import numpy as np,json
def main():
 d=Path('out/recheck/hybrid-sponge/drop')
 z=np.load(d/'TRAIN.npz')
 old=np.load('out/finish/rim-fit.npz')['offset']
 ids=np.repeat(z['ep'],3)
 rot=z['rot'][:,:3].reshape(-1,3,3)
 ang=z['gripper'][:,:3].reshape(-1)
 pos=z['wrist'][:,:3].reshape(-1,3)
 part=z['object'][:,:3,:3].reshape(-1,3)
 tip,x=build(rot,ang,3)
 y=part-pos-tip
 f=GraspFrame(old,.8)
 np.testing.assert_allclose(f.W,fit(x,y),atol=1.e-6)
 delta=np.zeros_like(tip)
 assert len(set(ids))==365 and len(ids)==1095
 for k in range(5):
  test=ids%5==k
  f.W=fit(x[~test],y[~test])
  for i in np.flatnonzero(test):delta[i]=rot[i]@f.estimate(rot[i],ang[i])
 assert abs(delta[:,2]).max()<1.e-5 and np.linalg.norm(delta,axis=1).max()<.033
 pts=pos+rot@old
 def error(P):
  mm=1000*np.linalg.norm(P[:,:2]-part[:,:2],axis=1)
  return [round(float(v),3) for v in np.percentile(mm,[50,90])]
 report=dict(split='TRAIN',folds=5,episodes=len(set(ids)),rows=len(x),query='release -32, -8 and release',
             metric='horizontal error in mm, median and p90',fixed=error(pts),corrected=error(pts+delta))
 print(report)
 (d/'feedback-part-folds.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
