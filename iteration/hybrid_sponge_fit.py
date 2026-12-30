"""Save a compact calibration from TRAIN contacts. No scene positions are saved."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation as R
D=Path("out/recheck/hybrid-sponge")
def main():
    a=np.load(D/'TRAIN-contact.npy')
    m=a[:,14:].reshape(-1,3,3)
    ok=(abs(a[:,5])<25)&(a[:,13]<.01)&(abs(m[:,1,1])>.93)
    assert len(a)==178 and ok.sum()==157 and len(np.unique(a[:,0]))==len(a)
    z=R.from_matrix(np.where(m[ok,1,1,None,None]<0,np.array([[-1],[-1],[1]])*m[ok],m[ok])).mean().as_matrix()
    out=dict(split='train',support=int(ok.sum()),total=len(a),offset=np.median(a[ok,6:9],axis=0).tolist(),
             orientation=z.tolist(),height=float(np.median(a[ok,12])),
             old_mm=np.percentile(np.linalg.norm(a[:,1:3],axis=1),[10,50,90]).tolist(),
             corrected_mm=np.percentile(np.linalg.norm(a[:,3:5],axis=1),[10,50,90]).tolist())
    with (D/'fit.json').open('x')as f:json.dump(out,f,indent=2)
    print(out)
if __name__=='__main__':main()
