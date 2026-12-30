"""CPU TRAIN-only check of added value of wrist pixels for carried-object location."""
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from hybrid_drop_fit import D,build,fit,json


def montage(i):
    path=f'out/finish/cache/{i:03d}.npz'
    with np.load(path)as z:
        assert int(z['episode'])==i and not z['dev']
        idx=np.searchsorted(z['ix'],z['r']+np.array([-32,-8,0]))
        assert np.all(z['ix'][idx]==z['r']+np.array([-32,-8,0]))
        q=np.load(f'out/finish/rim/{i:03d}.npz')['raw']
        assert np.array_equal(z['raw'][idx[-1]],q)
        return z['images'][idx,1]


def desc(rgb,bins):
    g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
    inten=(g-g.mean())/max(g.std(),18.)
    grad=(g-cv2.GaussianBlur(g,(0,0),1.8))/17.
    return cv2.resize(np.dstack([inten,abs(grad)]),(bins,bins),interpolation=cv2.INTER_AREA).reshape(-1)


def predict(X,y,tr,ev,reg):
    W=np.linalg.solve(X[tr].T@X[tr]+np.diag(reg),X[tr].T@y[tr])
    return X[ev]@W


def main():
    cv2.setNumThreads(1)
    z=np.load(D/'TRAIN.npz')
    e=np.repeat(z['ep'],3)
    with ThreadPoolExecutor(max_workers=3)as pool:
        imgs=np.stack(list(pool.map(montage,z['ep']))).reshape(-1,96,96,3)
    r=z['rot'][:,:3].reshape(-1,3,3)
    tip,x=build(r,z['gripper'][:,:3].reshape(-1),3)
    y=z['object'][:,:3,:3].reshape(-1,3)-z['wrist'][:,:3].reshape(-1,3)-tip
    near=(r[:,1,1]<-.78)&(r[:,0,0]>.28)
    rows=[]
    for bins in (0,6,12,18):
        add=np.stack([desc(img,bins)for img in imgs])if bins else np.empty((len(e),0))
        X=np.c_[x,add]
        for lam in ([0]if bins==0 else [5.,50.,500.]):
            reg=np.r_[1.e-5,np.full(x.shape[1]-1,.65),np.full(add.shape[1],lam)]
            pred=np.zeros_like(y)
            for i in range(5):
                tr=e%5!=i
                pred[~tr]=predict(X,y,tr,~tr,reg)
            err=np.linalg.norm((pred-y)[:,:2],axis=1)*1000
            metric=np.c_[np.percentile(err,[50,90]),np.percentile(err[near],[50,90])]
            print(bins,lam,metric.round(2).ravel())
            rows.append(dict(bins=bins,reg=lam,contacts=len(e),near=int(near.sum()),xy_mm=metric.tolist()))
    (D/'wrist-check.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':main()
