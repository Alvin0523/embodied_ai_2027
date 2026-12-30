"""Match public wrist camera and pre-open labels. No live use."""
from hybrid_drop_wrist import *
from pathlib import Path
from scipy.spatial.transform import Rotation


def images(row):
    p=Path(row['path']); t=row['tick']
    cam=cv2.VideoCapture(str(next(p.parent.rglob('right_hand_camera_rgb.mp4'))),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    cam.set(cv2.CAP_PROP_POS_FRAMES,t)
    ok,b=cam.read()
    cam.release()
    assert ok
    return cv2.resize(b,(96,96),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()


def main():
    cv2.setNumThreads(1)
    z=np.load(D/'TRAIN.npz')
    archive=np.load(D/'archive.npz')
    e=np.repeat(z['ep'],3)
    rows=json.loads((D/'archive.json').read_text())
    outcome=np.array([bool(r['pack'])for r in rows])
    with ThreadPoolExecutor(max_workers=3)as pool:
        imgs=np.stack(list(pool.map(montage,z['ep']))).reshape(-1,96,96,3)
        filmed=np.stack(list(pool.map(images,rows)))
    r=z['rot'][:,:3].reshape(-1,3,3)
    tip,x=build(r,z['gripper'][:,:3].reshape(-1),3)
    y=z['object'][:,:3,:3].reshape(-1,3)-z['wrist'][:,:3].reshape(-1,3)-tip
    tip_live,x_live=build(archive['rot'][:,-1],archive['gripper'][:,-1],3)
    target=np.nanmedian(archive['cues'][:,-3:,6:8],axis=1)
    bias=np.array(json.loads((D/'proposal.json').read_text())['bias'])
    for bins,lam in [(0,0),(6,5),(12,50),(18,50)]:
        X=np.c_[x,np.stack([desc(img,bins)for img in imgs])]if bins else x
        live=np.c_[x_live,np.stack([desc(img,bins)for img in filmed])]if bins else x_live
        reg=np.r_[1.e-5,np.full(x.shape[1]-1,.65),np.full(X.shape[1]-x.shape[1],lam)]
        W=np.linalg.solve(X.T@X+np.diag(reg),X.T@y)
        pred=archive['wrist'][:,-1]+tip_live+live@W
        err=pred[:,:2]-target-bias
        dist=np.linalg.norm(err,axis=1)*1000
        zhigh=pred[:,2]>.800
        auc=np.mean(dist[~outcome,None]>dist[outcome])
        guide=zhigh&(dist>40.)
        print('bins',bins,'AUC',round(auc,3),'high at risk positive',np.flatnonzero(guide&outcome),'negative',np.flatnonzero(guide&~outcome))
        print('last6 xyz',np.c_[err*1000,(pred[:,2]-.8)*1000][-6:].round())
        print('median and p90',np.percentile(dist[outcome],[50,90]).round(),np.percentile(dist[~outcome],[50,90]).round())


if __name__=='__main__':main()
