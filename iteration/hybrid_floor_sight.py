"""Offline camera alignment test on recorded development windows."""
from hybrid_floor_compare import *
from tray_geometry import camera,pixels
import cv2
from night_chain_probe import frames

CASES=FOLDERS+['hybrid-diagnostics/park-1/97572/0','hybrid-diagnostics/roll-early-0/97562/0']
TIMES=[2500,1864,2364,3828,2444,1868,1868,2444]


def views(folder,t):
    p=D/folder
    r=readings(p)
    if r is None:return
    a,b,d=r
    point=d['tip'][a]
    f=np.load(D/'floor.npz')['right']
    column=point[:2]+d['frame'][a,:2,:2]@f[:2]
    column[1]=max(column[1],point[1]-.09)
    path=next(p.rglob('first_person_camera_rgb.mp4'))
    cam=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    cam.set(cv2.CAP_PROP_POS_FRAMES,t)
    try:
        for tick in range(t,t+100):
            if not cam.grab():break
            if tick%4:continue
            i=tick//4
            if i>=len(d['t']):break
            _,rgb=cam.retrieve()
            B=np.eye(4)
            B[:3,:3]=d['frame'][i];B[:3,3]=d['root'][i]
            yield tick,column,rgb[:,:,::-1].copy(),B@camera(d['q'][i]),d,i
    finally:cam.release()


def scan(col,rgb,cam,z):
    x=np.arange(-.04,.26,.002)
    y=np.arange(-.17,.27,.004)
    xx,yy=np.meshgrid(x+col[0],y+col[1])
    uv=pixels(cam,np.dstack((xx,yy,np.full(xx.shape,z))))
    im=cv2.remap(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),uv.astype('f'),None,cv2.INTER_LINEAR).astype('f')
    gr=im[:,8:]-im[:,:-8]
    support=(gr>25)&(im[:,8:]>160)
    resp=np.minimum(100.,np.maximum(gr,0)).mean(0)
    best=int(np.argmax(resp))
    k=best+4
    return np.r_[x[k],resp[best],support[:,best].mean(),np.argmax(support.mean(0))*2-32]


if __name__=='__main__':
    cv2.setNumThreads(1)
    for folder,t in zip(CASES,TIMES):
        data=[]
        for tick,col,rgb,cam,d,i in views(folder,t):
            data.append([scan(col,rgb,cam,z)for z in [1.085,1.10,1.11,1.12,1.135]])
        if not data:continue
        print(folder,'column',col.round(3),'med',np.median(data,axis=0).round(3).tolist(),'std',np.std(data,axis=0)[:,0].round(3))
