"""Use public head RGB and robot joints for tabletop projection."""
from pathlib import Path
import numpy as np,json,cv2
from scipy.spatial.transform import Rotation as Rot
default,head=json.loads(Path('out/finish/head.json').read_text())
_,arms=json.loads(Path('iteration/kinematics.json').read_text())
def transform(q,chain):
    t=np.eye(4)
    for i,a,axis,b in chain:
        r=np.eye(4)
        r[:3,:3]=Rot.from_rotvec(np.array(axis)*(default[i]+q[i])).as_matrix()
        t=t@a@r@b
    return t
def camera(q):
    T=transform(q,head)
    c=np.eye(4); c[:3,3]=[.082781626,-.053015078,.031427263]
    c[:3,:3]=Rot.from_quat([-.094725615,.702703943,.094480690,.698790116]).as_matrix()
    return T@c
def pixels(c,xyz):
    p=(np.array(xyz)-c[:3,3])@c[:3,:3]
    return p[...,:2]/p[...,2:]*198.967+[320,240]
def plane(c,pixels,z):
    v=(np.array(pixels)-[320,240])/198.967
    r=np.concatenate([v,np.ones(v.shape[:-1]+(1,))],axis=-1)@c[:3,:3].T
    return (c[:3,3]+r*(z-c[2,3])/r[...,2:])[...,:2]
if __name__=='__main__':
    for name,t,center in [('a3-0',836,[412,440]),('a3-6',956,[401,394]),('C16',1136,[446,311])]:
        f=next(Path('out/finish/assisted').glob(name+'-*')) if name[0]=='a' else next(Path('out/approach-study/confirm/guardedC16').glob('0-*'))
        q=np.load(f/'robot.npz')['q'][t//4];c=camera(q);w=transform(q,arms[1])
        print(name,'head',c.round(3),'horizon',240-199*c[2,2]/c[2,1])
        print('wrist',w.round(3),'px wrist, fingers x -0.21m',pixels(c,[w[:3,3],w[:3,3]-.21*w[:3,0]]).round())
        print('tray xy at .72 .75 .8 .85',np.array([plane(c,center,h) for h in [.72,.75,.8,.85]]).round(3))
P=350.
def screen(x):
    return (np.array([.6,1.0])-np.array(x)[...,::-1])*P
def world(uv):
    return np.array([1.,.6])-np.array(uv)[...,::-1]/P
def rectify(im,c,H=.79):
    xy=np.array([[0,0],[0,-.6],[1,-.6],[1,0]])
    M=cv2.getPerspectiveTransform(pixels(c,np.c_[xy,np.full(4,H)]).astype('f'),screen(xy).astype('f'))
    return cv2.warpPerspective(im,M,(490,380))
def lines(im):
    a=im.astype('f')
    r,g,b=a.transpose(2,0,1)
    blue=(b>r+22)&(b>g+7)
    blue=cv2.morphologyEx(blue.astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    m=cv2.Canny(blue*255,50,150)
    seg=cv2.HoughLinesP(m,1,np.pi/360,20,minLineLength=37,maxLineGap=12)
    return [] if seg is None else seg[:,0]
def border(im):
    rgb=im.astype('f');cands=[]
    for x,y,x2,y2 in lines(im):
        if abs(x2-x)<35 or abs(y2-y)>.68*abs(x2-x):continue
        mid=(x+x2)*.5
        co=(y2-y)/(x2-x);height=y+(210-x)*co
        if not 58<height<334:continue
        xx=np.arange(min(x,x2),max(x,x2));yy=np.clip((y+co*(xx-x)).astype(int),9,len(im)-10)
        top=rgb[yy-6,xx];bot=rgb[yy+6,xx]
        ok=(top.mean(1)>142)&(bot[:,2]>bot[:,0]+18)
        if np.mean(ok)<.5:continue
        cands.append((float(ok.sum()),float(co),float(height)))
    if not cands:return None
    _,s,b=max(cands)
    u=np.array([1.,s]);u/=np.linalg.norm(u)
    return np.array([210.,b]),u,np.array([u[1],-u[0]])
def locate(im,rotated_hint=False):
    line=border(im)
    if line is None:return None
    origin,u,v=line
    # Coordinates run along the front edge and towards the back of the table.
    xy=origin+np.arange(-140,231)[None,:,None]*u+np.arange(130)[:,None,None]*v
    rect=cv2.remap(im,xy.astype('f'),None,cv2.INTER_LINEAR)
    r,g,b=rect.astype('f').transpose(2,0,1)
    m=((g>r+11)&(g>=b-7)&(g>140)&(r>115)).astype('uint8')
    n,_,stats,centers=cv2.connectedComponentsWithStats(m)
    opts=[(area,x-140,y) for (i,j,w,h,area),(x,y) in zip(stats[1:],centers[1:]) if 7<w<34 and 15<h<50 and 130<area<850 and 8<y<70]
    # Only the post-release experiment accepts a horizontally oriented sponge.
    # Require the same short and long dimensions after a 90-degree turn.
    if rotated_hint and not opts:
        opts=[(area,x-140,y) for (i,j,w,h,area),(x,y) in zip(stats[1:],centers[1:])
              if 7<h<34 and 15<w<50 and 130<area<850 and 8<y<70]
    hint=max(opts)[1]+49 if opts else None
    gray=rect.mean(2).astype('f')
    # Look for the shadow of the near-left inside wall over many rows.
    response=np.zeros(gray.shape[1])
    for k in (4,7,10):
        a=np.minimum(np.roll(gray,k,axis=1),np.roll(gray,-k,axis=1))-gray
        response+=np.clip(a[13:102],0,10).mean(0)/3
    idx=np.arange(len(response))-140
    select=(idx>-125)&(idx<145)
    if hint is not None:select&=(np.abs(idx-hint)<29)
    else:select&=(idx>-10)&(idx<130)
    if not np.any(select):return None
    best=int(np.argmax(np.where(select,response,0)))
    left=idx[best]
    if response[best]<1.6:return None
    edge=origin+u*left
    center=edge+u*52+v*62
    return world(center),float(np.arctan2(u[1],u[0])),float(response[best]),hint,left
