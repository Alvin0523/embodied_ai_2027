"""Offline, imperfect image labels. Never use pose, phase, score or future action to detect a target."""
from landing_frames import cv2,np,L,Path,os,sys
def panel(x):
    # The dark front window usually has a large, near-horizontal upper edge.
    cs,_=cv2.findContours((x[30:107]<76).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    best=0.;v=[0.]*6
    for c in cs:
        a=cv2.contourArea(c);u,y,w,h=cv2.boundingRect(c)
        if w<15 or h<5 or h>39 or w<1.35*h or w>94 or a<.54*w*h:continue
        q=cv2.approxPolyDP(cv2.convexHull(c),max(1.4,.04*w),True).reshape(-1,2)
        if len(q)<4:continue
        l=q[np.argmin(q[:,0]+q[:,1])];r=q[np.argmax(q[:,0]-q[:,1])]
        if r[0]-l[0]<.5*w:continue
        if a>best:
            best=a
            v=[(u+.5*w)/160,(y+30+.5*h)/120,w/160,h/120,(r[1]-l[1])/w,1.]
    return v
def handle(x):
    # Find dark bars surrounded by a bright lid and check for short supports at both ends.
    u=x[:91]
    contrast=cv2.morphologyEx(u,cv2.MORPH_BLACKHAT,np.ones((9,3),np.uint8))
    mask=((contrast>8)&(u>100)&(u<232)).astype('uint8')
    cs,_=cv2.findContours(cv2.dilate(mask,np.ones((2,3),np.uint8)),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    best=0.;v=[0.]*4
    for c in cs:
        a,b,w,h=cv2.boundingRect(c)
        if not 22<=w<=100 or not 3<=h<=46 or a<2 or a+w>=158 or b<4 or b+h>=90:continue
        xx=np.arange(a+2,a+w-2)
        roi=mask[b:b+h,xx]
        ok=roi.any(0)
        if ok.mean()<.77:continue
        xx=xx[ok];yy=roi[:,ok].argmax(0)+b
        slope=(np.median(yy[-6:])-np.median(yy[:6]))/(w-10)
        if abs(slope)>.65:continue
        offset=np.median(yy-slope*xx);res=np.abs(yy-(offset+slope*xx))
        if (res<2.4).mean()<.8:continue
        x0=a+2;x1=a+w-3
        y0=int(round(slope*x0+offset));y1=int(round(slope*x1+offset))
        if min(y0,y1)<3 or max(y0,y1)+7>=91:continue
        supports=[mask[y+3:min(91,y+max(8,w//4)),x-3:x+4].any(1).mean() for x,y in ((x0,y0),(x1,y1))]
        if min(supports)<.25:continue
        val=sum(supports)*ok.mean()*(res<2.4).mean()
        if val>best:
            best=val;v=[(x0+x1)/320,(y0+y1+2)/240,slope,1.]
    return v
def labels(x):return panel(x[0])+handle(x[1])+handle(x[2])
def one(f):
    dst=L/'marks'/f.name
    if dst.exists():return
    with np.load(f) as z:
        y=np.array([labels(x) for x in z['images']],np.float32)
        tmp=dst.with_suffix('.tmp.npz');np.savez(tmp,marks=y,ix=z['ix']);tmp.replace(dst)
if __name__=='__main__':
    cv2.setNumThreads(1)
    fs=sorted((L/'cache').glob('[0-9][0-9][0-9].npz'))
    assert len(fs)==851
    for i,f in enumerate(fs[int(sys.argv[1])::8]):
        one(f)
        if i%20==0:print(i,f,flush=True)
