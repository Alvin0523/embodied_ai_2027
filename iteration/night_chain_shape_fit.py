"""Expert-only bright metal outline classifier. Offline study, no control connection."""
from night_chain_shape_data import ROOT,save,read,cv2,np
import hashlib
C=72
T=np.linspace(0,2*np.pi,96,endpoint=False,dtype='f')
RAD=np.arange(66,dtype='f')
GRID=C+RAD[:,None,None]*np.stack((np.cos(T),np.sin(T)),axis=1)
def contour(im):
    # Thin enclosed handles leave a rectangular boundary even on bright metal.
    candidates=[]
    for k in (3.,9.):
        g=(im.astype('f')-cv2.GaussianBlur(im,(21,21),4))
        mask=(g<-k).astype('uint8')*255
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        shapes,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        for s in shapes:
            area=cv2.contourArea(s)
            if not 120<=area<=2100:continue
            (x,y),(a,b),_=cv2.minAreaRect(s)
            h,w=sorted([a,b]);d=np.hypot(x-C,y-C)
            if 7<h<39 and 22<w<74 and 1.25<w/h<4.5 and d<33:
                flat=area/(w*h)
                candidates.append((flat*np.exp(-d/23),flat,w,h,d))
    return np.r_[len(candidates),max(candidates,default=(0.,)*5)]

def features(im):
    a=im.astype('f')
    p=cv2.remap(a,GRID,None,cv2.INTER_LINEAR)
    # Radial/tangential gradients, normalized by local contrast, characterize
    # disc curvature independent of the camera's absolute light level.
    u=cv2.Sobel(a,-1,1,0,scale=.125)
    v=cv2.Sobel(a,-1,0,1,scale=.125)
    gx=cv2.remap(u,GRID,None,cv2.INTER_LINEAR)
    gy=cv2.remap(v,GRID,None,cv2.INTER_LINEAR)
    mag=np.hypot(gx,gy)
    align=((gx*np.cos(T)+gy*np.sin(T))/np.maximum(mag,2.))**2
    detail=np.abs(p-cv2.remap(cv2.GaussianBlur(a,(15,15),3),GRID,None,cv2.INTER_LINEAR))
    out=[contour(im)]
    for z in (align,detail,np.log1p(mag),np.log1p(np.maximum(220-p,0.))):
        bins=z.reshape(11,6,96)
        out.extend([np.mean(bins,axis=(1,2)),np.std(bins,axis=(1,2)),
                 np.quantile(bins,.90,axis=(1,2)),np.max(bins,axis=1).mean(1)])
    for sl in [slice(2,28),slice(28,42),slice(42,59)]:
        x=align[sl].max(0)
        out.append(np.r_[np.quantile(x,[.1,.5,.9]),np.mean(x>.7)])
    return np.concatenate(out).astype('f')

def train(x,y,seed):
    cv2.setRNGSeed(seed)
    m=cv2.ml.RTrees_create()
    m.setMaxDepth(9);m.setMinSampleCount(5)
    m.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER,240,0.))
    assert m.train(x,cv2.ml.ROW_SAMPLE,y.astype('i'))
    return m

def vote(m,x):
    a=m.getVotes(np.ascontiguousarray(x,dtype='f'),0)
    assert a[0].tolist()==[0,1]
    return a[1:,1]/a[1:].sum(1)

def fit():
    cv2.setNumThreads(1)
    d=[dict(np.load(ROOT/(k+'.npz'))) for k in ['expert','empty']]
    im,kind,ep,dev=(np.concatenate([r[k] for r in d]) for k in ['img','kind','ep','dev'])
    x=np.stack([features(a) for a in im])
    y=kind=='seated'
    # Held-back training episodes calibrate the acceptance threshold.
    cal=(ep%5==2)&(~dev)
    tr=~cal&~dev
    assert not set(ep[tr]) & (set(ep[cal])|set(ep[dev]))
    scores=[]
    for seed in [805,806]:
        m=train(x[tr],y[tr],seed)
        m.save(str(ROOT/f'ring-{seed}.xml'))
        scores.append(vote(m,x))
    score=np.min(scores,axis=0)
    threshold=float(max(.80,np.quantile(score[cal&~y],.99)))
    # Threshold never uses an archived sim outcome, score or scene seed.
    out=dict(threshold=threshold,features=x.shape[1],sets={})
    for name,m in [('fit',tr),('cal',cal),('development',dev)]:
        counts={}
        for k in ['start','rim','seated']:
            a=score[m&(kind==k)]
            counts[k]=dict(n=len(a),accepted=int(sum(a>threshold)),
                         quantiles=np.quantile(a,[.1,.5,.9]).round(3).tolist())
        print(name,counts,flush=True)
        out['sets'][name]=counts
    print('Threshold',threshold,flush=True)
    np.savez(ROOT/'train-scores.npz',ep=ep,kind=kind,dev=dev,cal=cal,score=score)
    save(ROOT/'training.json',out)
if __name__=='__main__':fit()
