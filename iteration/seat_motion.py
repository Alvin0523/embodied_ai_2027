"""Clip-level diagnostic. Test scene and all its repeats excluded from training."""
from seat_views import ROOT,read,atomic,O,cv2,np,stamp,json,Path,S,st
def features(r):
    k=r['key']
    c,i=k.split('-')
    p=next((S/st(int(c[1:]))).glob(i+'-*/summary.json'))
    rim=np.load(p.parent/'rim.npy')[-3:]
    rel=rim[:,3:5]-rim[:,1:3]
    with np.load(ROOT/(k+'.npz')) as a:
        z=a['crop'][np.isin(a['tick'],[0,40,60,80,100])]
        gp=a['grip'][a['tick']==0][0]
        assert (a['grip'][np.isin(a['tick'],[40,60,80,100])]<.45).all()
    gray=[cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(7,7),1.4).astype('f') for im in z]
    yy,xx=np.ogrid[-112:112,-112:112]
    radius=np.hypot(yy,xx)
    f=[]
    for a,b in zip(gray,gray[1:]):
        d=cv2.absdiff(a,b)
        for region in [radius<42,(radius>=42)&(radius<80),(radius<80)&(xx<0)]:
            f.extend([d[region].mean(),np.mean(d[region]>18)])
    prior=[*rel[-1],np.linalg.norm(rel[-1]),rim[-1,5],*rim[-1,9:12],rim[-1,15],rim[-1,17],*np.ptp(rel,axis=0),gp]
    return f+prior
def screen(x,y,groups,seed):
    out=np.zeros(len(y))
    for grp in sorted(set(groups)):
        test=groups==grp
        cv2.setRNGSeed(seed)
        rf=cv2.ml.RTrees_create()
        rf.setMaxDepth(5);rf.setMinSampleCount(2)
        rf.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER,256,0.))
        rf.train(x[~test],cv2.ml.ROW_SAMPLE,y[~test])
        v=rf.getVotes(x[test],0)
        assert v[0].tolist()==[0,1]
        out[test]=v[1:,1]/256.
    return out
def main():
    rows=[d for d in read(ROOT/'index.json') if d['ready']]
    x=np.array([features(r) for r in rows],dtype='f')
    assert np.isfinite(x).all()
    y=np.array([r['valid'] for r in rows],dtype='int32')
    groups=np.array([r['seed'] for r in rows])
    out={};results={}
    for name,v in [('motion',x[:,:24]),('release geometry',x[:,24:]),('motion + geometry',x)]:
        for seed in [411,412]:
            proba=screen(v,y,groups,seed)
            key=f'{name} {seed}';out[key]=proba
    for k,p in out.items():
        for th in [.5,.8]:
            v=p>=th
            key=f'{k} at {th}'
            results[key]=[int(y[v].sum()),int(v.sum()-y[v].sum())];print(key,results[key])
        for r,a in zip(rows,p):r[k]=float(a)
    atomic(O/'GalBot-seat-motion.json',json.dumps(dict(rows=rows,results=results),indent=2))
if __name__=='__main__':main()
