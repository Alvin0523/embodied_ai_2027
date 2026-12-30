"""Offline verifier comparison on common releases. Never a policy input."""
from seat_views import ROOT,read,atomic,O,cv2,np,stamp,json,Path
def features(img):
    g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype('f')
    e=np.abs(g-cv2.GaussianBlur(g,(11,11),3))
    return cv2.resize(np.dstack((g,e)),(12,12),interpolation=cv2.INTER_AREA).ravel()
def forest(x,y,groups,seed):
    prob=np.zeros((len(x),2))
    for g in sorted(set(groups)):
        test=groups==g
        cv2.setRNGSeed(seed)
        forest=cv2.ml.RTrees_create()
        forest.setMaxDepth(6);forest.setMinSampleCount(2)
        forest.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER,256,0.))
        flatten=lambda a:a.reshape(-1,a.shape[-1])
        forest.train(flatten(x[~test]),cv2.ml.ROW_SAMPLE,np.repeat(y[~test],2))
        v=forest.getVotes(flatten(x[test]),0)
        assert v[0].tolist()==[0,1]
        prob[test]=(v[1:,1]/256.).reshape(-1,2)
    return prob
def maskcheck(m):
    y,x=np.nonzero(m)
    if not len(y):return False
    return bool(.1<=m.mean()<=.45 and np.hypot(x.mean()-112,y.mean()-112)<=42 and min(x.min(),y.min(),223-x.max(),223-y.max())>=2)
def main():
    rows=[d for d in read(ROOT/'index.json') if d['ready']]
    x=[];g=[];masks=[];display=[]
    for r in rows:
        k=r['key']
        with np.load(ROOT/(k+'.npz')) as a:
            pair=np.isin(a['tick'],[80,100])
            assert pair.sum()==2
            x.append([np.concatenate((features(c),features(w))) for c,w in zip(a['crop'][pair],a['wrist'][pair])])
            g.append(bool((a['grip'][pair]<=.45).all()))
            crop=a['crop'][pair][-1]
        with np.load(ROOT/(k+'-sam.npz')) as b:
            masks.append([maskcheck(m) for m in b['masks']])
            views=[crop]
            for m in b['masks']:
                v=crop.copy()
                contours,_=cv2.findContours(m.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(v,contours,-1,(245,113,4),2)
                views.append(v)
            if k in ('C53-4','C54-6','C54-10','C55-7'):
                title=np.full((33,672,3),27,np.uint8)
                cv2.putText(title,k+'    scene '+str(r['seed'])+('     confirmed' if r['valid'] else '     no credit'),(9,23),0,.65,(150,239,166) if r['valid'] else (125,170,255),1,cv2.LINE_AA)
                display.append(np.vstack([title,np.hstack(views)]))
    top=np.full((36,672,3),27,np.uint8)
    for j,label in enumerate(['Head crop','SAM wide','SAM tight']):
        cv2.putText(top,label,(j*224+9,24),0,.65,(255,255,255),1,cv2.LINE_AA)
    cv2.imwrite(str(O/'GalBot-seat-SAM.jpg'),np.vstack([top]+display))
    x=np.array(x);g=np.array(g);masks=np.array(masks)
    y=np.array([r['valid'] for r in rows],dtype='int32')
    groups=np.array([r['seed'] for r in rows])
    print('open',g.sum(),'of',len(g),'positives',y.sum(),'scenes',len(set(groups)))
    votes={'SAM wide':masks[:,0]&g,'SAM tight':masks[:,1]&g,'SAM both':masks.all(1)&g}
    for name,data in [('Head',x[:,:,:288]),('Head and wrist',x)]:
        for seed in [411,412]:
            prob=forest(data,y,groups,seed)
            for r,p in zip(rows,prob):r[name+str(seed)]=p.tolist()
            for th in [.5,.8]:
                votes[f'{name} {seed} at {th}']=(prob>=th).all(1)&g
    results={}
    for test,v in votes.items():
        a=int(y[v].sum());b=int(v.sum())-a
        print(test,a,b)
        results[test]=[a,b]
        for r,i in zip(rows,v):r.setdefault('approvals',{})[test]=bool(i)
    atomic(O/'GalBot-seat-tools.json',json.dumps(dict(rows=rows,results=results),indent=2))
if __name__=='__main__':main()
