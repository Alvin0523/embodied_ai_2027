"""Frozen camera-only detector check. Events are read after inference, solely for scoring."""
from holdout_lid import D,BASE,views,atomic,O,cv2,np,json
from concurrent.futures import ThreadPoolExecutor
def review(f):
    r=json.loads(f.read_text())
    z=dict(stage=r['stage'],k=r['k'],old=r['permit'],new=None,stable=r['scores'].get('1b_lid_stable_open'),early=False)
    if r['transfer'] is None:return dict(z,reason='no opening transition')
    old=np.load(f.parent/'guard.npy')[:,1]
    h=np.load(f.parent/'lid-motion.npy')
    a=views(f)
    stop=min(len(a),len(h),len(old))
    if r.get('permit') is not None:stop=min(stop,r['permit']//4+1)
    if stop<36:return dict(z,reason='short')
    s=np.maximum((a[:stop]@bank.T).max(1),old[:stop])
    w=np.lib.stride_tricks.sliding_window_view(s,36)
    valid=(h[35:stop,1]>=16)&(h[35:stop,2]==0)&(np.arange(35,stop)*4>=r['transfer'])
    idx=np.flatnonzero(valid&(w.min(1)>.74)&(w.mean(1)>.81))
    if len(idx):
        z['new']=(int(idx[0])+35)*4
        z['early']=z['stable'] is None or z['new']/50<z['stable']
    z['reason']='accepted' if len(idx) else 'motion' if not valid.any() else 'similarity'
    z['quiet']=int(valid.sum())
    if z['stable'] and z['old'] is None:
        t=z['new'] or min(r['steps']-8,int(z['stable']*50)+205)
        cap=cv2.VideoCapture(str(next(f.parent.rglob('first_person_camera_rgb.mp4'))))
        cap.set(1,t);ok,b=cap.read();cap.release()
        if ok:
            pic=cv2.resize(b,(270,202))
            cv2.putText(pic,z['stage'][-3:]+'-'+str(z['k'])+' '+z['reason'],(4,19),0,.48,(15,125,255),2)
            pics.append(pic)
    return z
if __name__=='__main__':
    import sys,collections
    cv2.setNumThreads(1);pics=[]
    bank=np.load(D/'prototypes.npy')
    cases=[f for n in range(14,21) for f in sorted((BASE/f'guardedC{n:02d}').glob('*/summary.json'))]
    assert len(cases)==56
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(review,cases))
    misses=[v for v in rows if v['old'] is None and v['stable']]
    print(len(rows),'misses',len(misses),collections.Counter(v['reason'] for v in misses),'early',sum(v['early'] for v in rows))
    atomic(O/'GalBot-lid-audit-C14-20.json',json.dumps(rows,indent=2))
    if pics:
        while len(pics)%4:pics.append(np.zeros_like(pics[0]))
        cv2.imwrite(sys.argv[1]+'/lid-review.jpg',np.vstack([np.hstack(pics[i:i+4]) for i in range(0,len(pics),4)]))
