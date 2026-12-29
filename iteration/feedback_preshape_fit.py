"""Fit with saved open-hand telemetry. Future results never enter the runtime model."""
from pathlib import Path
import sys,json
import numpy as np
from hybrid_sponge import intercept_window,CLOSING_ERROR,CENTER_MM


def collect(q):
    for k,v in q.items():
        a=np.array(v['rows'])
        frame=np.c_[a[:,:7],np.linalg.norm(a[:,7:9],axis=1),a[:,10]]
        for i in range(2,len(frame)):
            if a[i,9]:break
            x=intercept_window(frame[i-2:i+1])
            if x is None:continue
            yield k,v,x,1000*v['end']['gap'][1],i
            break

def fit(x,y):
    return np.linalg.solve(x.T@x+np.diag([.35]*(x.shape[1]-1)+[0.]),x.T@y)

def calibrate(q):
    items=list(collect(q))
    x=np.stack([a[2]for a in items])
    true=np.array([a[3]for a in items])
    scene=np.array([a[1]['scene']for a in items])
    early=np.array([int(a[0].split('/')[1])<=103210 for a in items])
    y=np.array([a[1]['all']for a in items])
    w=fit(x[early],true[early])
    pred=x@w
    for s in sorted(set(scene[early])):
        train=early&(scene!=s);test=early&(scene==s)
        pred[test]=x[test]@fit(x[train],true[train])
    print('Samples',len(items),'of',len(q))
    for tag,g in (('leave-one-start-out',early),('later',~early)):
        e=abs(pred[g]-true[g])
        print(tag,sum(g),'MAE and P90 mm',round(e.mean(),4),round(np.quantile(e,.90),4))
        print('Wiped all five by predicted offset',[(int((g&part).sum()),int((y&g&part).sum())) for part in
              (pred<-4,(-4<=pred)&(pred<0),pred>=0)])
    print('Coefficients',w.round(8).tolist())
    # Select a robust target from successful wipes within the central region.
    ok=early & y & (true>=-4.) & (true<0.)
    center=float(np.median(true[ok]))
    print('Pre-close center from',int(sum(ok)),'historical wipe completions',round(center,6))
    assert np.allclose(CLOSING_ERROR,w,rtol=0,atol=5e-6) and abs(center-CENTER_MM)<1e-5
    return w,items


if __name__=='__main__':
    calibrate(json.loads(Path(sys.argv[1]).read_text()))
