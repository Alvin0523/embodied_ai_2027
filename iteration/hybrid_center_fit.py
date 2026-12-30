"""Fit a conditional right tip center from public EEF observations at TRAIN contact.

Only the human measured tip position and first wrist-axis direction enter
the fit. Event annotations identify first sustained old-part pickup.
"""
from pathlib import Path
import json,hashlib
import numpy as np

D=Path('out/recheck/claude-evidence')
SOURCE=Path('out/recheck/generalist-render/intent/events.json')
INDEX=Path('out/recheck/generalist-render/targets-v1/index.json')
OUT=D/'center-fit.json'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def rows():
    training=json.loads(INDEX.read_text())['records']
    ids={r['episode']for r in training if r['split']=='train'}
    assert len(ids)==216
    rows=json.loads(SOURCE.read_text())['records']
    assert len(rows)==216 and ids=={v['episode']for v in rows}
    labels=[]
    for r in rows:
        pick=r['events'][r['pick'][0]]
        assert pick['object']==0
        if pick['hand']!=1:continue
        axis=np.array(pick['axis'])
        tip=np.asarray(pick['wrist'])-.21*axis
        np.testing.assert_allclose(tip,pick['tip'],atol=1e-6)
        labels.append([r['episode'],*axis,*tip])
    z=np.asarray(labels)
    assert len(z)==215 and np.isfinite(z).all()
    return z

def estimate(x,y):
    # Median-centered ridge with 2 cm pseudo-Huber reweighting. The axial
    # approach changes which edge of the part a grasp can support.
    coef=np.linalg.lstsq(x,y,rcond=None)[0]
    for _ in range(8):
        err=np.linalg.norm(y-x@coef,axis=1)/.020
        w=1/np.sqrt(1+err**2)
        coef=np.linalg.solve(x.T@(w[:,None]*x)+np.diag([0.,.5,.5,.5]),x.T@(w[:,None]*y))
    return coef

def main():
    z=rows()
    x=np.c_[np.ones(len(z)),z[:,1:4]]
    y=z[:,4:]
    f=z[:,0].astype(int)%5
    pred=np.zeros_like(y)
    constant=np.zeros_like(y)
    for k in range(5):
        test=f==k
        pred[test]=x[test]@estimate(x[~test],y[~test])
        constant[test]=np.median(y[~test],axis=0)
    def stats(p):
        d=1000*np.linalg.norm((y-p)[:,:2],axis=1)
        return dict(p50=float(np.median(d)),p90=float(np.percentile(d,90)),p99=float(np.percentile(d,99)),
                    max=float(d.max()),outside_60=int((d>.060*1000).sum()))
    summary=dict(fold='episode_id mod 5',units='mm xy',orientation=stats(pred),fixed=stats(constant))
    data=dict(source=sha(SOURCE),index=sha(INDEX),episodes=z[:,0].astype(int).tolist(),
             summary=summary,center=np.median(y,axis=0).tolist(),coef=estimate(x,y).tolist())
    OUT.write_text(json.dumps(data,indent=2)+'\n')
    print(summary,sha(OUT))

if __name__=='__main__':main()
