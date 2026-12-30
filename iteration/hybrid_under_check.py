"""CPU verification of the public under-bar proposal. No control commands."""
import json
import numpy as np
from pathlib import Path
from hybrid_under import UnderBar,pads,FILE
from hybrid_under_fit import CACHE,fit,read,D,sha

def cv():
    z=np.load(CACHE); data=z['values'];hand=z['hand'];ids=z['episode']
    checks=[]
    for fold in range(5):
        test=ids%5==fold
        m=fit(data[(~test)&(hand==1)])
        m.update(split='train',format=1)
        for e,h,a in zip(ids[test],hand[test],data[test]):
            ctrl=UnderBar(m)
            times=[]
            for j in range(0,len(a),4):
                r=ctrl._step(a[j,:3],a[j,3:6],abs(a[j,6]))
                if r['active']:times.append(j-100)
            checks.append(dict(episode=int(e),hand=int(h),fold=fold,triggers=times))
    assert len(set(d['episode']for d in checks))==216
    for h in [0,1]:
        rr=[x for x in checks if x['hand']==h]
        print('grouped expert',h,len(rr),sum(bool(x['triggers'])for x in rr),sum(len(x['triggers'])for x in rr))
    return checks
def dev(p):
    s=read(p/'summary.json')
    assert not s['assisted']
    a=np.load(p/'robot.npz'); count=min(len(a['q']),171);q,w,r=[a[k][:count] for k in ('q','p','r')]
    ctrl=UnderBar()
    v=pads(q,w,r,ctrl.robot); starts=[]
    for j in range(count):
        sample=ctrl.observe({'joint_pos':q[j],'eef_pos':w[j],'eef_quat':r[j]})
        if sample['measured'] is not None:assert np.max(np.abs(sample['measured']-v[0][j]))<1e-8
        if sample['active']:
            assert -.020<=sample['dz']<0 and sample['gap']>=.04 and sample['hand']==1
            starts.append(dict(t=j*4,**sample))
        else:assert sample['dz']==0
        if ctrl.finished:break
    first=s['events'].get('1a_lid_lifted_1cm');stable=s.get('stable')
    return dict(path=str(p),early=bool(stable and stable<17),lift=int(round(first*50))if first is not None else None,
            starts=starts,post=sum(first is not None and v['t']>=round(first*50)for v in starts))
def main():
    ctrl=UnderBar()
    assert not ctrl.observe({})['active'] and ctrl.finished
    rows=[dev(Path(x['path']))for x in read(D/'hybrid-open.json')]
    for j in [True,False]:
        v=[r for r in rows if r['early']==j]
        print('dev',j,len(v),'activated',sum(bool(x['starts'])for x in v),'post',sum(x['post']for x in v))
    for x in rows:
        if '/hybrid/'in x['path']or x['starts'] and x['early']:
            print(x['path'],x['early'],[(f['t'],round(f['gap']*1e3), round(f['dz']*1e3),round(f['confidence'],2))for f in x['starts']])
    (D/'under-check.json').write_text(json.dumps(dict(artifact=sha(FILE),train=cv(),dev=rows),indent=2))
if __name__=='__main__':main()
