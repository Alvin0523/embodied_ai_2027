"""Compare the first 60 commands before the first observed early close in the continued fits."""
from progress_watch import O,atomic
from pathlib import Path
import numpy as np, csv,json
def steps(x):
    assert x.shape[-2:]==(60,20)
    return np.linalg.norm(np.diff(x[...,7:10],axis=-2),axis=-1)*1000.
boundary=np.arange(1,60)%4==0
def summarize(a):
    h=steps(a)
    return dict(replan_median_mm=float(np.median(h[...,boundary])),within_median_mm=float(np.median(h[...,~boundary])),replan_max_mm=float(h[...,boundary].max()))
def main():
    rows=[]
    for e in csv.DictReader(open('out/anchor-check/manifest.csv')):
        if e['split']!='train':continue
        with np.load(Path('out/joint-pilot/frames')/('%03d.npz'%int(e['episode']))) as d:
            ix=d['ix'];y=d['y']
            j=np.searchsorted(ix,np.arange(5)*12)
            assert np.array_equal(ix[j],np.arange(5)*12) and np.array_equal(y[j[:-1],12:],y[j[1:],:4])
            rows.append(y[j,:12].reshape(60,20))
    assert len(rows)==802
    x=np.stack(rows)
    out=dict(description='First 60 commands, right wrist position targets in the base frame. Boundaries are indices 4, 8, ..., 56. All recordings use the same indices. These are target changes, not measured motion.',training=len(x),demo=summarize(x),demo_p99_mm=float(np.percentile(steps(x)[:,boundary],99)),continued=[],earlier=[])
    for root,pattern,name in [('transfer','screen-[0-3]-*/trace.npz','continued'),('joint-drive','repeat-*/trace.npz','earlier')]:
        for p in sorted(Path('out',root,'results').glob(pattern)):
            v=np.load(p)['cmd'][:60]
            out[name].append(dict(run=p.parent.name,**summarize(v)))
        assert len(out[name])==4
    out['left_p99_mm']=float(np.percentile(np.linalg.norm(np.diff(x[:,:,:3],axis=1),axis=2)[:,boundary]*1000.,99))
    atomic(Path('out/approach-study/jumps.json'),json.dumps(out,indent=2))
    atomic(O/'GalBot-wrist-jumps.json',json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
