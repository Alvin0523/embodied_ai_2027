"""Fit a first-wall risk estimate on 34 completed development attempts only."""
from pathlib import Path
import json,numpy as np
from feedback_depth_prospective import fit
D=Path('out/recheck/field')
def main():
    base=json.loads((D/'depth-review-34.json').read_text())
    assert len(set(base['rows']))==34
    rows=[json.loads((D/'depth-wall-v1'/(k+'.json')).read_text())for k in sorted(base['rows'])]
    assert all(r['model']==base['model'] and np.diff(r['ticks']).tolist()==[16]*3 for r in rows)
    x=np.array([[p['depth'] for p in r['samples']]for r in rows])
    features=np.c_[x.mean(1),x[:,-1]-x[:,0]]
    y=np.array([r['label']for r in rows])
    mu,std,w,b=fit(features,y)
    report=dict(kind='development',trained=len(rows),model=base['model'],mu=mu.tolist(),std=std.tolist(),w=w.tolist(),b=float(b))
    path=D/'near-risk-34.json'
    if path.exists():assert json.loads(path.read_text())==report
    else:path.write_text(json.dumps(report,indent=2))
    print('trained',len(rows),'positive',int(y.sum()),'channel count',len(mu))
if __name__=='__main__':main()
