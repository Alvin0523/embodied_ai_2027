"""Test the locked 34-press fit on later observations. No SHAs or scores enter the client."""
from pathlib import Path
import json
import numpy as np
D=Path('out/recheck/field')

def fit(x,y):
    count=np.bincount(y,minlength=2)
    assert np.min(count)>0
    v=.5/count[y]
    mu=x.mean(0);std=np.maximum(x.std(0),1.e-5)
    z=np.clip((x-mu)/std,-3.,3.)
    b=np.average(y,weights=v)
    w=np.linalg.solve(z.T@(z*v[:,None])+np.eye(z.shape[1]),z.T@(v*(y-b)))
    return mu,std,w,b

def evaluate(x,model):
    mu,std,w,b=model
    return b+np.clip((x-mu)/std,-3.,3.)@w

def main():
    base=json.loads((D/'depth-review-34.json').read_text())
    names=set(base['rows'])
    records=[json.loads(k.read_text())for k in sorted((D/'depth-wall-v1').glob('*.json'))]
    assert all(row['model']==base['model']for row in records)
    train=np.array([r['job']in names for r in records])
    assert train.sum()==len(names)==34
    ids=np.array([r['start']for r in records])
    y=np.array([r['label']for r in records],int)
    new=~np.isin(ids,np.unique(ids[train]))
    print('additional presses',int((~train).sum()),'unseen-start presses',int(new.sum()),'success',int(y[~train].sum()))
    def features(keys):
        v=np.array([[sum([s[k]for k in keys],[]) for s in r['samples']] for r in records])
        return np.c_[v.mean(1),v[:,-1]-v[:,0]]
    details={}
    for keys in [('pose',),('rgb',),('depth',),('pose','rgb'),('pose','rgb','depth')]:
        x=features(keys)
        theta=fit(x[train],y[train])
        p=evaluate(x,theta)
        hold=~train
        error=(p>.5)!=y
        key='+'.join(keys)
        n=int((hold&~error).sum());m=int((new&~error).sum())
        missed=int((hold&error&(y==0)).sum());false=int((hold&error&(y==1)).sum())
        details[key]=dict(correct=n,on_unseen=m,false_permission=missed,false_correction=false)
        print(key,n,m,'missed bad',missed,'unnecessary retry',false)
    output=D/f'depth-prospective-{int((~train).sum())}.json'
    output.write_text(json.dumps(dict(accuracy=details,development=list(sorted(names)),
                 test=[r['job']for r in records if r['job']not in names],
                 unseen_starts=np.unique(ids[new]).tolist()),indent=2))
if __name__=='__main__':main()
