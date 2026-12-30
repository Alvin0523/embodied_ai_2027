"""Check native single-demo predictions against recorded actions, then run a learned preview."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch,av
from cache_views import frame
from geometry import metrics,fk,quat
from eval_galbot import load,predict,ck
from benchmark import run

class Native:
    def __init__(self):
        self.model=load('cuda')
    def predict(self,obs):
        return predict(self.model,obs)

def audit(policy,path):
    df=pd.read_parquet(next((path/'data').rglob('*.parquet')))
    actions=np.stack(df.action)
    g,r=(np.where(np.diff(actions[:,15]<0))[0]+1)[:2]
    windows=sorted(set([*range(0,200,10),*range(200,int(r)+40,20),int(g)-8,int(g),int(r)-8,int(r)]))
    cams={c.name.split('.')[-1]:av.open(str(next(c.rglob('*.mp4')))) for c in sorted((path/'videos').iterdir())}
    ys=[];preds=[];raw=[]
    try:
        for t in windows:
            obs={k:(frame(v,t)[0].permute(1,2,0)*255).round().byte().numpy() for k,v in cams.items()}
            obs['joint_pos']=df.iloc[t]['observation.state']
            raw.append(obs['joint_pos'])
            preds.append(policy.predict(obs))
            ys.append(actions[t:t+16])
    finally:
        for v in cams.values():v.close()
    pred=torch.tensor(np.stack(preds)).float()
    y=torch.tensor(np.stack(ys)).float()
    wrist=fk(torch.tensor(np.stack(raw)))
    hold=torch.zeros_like(y)
    hold[...,:14]=torch.cat([wrist[...,:3,3],quat(wrist[...,:3,:3])],-1).flatten(-2)
    hold[...,14:16]=1
    return dict(frames=windows,closing_frame=int(g),release_frame=int(r),native=metrics(pred,y),hold=metrics(hold,y))

if __name__=='__main__':
    dest=Path(sys.argv[1])
    model=Native()
    print('Native check',ck)
    out={}
    for ep in [1,0]:
        root=Path('pilot/data',Path('pilot/selection').read_text().splitlines()[ep])
        out[str(ep)]=audit(model,root)
        (dest/'opening-errors.json').write_text(json.dumps(out,indent=2))
        print(ep,out[str(ep)]['native'])
    v=out['1']
    if v['native']['mean_mm']<v['hold']['mean_mm'] and v['native']['moving_xy']<v['hold']['moving_xy']:
        torch.manual_seed(42)
        run(model,dest/'native-preview',8,2250,rate=50)
    else:
        print('Offline wrist and base errors did not both improve over holding. Skipping native preview.')
