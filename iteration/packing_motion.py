"""Small CPU regressors for a gentler approach. Predict wrist displacement to demonstration release.
Offline screen only. No score, scene seed, future observation or time-to-go feature.
"""
from pathlib import Path
import torch, numpy as np,json
from torch import nn
from confirm_watch import O,stamp,atomic
from packing_replay import ROOT
torch.set_num_threads(2)
def inputs(d,i,mode):
    arm=d['arm'][i];prev=d['prev'][i]
    features=[arm[:,3:6],arm[:,12:18],(prev-arm)[:,3:6],(prev-arm)[:,12:18],(arm[:,3:6]-d['arm'][i-1,3:6])*(4./(d['ix'][i]-d['ix'][i-1]))[:,None]]
    if mode=='camera':
        im=d['im'][i].float()
        details=nn.functional.avg_pool2d(im,(6,8)).flatten(1)/255.
        features.extend([details,d['vis'][i]])
    return torch.cat(features,1)
def met(v,ref):
    err=(v-ref)*1000
    return [round(float(x),2) for x in [err.norm(dim=1).median(),err.norm(dim=1).quantile(.90),err[:,:2].norm(dim=1).median(),err[:,2].abs().median()]]
def main():
    d=torch.load('out/carry/data.pt',map_location='cpu',weights_only=True,mmap=True)
    i=torch.where(torch.isin(d['remaining'],torch.tensor([8,12,16,20])))[0]
    i=i[(d['episode'][i-1]==d['episode'][i]) & (d['ix'][i]>d['ix'][i-1])]
    tr=~d['dev'][i];te=~tr
    assert not set(d['episode'][i[tr]].tolist())&set(d['episode'][i[te]].tolist())
    y=d['goal'][i,6:9].float()
    assert torch.isfinite(y).all()
    ntr=len(d['episode'][i[tr]].unique());nte=len(d['episode'][i[te]].unique())
    print(stamp(),ntr,nte,len(i),flush=True)
    assert ntr>780 and nte>=45
    # A matched short extrapolation of the previous observed command velocity.
    prev=(d['prev'][i,3:6]-d['prev'][i-1,3:6])*(4./(d['ix'][i]-d['ix'][i-1]))[:,None]
    metrics={'Hold position':met(torch.zeros_like(y[te]),y[te]),'Constant velocity for 0.28 s':met(3.5*prev[te],y[te]),'Mean displacement':met(y[tr].mean(0),y[te])}
    for mode in ('kinematics','camera'):
        x=inputs(d,i,mode).float()
        mx=x[tr].mean(0);sx=x[tr].std(0).clamp_min(1e-5)
        x=((x-mx)/sx).clamp(-5,5);sy=y[tr].std(0).clamp_min(1e-5);my=y[tr].mean(0)
        yt=(y-my)/sy
        for seed in [411,412]:
            torch.manual_seed(seed)
            m=nn.Sequential(nn.Linear(x.size(1),96),nn.SiLU(),nn.Dropout(.14),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,3))
            opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.02)
            a=torch.where(tr)[0]
            for epoch in range(30):
                for ids in a[torch.randperm(len(a))].split(128):
                    loss=nn.functional.smooth_l1_loss(m(x[ids]),yt[ids],beta=.4)
                    opt.zero_grad();loss.backward();opt.step()
            m.eval()
            with torch.inference_mode():yp=sy*m(x[te])+my
            metrics[f'{mode} {seed}']=met(yp,y[te])
            print(mode,seed,metrics[f'{mode} {seed}'],flush=True)
            torch.save(dict(state=m.state_dict(),mx=mx,sx=sx,my=my,sy=sy,mode=mode),ROOT/f'motion-{mode}-{seed}.pt')
    obj=dict(train=ntr,dev=nte,obs=len(i),heldout=int(te.sum()),results=metrics)
    atomic(O/'GalBot-motion-release.json',json.dumps(obj,indent=2))
    lines=['# Wrist motion immediately before release','',stamp()+f' · {ntr} training demonstrations and {nte} held-out demonstrations · {int(te.sum())} validation observations','',
        'Predict the remaining right wrist movement to the demonstration release using observations from 0.16 to 0.40 seconds before that release. The network gets no countdown. The camera variant adds the three camera images and the existing GR00T features. The two fits share the same held-out episodes. Errors are millimeters, lower is better. These are offline predictions, not simulated placements.','',
        '| Predictor | Median 3D | 90th percentile 3D | Median XY | Median height |','|---|---|---|---|---|']
    for k,v in metrics.items():lines.append('| '+' | '.join(map(str,[k,*v]))+' |')
    atomic(O/'GalBot-motion-release.md','\n'.join(lines)+'\n')
if __name__=='__main__':main()
