"""Train two transition heads, then score causal calls against weak late targets.

Each head sees only sensor features and past commands from frontier_late_dense.
The event boundaries are labels, never input features. The choices of window
and task head are evaluation protocols, not predictions of task completion.
"""
import json
import numpy as np
import torch
from torch import nn

from frontier_late_cache import R, O, split_ids

torch.set_num_threads(1)
ROLES=('close','release')


def bounds(row,role):
    return ((row['v']+1,row['i']) if role==0 else (row['i']+1,row['j']))


def draw(rows):
    # Positives are current or up to three demonstration ticks before transition.
    # Sample both the entire prefix and nearby hard negatives from every episode.
    gen=torch.Generator().manual_seed(358)
    parts=[]
    for row in rows:
        for role in (0,1):
            start,event=bounds(row,role)
            ticks=torch.arange(start,event+1)
            idx=ticks-row['v']-1
            open_for_role=(row['prev'][idx]==bool(role))
            positive=idx[open_for_role & (event-ticks<4)]
            negative=idx[open_for_role & (event-ticks>=4)]
            if not len(positive) or not len(negative):
                continue
            def sample(candidates,n):
                return candidates[torch.randint(len(candidates),(n,),generator=gen)]
            chosen=torch.cat([sample(positive,16),sample(negative,32),sample(negative[-64:],32)])
            parts.append((row['x'][chosen],torch.full((len(chosen),),role),
                          (chosen>=event-row['v']-4).float()))
    return [torch.cat(p) for p in zip(*parts)]


def fit(train):
    x,roles,y=draw(train)
    mx=x.mean(0)
    sx=x.std(0).clamp_min(.002)
    x=((x-mx)/sx).clamp(-6,6)
    outputs=[]
    for seed in (411,412):
        torch.manual_seed(seed)
        model=nn.Sequential(nn.Linear(x.shape[1],96),nn.LayerNorm(96),nn.SiLU(),
                            nn.Linear(96,64),nn.SiLU(),nn.Linear(64,2))
        opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.003)
        for step in range(1500):
            if step in (950,1320):
                opt.param_groups[0]['lr']*=.3
            idx=torch.randint(len(x),(256,))
            z=model(x[idx])[torch.arange(len(idx)),roles[idx]]
            loss=nn.functional.binary_cross_entropy_with_logits(z,y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        outputs.append(model.eval())
    return outputs,mx,sx


@torch.inference_mode()
def predict(rows,models,mx,sx):
    for r in rows:
        x=((r['x']-mx)/sx).clamp(-6,6)
        r['p']=torch.stack([net(x).sigmoid() for net in models]).mean(0).numpy()
        assert np.isfinite(r['p']).all()


def scan(r,role,restart=False):
    """Simulate 80 ms between calls with a floor-only map onto recorded 30 Hz data."""
    start,end=bounds(r,role)
    prior=r['prev'].numpy()
    if role==0 and restart:
        last=np.flatnonzero(prior[:end-r['v']])
        if len(last):
            start=r['v']+int(last[-1])+2
    # Under teacher forcing, a decision after the demonstrated command can
    # exploit evidence of that command. Use observations through the event only.
    ticks=start+(np.arange(end-start+1)*12)//5
    ticks=ticks[ticks<=end]
    idx=ticks-r['v']-1
    eligible=prior[idx]==bool(role)
    return end-ticks[eligible], r['p'][idx[eligible],role]


def thresholds(calibration):
    # Precommit to the 95th percentile of held-back training prefix maxima,
    # rather than searching the development windows for operating thresholds.
    result=[]
    for role in (0,1):
        maxima=[]
        for r in calibration:
            lead,p=scan(r,role)
            maxima.append(p[lead>=4].max(initial=0.))
        result.append(float(np.quantile(maxima,.95,method='higher')))
    return result


def score(rows,cut,role,restart=False):
    details=[]
    for row in rows:
        lead,p=scan(row,role,restart)
        a=np.flatnonzero(p>cut[role])
        value=int(lead[a[0]]) if len(a) else None
        details.append(dict(episode=row['ep'],lead_frames=value))
    fired=[d['lead_frames'] for d in details if d['lead_frames'] is not None]
    return dict(n=len(rows),hit=sum(t<4 for t in fired),early=sum(t>=4 for t in fired),
                no_signal=len(rows)-len(fired),within_400ms=sum(t<=12 for t in fired),
                details=details)


def sparse(rows,cut):
    # Same 1124 examples as the original teacher-forced comparison.
    nodes={row['ep']:row for row in rows}
    data=[]
    for k in range(12):
        z=torch.load(R/f'tail/{k:02}.pt',weights_only=True,map_location='cpu')
        for j in torch.where(z['dev'])[0].tolist():
            e=int(z['ep'][j])
            r=nodes[e]
            t=int(z['idx'][j])-r['v']-1
            assert 0<=t<len(r['x'])
            prev=int(r['prev'][t])
            target=bool(r['block'][t])
            assert prev==int(z['x'][j,-1]<0) and target==bool(z['y'][j,:4,22].mean()<0)
            data.append((prev,target!=prev,r['p'][t,prev]>cut[prev]))
    out={}
    for i,k in enumerate(ROLES):
        above=[(target,pred) for j,target,pred in data if i==j]
        out[k]={'required':sum(t for t,p in above),'detected':sum(t and bool(p) for t,p in above),
                'holds':sum(not t for t,p in above),'spurious':sum(not t and bool(p) for t,p in above)}
    return out


def main():
    rows=torch.load(O/'grip-windows.pt',map_location='cpu',weights_only=True,mmap=True)
    dev=[r for r in rows if r['dev']]
    alltrain=[r for r in rows if not r['dev']]
    calibration=alltrain[::10]
    cal_ids={r['ep'] for r in calibration}
    train=[r for r in alltrain if r['ep'] not in cal_ids]
    assert {r['ep'] for r in dev}==set(split_ids()) and len(dev)==44
    assert len(train)==617 and len(calibration)==69 and len({r['ep'] for r in rows})==730
    models,mx,sx=fit(train)
    predict(calibration+dev,models,mx,sx)
    cut=thresholds(calibration)
    torch.save(dict(networks=[net.state_dict() for net in models],mx=mx,sx=sx,
                    thresholds=cut),O/'grip-head.pt')
    counts={}
    for name,threshold in [('default',[.5,.5]),('calibrated',cut)]:
        result=dict(threshold=threshold,first_block=sparse(dev,threshold),
                    close=score(dev,threshold,0),release=score(dev,threshold,1),
                    optimistic_close_after_last_reopen=score(dev,threshold,0,True))
        counts[name]=result
        print(name,threshold,result['first_block'])
        for k in ['close','release','optimistic_close_after_last_reopen']:
            print(k,{a:b for a,b in result[k].items() if a!='details'})
    info=dict(train=617,calibration=69,dev=44,observations=sum(len(r['x']) for r in rows),
              dev_prior_right_closures=sum(bool(r['prev'][:r['i']-r['v']].any()) for r in dev),
              scope='First signal at 80 ms cadence, teacher-forced 30 Hz streams. '
                    'Hit is zero to three frames before the weak event, inclusive. '
                    'Early includes all earlier requests. No signals after the target are counted. '
                    'Close starts after the first candidate sponge release. Release starts after the '
                    'demonstrated replacement close. Last reopening is a retrospective upper bound only. '
                    'No actual recovery, grasp or placement was attempted. Training resampling covers '
                    'arrival through event. The first-block benchmark also includes post-event negatives.',
              metrics=counts)
    (O/'grip-head.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
