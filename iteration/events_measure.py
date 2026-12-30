"""Paired teacher-forced evaluation; compare 49 episodes, not overlapping frames as independent trials."""
from carry_model import *
from carry_events import settings
from progress_watch import O,atomic
import numpy as np
@torch.inference_mode()
def predict(d,pair):
    x=torch.cat([d[a] for a in ('vis','arm','prev','body')],1)
    preds=[];scores=[]
    for k in (2*pair,2*pair+1):
        z=torch.load(R/'events'/f'{k}.pt',map_location='cpu',weights_only=True)
        assert z['info']['config']==settings(k)
        model=Carry().eval();model.load_state_dict(z['net'])
        u=((x-z['mx'])/z['sx']).clamp(-5,5)
        y=torch.cat([model(d['im'][j].float()/127.5-1,u[j])[0] for j in torch.arange(len(x)).split(128)])
        a=y[:,:,:21]*z['sy']+z['my']
        a[:,:,:18]+=d['prev'][:,None]
        preds.append(a);scores.append(y[:,:,22])
    pred=torch.stack(preds).mean(0)
    q=torch.stack(scores).mean(0).sigmoid()
    assert torch.isfinite(pred).all() and torch.isfinite(q).all()
    a=d['target'].reshape(-1,4,4,23).mean(2)
    # Use the first four commanded steps per frame, as in the deployed policy.
    signed=(pred[:,0,5]-a[:,0,5])*1000
    distances=(pred[:,0,3:6]-a[:,0,3:6]).norm(dim=-1)*1000
    per=[]
    for ep in d['episode'].unique():
        m=d['episode']==ep;r=d['remaining']
        near=m&(r>=4)&(r<=80)
        assert near.any()
        per.append(dict(episode=int(ep),late_mm=float(distances[near].mean()),height_bias_mm=float(signed[near].mean()),height_mae_mm=float(signed[near].abs().mean()),early=bool((q[m&(r>12),0]>.5).any()),near_vote=bool((q[m&(r.abs()<=12),0]>.5).any())))
    assert len(per)==49
    return per
if __name__=='__main__':
    d=torch.load(R/'data.pt',map_location='cpu',weights_only=True)
    d={k:v[d['dev']] for k,v in d.items()}
    results=[predict(d,i) for i in range(4)]
    summary=[]
    for i,rows in enumerate(results):
        diffs=np.array([r['late_mm']-q['late_mm'] for r,q in zip(rows,results[0])])
        lo,hi=np.percentile(np.random.default_rng(917).choice(diffs,(10000,len(rows))).mean(1),[2.5,97.5])
        summary.append(dict(pair=i,late_mm=np.mean([r['late_mm'] for r in rows]),height_mae=np.mean([r['height_mae_mm'] for r in rows]),height_bias=np.mean([r['height_bias_mm'] for r in rows]),episodes_better=int((diffs<0).sum()),early=sum(r['early'] for r in rows),near=sum(r['near_vote'] for r in rows),interval=[lo,hi]))
    result=dict(summary=summary,episodes=results,note='Demo observations only. First 4 predicted commands averaged for frames 4 to 80 steps before the release command. Paired 95% episode bootstrap of mean error difference vs pair 0. One release vote differs from the two needed live.')
    atomic(O/'GalBot-release-study.json',json.dumps(result,indent=2));print(summary)
