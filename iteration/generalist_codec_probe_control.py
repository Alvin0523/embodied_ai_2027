"""Single-observation cohort controls for the frozen-token information audit.

These are independent diagnostic fits for each cohort, all cross-fitted by
episode on the matched zero-start training subset only. No time predictor.
"""
import torch,numpy as np
from generalist_codec_probe import ROOT,read,save,IX,TARGETS,normalized

def evaluate(d,reg=.1):
    assert len(d['y'])==131 and not d['dev'].any() and d['zero'].all()
    feature=['state_clean','head_mean','head_2x2','all_2x2','head_8x8_proj']
    kernels={k:d[k].double()@d[k].double().T for k in feature}
    order=torch.randperm(131,generator=torch.Generator().manual_seed(1729))
    y=d['y'].double()
    pred={k:torch.zeros_like(y) for k in ('mean',*feature,*['state_clean+'+k for k in feature[1:]])}
    for fold in range(5):
        te=torch.isin(torch.arange(len(y)),order[fold::5]);tr=~te
        base=y[tr].mean(0)
        pred['mean'][te]=base
        parts={k:normalized(v,tr,te) for k,v in kernels.items()}
        for key in feature[1:]:
            parts['state_clean+'+key]=tuple((a+b)*.5 for a,b in zip(parts['state_clean'],parts[key]))
        for name,(K,C) in parts.items():
            z=torch.linalg.solve(K+torch.eye(len(K),dtype=K.dtype)*reg,y[tr]-base)
            pred[name][te]=base+C@z
    return {k:{label:(yp[:,a:b]-y[:,a:b]).norm(dim=1).numpy()*scale for label,(a,b,scale) in TARGETS.items()} for k,yp in pred.items()}

def main():
    torch.set_num_threads(1)
    d=read(ROOT/'visual-probe.pt')
    subsets=[{k:v[d['zero']&~d['dev']&(d['tick']==t)] for k,v in d.items()} for t in IX]
    assert all(torch.equal(b['episode'],subsets[0]['episode']) for b in subsets)
    out={}
    rng=np.random.default_rng(29)
    draws=rng.integers(0,131,(3000,131))
    for reg in (.1,1.,10.):
        stats=[evaluate(x,reg) for x in subsets]
        values={}
        for label in TARGETS:
            base=np.stack([s['state_clean'][label] for s in stats])
            details={}
            for k in stats[0]:
                z=np.stack([s[k][label] for s in stats])
                improvement=(base[1:]-z[1:]).mean(0)
                details[k]={'mae_per_cohort':z.mean(1).round(3),'after_reset_mae':z[1:].mean(),
                    'after_reset_improvement':improvement.mean(),'ci_vs_state':np.quantile(improvement[draws].mean(1),[.025,.975])}
            values[label]=details
            if label in ('remaining_grip_xy','next48_xy','next48_right_motion'):
                print(reg,label,'average excluding reset',{k:round(r['after_reset_mae'],2) for k,r in details.items()})
                r=details['state_clean+head_2x2']
                print('state',details['state_clean']['mae_per_cohort'],'combined',r['mae_per_cohort'],'diff',round(r['after_reset_improvement'],2),'95%',r['ci_vs_state'].round(2))
        out[str(reg)]=values
    save('visual-control.json',dict(train_episodes=131,cohorts=IX,reg=out,method='Same five episode folds in separate observation cohorts. Mean Euclidean mm errors and bootstrap intervals over episode out-of-fold differences. Three preset ridge penalties, no dev or final test selection.'))
if __name__=='__main__':main()
