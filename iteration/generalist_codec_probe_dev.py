"""Preselected late approach CPU validation, 802 train episodes to 49 dev episodes."""
import csv
import numpy as np,torch
from generalist_codec_probe import save,source,normalized,TARGETS
def main():
    torch.set_num_threads(1)
    with open('out/anchor-check/manifest.csv') as f:
        eligible=[r for r in csv.DictReader(f) if r['split'] in ('train','dev')]
    P=torch.randn(2048,64,generator=torch.Generator().manual_seed(1743))/8
    cohort=torch.tensor([120,144])
    keep=['episode','tick','dev','y','state_clean','head_mean','head_2x2','all_2x2','head_8x8_proj']
    data=[]
    for i,r in enumerate(eligible):
        x=source(r,P,times=cohort)
        data.append({k:x[k] for k in keep})
        if i%200==0:print('VL',i,flush=True)
    vals={k:torch.stack([item[k] for item in data],0) for k in keep}
    tr=~vals['dev'][:,0]
    te=~tr
    assert tr.sum()==802 and te.sum()==49
    assert vals['episode'][:,0].unique().numel()==851
    actual=vals['y'][te].double()
    estimates={}
    for j,tick in enumerate(cohort):
        y=vals['y'][tr,j].double()
        base=y.mean(0)
        dk={}
        for k in keep[4:]:
            x=vals[k][:,j].double()
            dk[k]=normalized(x@x.T,tr,te)
        for k in keep[5:]:
            dk['state_clean+'+k]=tuple((a+b)*.5 for a,b in zip(dk['state_clean'],dk[k]))
        for alpha in (.1,1.):
            out=estimates.setdefault(alpha,dict())
            out.setdefault('mean',[]).append(base.expand(49,-1))
            for name,(K,C) in dk.items():
                out.setdefault(name,[]).append(C@torch.linalg.solve(K+alpha*torch.eye(len(y)),y-base)+base)
    draws=np.random.default_rng(37).integers(0,49,(3000,49))
    reports={}
    for alpha,items in estimates.items():
        results={name:torch.stack(fold,1) for name,fold in items.items()}
        metrics={}
        for label,(a,b,scale) in TARGETS.items():
            errors={k:(v[:,:,a:b]-actual[:,:,a:b]).norm(dim=-1).numpy()*scale for k,v in results.items()}
            summary={}
            for k,e in errors.items():
                improvement=(errors['state_clean']-e).mean(1)
                summary[k]=dict(mae=e.mean(),per_cohort=e.mean(0),gains=improvement.mean(),
                    wins=(improvement>0).sum(),ci_gain=np.quantile(improvement[draws].mean(1),[.025,.975]))
            metrics[label]=summary
            if label in ('remaining_grip_xy','next48_xy','next48_right_motion','next48_left_motion','next48_right_anchor'):
                print(alpha,label,'mean state head_mean head_2x2 both both_all',
                    [round(float(summary[k]['mae']),2) for k in ('mean','state_clean','head_mean','head_2x2','state_clean+head_2x2','state_clean+all_2x2')],
                    summary['state_clean+head_2x2']['ci_gain'].round(2),flush=True)
        reports[str(alpha)]=metrics
    save('visual-dev.json',dict(train=802,dev=49,ticks=cohort,reg=reports,
        method='Separate observations at ticks 120 and 144. No timestamps as features. Descriptive 95% intervals from resampled dev episodes keeping both observations together.'))
if __name__=='__main__':main()
