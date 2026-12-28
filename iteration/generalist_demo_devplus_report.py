"""Read completed devplus predictions. Pure CPU, no model or remote scheduling."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch

from generalist_demo_devplus import (ROOT,TOTAL,blocks,reference,require,read,sha,signature)
from generalist_demo_segments import (inspect,features,metrics,load,mean,atomic,save,csv_report)
from generalist_demo_compare import compare
from generalist_demo_labels import PHASES
import generalist_demo_boundaries as boundaries
import generalist_demo_events as events
import generalist_demo_offsets as offsets


def edges(data,code):
    """Three perspectives on the same event. Use every event once per view."""
    truth=data['target']
    lookup={(int(e),int(t)):i for i,(e,t) in enumerate(zip(data['episode'],data['ix']))}
    out=[]
    for side,name in enumerate(('left','right')):
        k=21+side
        idx=np.flatnonzero((truth[:,3,k]>0)!=(truth[:,4,k]>0))
        require(len(idx)==(4,686)[side],'Event counts')
        for i in idx:
            e=int(data['episode'][i])
            time=int(data['ix'][i])+4
            state=bool(truth[i,4,k]>0)
            for view,h in [('grid',time%4),('midpoint',2),('onset',0)]:
                j=lookup[e,time-h]
                reference_before=truth[j,h-1,k] if h else data['prior'][j,k]
                require(bool(truth[j,h,k]>0)==state and bool(reference_before>0)!=state,'Event index')
                before=code[j,h-1,k] if h else data['prior'][j,k]
                signs=code[j,:4,k]>0
                after=bool(signs[h])
                hit=after==state and bool(before>0)!=state
                sample=dict(episode=e,tick=time,side=name,view=view,offset=h,
                    direction='close' if state else 'open',phase=PHASES[int(data['phase'][j,h])],
                    uncertain=bool(data['uncertain'][j,h]),start=int(data['ix'][j]),
                    exact=hit,state_hit=after==state,previous_observed=h==0,
                    predicted_closed=after,score=float(code[j,h,k]),
                    prefix_sign_correct=bool(np.array_equal(signs,truth[j,:4,k]>0)),
                    subsequent_signs_correct=bool(np.array_equal(signs[h:],truth[j,h:4,k]>0)),
                    early_wrong=bool(np.any(signs[:h]!=(truth[j,:h,k]>0))) if h else None,
                    signed_score=float(code[j,h,k]*(1 if state else -1)))
                out.append(sample)
    require(len(out)==2070,'Incomplete matched event records')
    return out


def compact(rows):
    result=[]
    for view in ('grid','midpoint','onset'):
        for side in ('left','right'):
            for direction in ('open','close'):
                group=[r for r in rows if r['side']==side and r['direction']==direction and r['view']==view]
                if not group:continue
                for h in (-1,0,1,2,3):
                    use=[r for r in group if h==-1 or r['offset']==h]
                    if not use:continue
                    result.append(dict(side=side,direction=direction,view=view,offset=h,events=len(use),
                        exact=sum(r['exact'] for r in use),state_hit=sum(r['state_hit'] for r in use),
                        prefix_sign_correct=sum(r['prefix_sign_correct'] for r in use),
                        subsequent_signs_correct=sum(r['subsequent_signs_correct'] for r in use)))
    return result


def check(data):
    target=data['target']
    perfect=edges(data,target)
    require(all(r['exact'] and r['prefix_sign_correct'] for r in perfect),'Perfect edge audit')
    bad=target.copy()
    bad[...,22]*=-1
    changed=edges(data,bad)
    require(all((r['side']=='left')==r['exact'] for r in changed),'Inverted edges')
    idx=events.index(data)
    require(np.all(idx['onset']>=0),'Missing onset')
    events.verify(data,idx)
    boundaries.verify(data)
    groups=compact(perfect)
    return [r for r in groups if r['view']=='grid' and r['offset']==-1]


def cohorts(data,code):
    m=features(data,code)
    ix=data['ix']
    zero=data['zero']
    groups={'all':ix>=0,'original':data['kind']==0,'edges':data['kind']==1,'approach_extra':data['kind']==2,
            'four_tick_grid':ix%4==0,'reset':ix==0,'reset_zero':(ix==0)&zero,'reset_nonzero':(ix==0)&~zero,
            'zero_approach':zero&(ix<=160)&(ix%4==0),
            'zero_approach_postreset':zero&(ix>0)&(ix<=160)&(ix%4==0),
            'drive':ix<=160,'nonzero_drive':~zero&(ix<=160)}
    require(groups['zero_approach'].sum()==164,'Full zero approach cohort')
    out=[]
    for key,use in groups.items():
        at=np.flatnonzero(np.repeat(use,16)&(m['lead']<4))
        out.append(dict(cohort=key,episode='all',**metrics(m,at)))
        for ep in np.unique(m['ep'][at]):
            ii=at[m['ep'][at]==ep]
            out.append(dict(cohort=key,episode=int(ep),**metrics(m,ii)))
    return out


def report(job,partial=False):
    # Rebuild the expected union without trusting the model's targets.
    query,rows=blocks(complete=not partial)
    data,_=reference(query,rows)
    dense,valid=offsets.reference(data)
    idx=events.index(data)
    root=ROOT/job.name
    near={}
    changes={}
    grip={}
    for f in sorted(job.glob('*/predictions.npz')):
        summ=f.parent/'summary.json'
        if not summ.is_file():continue
        r=read(summ)
        name,key=r['name'],f.parent.name
        dest=root/key
        require(r['study']=='devplus' and r['windows']==TOTAL and r['signature']==signature(rows),
                'Wrong study')
        require(r['predictions_sha256']==sha(f),'Prediction hash')
        with np.load(f,allow_pickle=False) as z:
            for k in ('episode','ix','kind'):
                require(np.array_equal(z[k],rows[k]),'Wrong query sequence '+k)
        code=load(f,data)
        details=edges(data,code)
        grip[key]=dict(name=name,groups=compact(details))
        atomic(dest/'grip-events.csv',csv_report(details))
        atomic(dest/'grip-groups.csv',csv_report(grip[key]['groups']))
        b=boundaries.run(data,code)
        near[key]=dict(name=name,source=str(f),rows=b)
        atomic(dest/'boundaries.csv',csv_report(b))
        v=events.tables(data,code,idx)
        changes[key]=dict(name=name,source=str(f),rows=v)
        atomic(dest/'events.csv',csv_report(v))
        atomic(dest/'cohorts.csv',csv_report(cohorts(data,code)))
        offsets.audit(f.parent,data,dense,valid,dest)
        inspect(f,data,'devplus',dest=dest)
    require(near,'No complete predictions')
    save(root/'grip.json',grip)
    save(root/'events.json',changes)
    save(root/'boundaries.json',near)
    atomic(root/'boundaries.md',boundaries.display(near))
    atomic(root/'events.md',events.report(changes))
    compare(root)
    print('Scored',len(near),'models',root,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('job',type=Path,help='Full output directory for one job')
    args=p.parse_args()
    torch.set_num_threads(1)
    report(args.job)


if __name__=='__main__':
    main()

