"""Attribute wrong-sign predictions to upcoming, recent or distant events.

Queries and all descriptive groupings come from development demonstrations.
No switch is injected or modified and no contact is inferred.
"""
from pathlib import Path
import argparse
import numpy as np
import torch
from generalist_demo_devplus import ROOT,blocks,reference,require,read,sha,signature
from generalist_demo_labels import PHASES
from generalist_demo_segments import load,save,atomic,csv_report,mean


def strata(data):
    target=data['target'][:,:,22]>0
    prior=data['prior'][:,22]>0
    appropriate=(data['ix']>0)&(data['ix']%4==0)
    stable=(target[:,:4]==prior[:,None]).all(1)
    episodes=data['episode']
    ix=data['ix']
    soon=np.zeros(len(ix),bool)
    recent=np.zeros(len(ix),bool)
    distant=np.zeros(len(ix),bool)
    for ep in np.unique(episodes):
        u=episodes==ep
        ticks=ix[u&(target[:,3]!=target[:,4])]+4
        require((np.diff(ticks)>0).all(),'Repeated switch')
        t=ix[u]
        i=np.searchsorted(ticks,t)
        far=10**8
        previous=t-np.r_[-far,ticks][i]
        future=np.r_[ticks,far][i]-t
        soon[u]=future<=15
        recent[u]=previous<=12
        distant[u]=(previous>32)&(future>32)
    require(np.array_equal((~soon)&stable,stable&(target==prior[:,None]).all(1)),'Near-event logic')
    parts={'all':appropriate&stable,'early':appropriate&stable&soon,'recent':appropriate&stable&~soon&recent,
           'interior':appropriate&stable&~soon&~recent,'distant':appropriate&stable&distant}
    require(sum(int(parts[k].sum()) for k in ('early','recent','interior'))==int(parts['all'].sum()),
            'Window partition')
    return prior,parts


def analyze(d,c,strata):
    prior,masks=strata
    predicted=c[:,:4,22]>0
    wrong=predicted!=prior[:,None]
    false=wrong.any(1)
    rows=[]
    for closed,command in ((False,'close'),(True,'release')):
        for sample,group in masks.items():
            for phase,u in [('all',group)]+[(s,group&(d['phase'][:,0]==k)) for k,s in enumerate(PHASES)]:
                mask=u&(prior==closed)
                if not mask.any():continue
                bad=mask&false
                first=np.argmax(wrong[bad],axis=1)
                near=d['jaw'][:,1]
                item=dict(command=command,sample=sample,phase=phase,windows=int(mask.sum()),
                    episodes=len(np.unique(d['episode'][mask])),affected_episodes=len(np.unique(d['episode'][bad])),
                    false_windows=int(bad.sum()),fraction=mean(false[mask]),first0=int((first==0).sum()),
                    first1=int((first==1).sum()),first2=int((first==2).sum()),first3=int((first==3).sum()),
                    wrong_throughout=int(wrong[mask].all(1).sum()),
                    wrong_end=int(wrong[mask,3].sum()),median_angle=float(np.median(near[mask])),
                    median_angle_false=float(np.median(near[bad])) if bad.any() else None)
                rows.append(item)
    return rows


def report(models):
    text=['# Stable grip errors by distance to a reference switch','',
        'Grid windows have four consecutive unchanged reference signs, also matching the previous command. Early windows contain a switch at a later forecast offset 4–15. Recent windows contain none but follow a reference change in the previous 12 ticks. Interior windows exclude both. Distant is a subset of interior, with no reference change in the preceding or following 32 ticks. An affected window contains any predicted command of the opposite sign.','',
        '| Model | Wrong command | Early | Recent | Interior | Distant | Wrong throughout distant |',
        '|---|---|---:|---:|---:|---:|---:|']
    for x in models:
        for direction in ('close','release'):
            v={r['sample']:r for r in x['rows'] if r['command']==direction and r['phase']=='all'}
            cells=[x['name'],direction]+[f"{v[s]['false_windows']}/{v[s]['windows']}" for s in ('early','recent','interior','distant')]+[str(v['distant']['wrong_throughout'])]
            text.append('| '+' | '.join(cells)+' |')
    return '\n'.join(text)+'\n'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('jobs',nargs='+',type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    b,q=blocks(complete=True)
    d,_=reference(b,q)
    groups=strata(d)
    require(all(x['false_windows']==0 for x in analyze(d,d['target'],groups)),'Exact labels')
    bad=d['target'].copy()
    bad[:,2,22]*=-1
    require(all(x['first2']==x['windows'] for x in analyze(d,bad,groups)),'Injected false switch')
    total=[]
    for job in a.jobs:
        path=ROOT/job.name
        scores=[]
        for f in sorted(job.glob('*/predictions.npz')):
            src=f.parent/'summary.json'
            if not src.is_file():continue
            s=read(src)
            require(s['signature']==signature(q) and sha(f)==s['predictions_sha256'],'Changed input')
            rows=analyze(d,load(f,d),groups)
            scores.append(dict(job=job.name,index=f.parent.name,name=s['name'],rows=rows))
            atomic(path/f.parent.name/'false-grip.csv',csv_report(rows))
        require(scores,'No predictions')
        total+=scores
        save(path/'false-grip.json',scores)
        atomic(path/'false-grip.md',report(scores))
        print(path/'false-grip.md',len(scores),'models',flush=True)
    if len(a.jobs)>1:
        path=ROOT/('compare-'+'-'.join(x.name for x in a.jobs))
        save(path/'false-grip.json',total)
        atomic(path/'false-grip.md',report(total))


if __name__=='__main__':
    main()

