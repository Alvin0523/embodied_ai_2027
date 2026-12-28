"""Cross-version command-change precision and SO(3) consistency on development data.

This program only reads frozen devplus predictions and source demonstrations.
It does not use simulator state or invoke policy inference.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from generalist_demo_devplus import ROOT,reference,blocks,require,sha,read,signature
from generalist_demo_labels import PHASES
from generalist_demo_segments import load,save,atomic,csv_report,rotations
from generalist_demo_boundaries import pairs


def ratio(a,b):
    return float(a/b) if b else None


def geodesic(x,y):
    """Degrees in [0,180], treating q and -q as equivalent."""
    require(np.allclose(np.linalg.norm(x,axis=-1),1,rtol=0,atol=1.e-6) and
            np.allclose(np.linalg.norm(y,axis=-1),1,rtol=0,atol=1.e-6),'Expected unit quaternion')
    z=np.abs((x*y).sum(axis=-1))
    a=np.rad2deg(2*np.arccos(np.clip(z,0,1)))
    return np.where(a<1.e-5,0.,a)


def relative(a,b):
    shape=a.shape
    x=Rotation.from_quat(a.reshape(-1,4))
    y=Rotation.from_quat(b.reshape(-1,4))
    return (x.inv()*y).as_quat().reshape(shape)


def support(data):
    i,j=pairs(data,4)
    use=data['ix'][i]%4==0
    i,j=i[use],j[use]
    require(len(i)==1187,'Expected all adjacent query pairs')
    ix=np.flatnonzero(data['ix']%4==0)
    return dict(i=i,j=j,ix=ix,target_rot=rotations(data['target'][:,:5]),
            phase=data['phase'][ix,:4],uncertain=data['uncertain'][ix,:4])


def orientation(data,code,s):
    i,j=s['i'],s['j']
    p=rotations(code[:,:5])
    q=s['target_rot']
    a=p[i,3]
    b=p[j,0]
    x=q[i,3]
    y=q[j,0]
    require(np.array_equal(q[i,4],y),'Pair label mismatch')
    metrics=dict(demo=geodesic(x,y),jump=geodesic(a,b),same_tick=geodesic(p[i,4],b),
        delta_error=geodesic(relative(x,y),relative(a,b)),before=geodesic(a,x),after=geodesic(b,y),
        within=geodesic(p[i,0],a),demo_within=geodesic(q[i,0],x))
    phases=data['phase'][j,0]
    uncertain=data['uncertain'][j,0]|data['uncertain'][i,3]|(phases!=data['phase'][i,3])
    rows=[]
    for side,arm in enumerate(('left','right')):
        for phase,mask in [('all',np.ones(len(i),bool))]+[(name,phases==k) for k,name in enumerate(PHASES)]:
            r=dict(arm=arm,stage=phase,pairs=int(mask.sum()),episodes=len(np.unique(data['episode'][j[mask]])),
                   interior_pairs=int((mask&~uncertain).sum()))
            for k,v in metrics.items():
                z=v[mask,side]
                interior=v[mask&~uncertain,side]
                r[k+'_deg']=float(z.mean()) if z.size else None
                r[k+'_p90_deg']=float(np.percentile(z,90)) if z.size else None
                r[k+'_interior_deg']=float(interior.mean()) if interior.size else None
            rows.append(r)
    return rows


def grip(data,code,s):
    ix=s['ix']
    ep=data['episode'][ix]
    starts=data['ix'][ix]
    phase=s['phase']
    valid=(starts[:,None]+np.arange(4))>0
    rows=[]
    for k,arm in ((21,'left'),(22,'right')):
        t=data['target'][ix,:4,k]>0
        pred=code[ix,:4,k]>0
        prior=data['prior'][ix,k]>0
        true_edges=(t!=np.column_stack([prior,t[:,:3]]))&valid
        pred_edges=(pred!=np.column_stack([prior,pred[:,:3]]))&valid
        require(np.all(true_edges.sum(1)<=1) and true_edges.sum()==(4 if k==21 else 686),
                'Each sampled grid chunk must contain at most one reference switch per arm')
        for closed,action in ((True,'close'),(False,'release')):
            demand=true_edges&(t==closed)
            change=pred_edges&(pred==closed)
            exact=change&demand
            # Each reference direction can pair with at most one predicted
            # switch in this chunk. Prefer the closest, then the earliest.
            ticks=np.arange(4)
            gap=np.abs(np.argmax(demand,axis=1)[:,None]-ticks)
            selected=(np.argmin(np.where(change,gap,9),axis=1)[:,None]==ticks)&change&demand.any(1)[:,None]
            near=selected&(gap<=2)
            still=(starts>0)&~true_edges.any(1)&(prior!=closed)
            for name,mask in [('all',np.ones_like(demand))]+[(stage,phase==p) for p,stage in enumerate(PHASES)]:
                truth=int((demand&mask).sum())
                count=int((change&mask).sum())
                hits=int((exact&mask).sum())
                bad=(change&~demand&mask)
                quiet=still&mask[:,0]
                failed=change[quiet].any(axis=1)
                r=dict(stage=name,arm=arm,command=action,
                    rows=int((valid&mask).sum()),episodes=len(np.unique(ep[mask.any(1)])),
                    actual=truth,predicted=count,hits=hits,spurious=count-hits,missed=truth-hits,
                    recall=ratio(hits,truth),precision=ratio(hits,count),f1=ratio(2*hits,count+truth),
                    stable_chunks=int(quiet.sum()),stable_false_chunks=int(failed.sum()),
                    stable_wrong_changes=int(change[quiet].sum()),stable_error=ratio(failed.sum(),len(failed)),
                    h0_hits=int((exact&mask)[:,0].sum()),h0_predicted=int((change&mask)[:,0].sum()),
                    h0_actual=int((demand&mask)[:,0].sum()),
                    unsupported=int((bad&~true_edges.any(1)[:,None]).sum()),
                    wrong_direction=int((bad&true_edges.any(1)[:,None]&~demand.any(1)[:,None]).sum()),
                    timing_or_repeat=int((bad&demand.any(1)[:,None]).sum()))
                require(r['spurious']==r['unsupported']+r['wrong_direction']+r['timing_or_repeat'],
                        'Incorrect split of unmatched predictions')
                for tag,selected_changes in (('within2',near),('same_chunk',selected)):
                    matches=int((selected_changes&mask).sum())
                    recovered=int((demand&mask&selected_changes.any(1)[:,None]).sum())
                    r[tag+'_precision']=ratio(matches,count)
                    r[tag+'_recall']=ratio(recovered,truth)
                    r[tag+'_matched']=matches
                    r[tag+'_recovered']=recovered
                rows.append(r)
    return rows


def verify(data,s):
    target=data['target']
    per=grip(data,target,s)
    require(all(r['actual']==r['predicted']==r['hits'] and not r['stable_false_chunks'] for r in per),
            'Reference switches')
    angle=orientation(data,target,s)
    for row in angle:
        if row['pairs']:
            require(row['same_tick_deg']==row['delta_error_deg']==0 and row['jump_deg']==row['demo_deg'],
                    'Reference orientation')
    changed=target.copy()
    i=s['i']
    # An isolated 30 degree perturbation to the outgoing fourth forecast
    # must leave the same-time overlap unchanged.
    orig=Rotation.from_quat(s['target_rot'][i,3,1])
    r=(orig*Rotation.from_euler('z',30,degrees=True)).as_matrix()
    changed[i,3,12:18]=r[:,:2].reshape(-1,6)
    a=orientation(data,changed,s)
    right=next(row for row in a if row['arm']=='right' and row['stage']=='all')
    require(abs(right['delta_error_deg']-30)<.001 and right['same_tick_deg']==0,'Perturbed rotation')
    changed=target.copy()
    chosen=s['ix']
    chosen=chosen[(data['ix'][chosen]>0)&(data['prior'][chosen,22]<=0)&
                  (target[chosen,:4,22]<=0).all(1)]
    changed[chosen,1,22]=1.
    records=grip(data,changed,s)
    bad=next(r for r in records if r['arm']=='right' and r['stage']=='all' and r['command']=='close')
    require(bad['spurious']==bad['stable_false_chunks']==len(chosen) and bad['recall']==1 and
            bad['precision']<.1,'Spurious sign test')
    print('Reference, 30 degree jump, same-time overlap and false command checks passed',flush=True)


def fmt(x):
    return '—' if x is None else f'{x:.2f}'


def markdown(models):
    lines=['# Gripper initiation and orientation at replanning','',
      'All comparisons use identical development observations with the first four commands of each reset-aligned forecast. Sign changes at offset zero compare to the recorded previous command. Later offsets use the previous forecast within this chunk. Exact timing requires the correct direction and target tick. Precision divides exact matches by predicted changes, and recall divides by demonstrated changes. The two-tick allowance pairs at most one matching prediction per demonstrated change within each four-tick chunk. No later observation is used to recover a missed event.','',
      'Stable windows had no demonstrated switch, with the preceding command already holding the opposite sign. The false-window rate counts each affected stable window once. Unmatched prediction counts include early or late changes, opposite-direction changes and unsupported changes.','']
    for section in ('all','segments'):
        title='All stages' if section=='all' else 'Approximate segments'
        lines+=['## '+title,'','### Right gripper','',
                '| Model | Segment | Change | Exact | Predicted | Unmatched | Precision % | Recall % | Within 2 ticks P / R % | False windows % |',
                '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
        def per(x):return '—' if x is None else f'{100*x:.1f}'
        for study in models:
            for row in study['grip']:
                if (row['stage']=='all')!=(section=='all') or row['arm']!='right':continue
                cells=[study['name'],row['stage'],row['command'],f"{row['hits']}/{row['actual']}",
                    str(row['predicted']),str(row['spurious']),per(row['precision']),per(row['recall']),
                    per(row['within2_precision'])+' / '+per(row['within2_recall']),per(row['stable_error'])]
                lines.append('| '+' | '.join(cells)+' |')
        lines+=['','### Rotation gaps in degrees','',
          'Each consecutive pair is assigned to the stage of its refreshed observation. Jump compares the fourth forecast to the next first forecast. Same tick compares the fifth forecast from the original observation with the first forecast from the refreshed observation. Step error measures the geodesic difference between predicted and demonstrated relative rotations across the boundary. The pair counts reflect sparse demonstration sampling.','',
          '| Model | Segment | Wrist | Pairs | Episodes | Demo jump | Forecast jump | Step error | Same tick | Same tick p90 |',
          '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for study in models:
            for row in study['angles']:
                if (row['stage']=='all')!=(section=='all'):continue
                cells=[study['name'],row['stage'],row['arm'],str(row['pairs']),str(row['episodes'])]+[
                    fmt(row[k]) for k in ('demo_deg','jump_deg','delta_error_deg','same_tick_deg','same_tick_p90_deg')]
                lines.append('| '+' | '.join(cells)+' |')
        lines+=['']
    lines+=['The CSV and JSON files include both grippers, unmatched changes by type and angular estimates excluding uncertain stage boundaries. Results are conditioned on expert observations. They do not measure uninterrupted execution.','']
    return '\n'.join(lines)


def inspect(job,data,q,s):
    dest=ROOT/job.name
    models=[]
    for f in sorted(job.glob('*/predictions.npz')):
        summary=f.parent/'summary.json'
        if not summary.exists():continue
        info=read(summary)
        require(info['study']=='devplus' and info['signature']==signature(q) and
                info['predictions_sha256']==sha(f),'Prediction provenance')
        with np.load(f,allow_pickle=False) as z:
            for k in ('episode','ix','kind'):
                require(np.array_equal(z[k],q[k]),'Query mismatch')
        if info['version'] in ('v3','v4'):
            require(info['feedback_sha256']==read(ROOT/'feedback.json')['feedback_sha256'],'Feedback mismatch')
        code=load(f,data)
        key=f.parent.name
        g=grip(data,code,s)
        a=orientation(data,code,s)
        item=dict(job=job.name,index=key,name=info['name'],version=info['version'],
                  source=str(f),sha256=info['predictions_sha256'],grip=g,angles=a)
        models.append(item)
        atomic(dest/key/'precision.csv',csv_report(g))
        atomic(dest/key/'angles.csv',csv_report(a))
        existing=dest/key/'grip-groups.csv'
        if existing.exists():
            import csv
            with existing.open() as stream:
                check={(x['side'],x['direction']):x for x in csv.DictReader(stream)
                      if x['view']=='grid' and x['offset']=='-1'}
            for r in g:
                if r['stage']!='all':continue
                x=check[r['arm'],'open' if r['command']=='release' else 'close']
                require(r['hits']==int(x['exact']) and r['actual']==int(x['events']),'Prior event report mismatch')
    require(models,'No saved predictions')
    save(dest/'replan.json',models)
    atomic(dest/'replan.md',markdown(models))
    print(dest/'replan.md',len(models),'models',flush=True)
    return models


def main():
    p=argparse.ArgumentParser()
    p.add_argument('jobs',nargs='+',type=Path)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    groups,q=blocks(complete=True)
    data,_=reference(groups,q)
    s=support(data)
    if args.check:verify(data,s)
    all_models=[]
    for job in args.jobs:all_models+=inspect(job,data,q,s)
    if len(args.jobs)>1:
        where=ROOT/('compare-'+'-'.join(j.name for j in args.jobs))
        save(where/'replan.json',all_models)
        atomic(where/'replan.md',markdown(all_models))
        print(where/'replan.md',flush=True)


if __name__=='__main__':
    main()

