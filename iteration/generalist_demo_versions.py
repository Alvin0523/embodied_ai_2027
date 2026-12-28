"""Read-only cross-version comparison of completed devplus jobs on CPU.

Use one or several job output directories as positional arguments. All
reports are written under the independent development audit tree.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation

import generalist_demo_replan as gap
import generalist_demo_anticipation as onset
import generalist_demo_signals as signals
import generalist_demo_boundaries as boundaries
import generalist_demo_events as events
import generalist_demo_offsets as offsets
from generalist_demo_labels import PHASES
from generalist_demo_devplus import ROOT,blocks,reference,require,read,signature,sha
from generalist_demo_segments import rotations,load,atomic,save,csv_report,inspect,mean
from generalist_demo_devplus_report import edges,compact,cohorts
from generalist_demo_devplus_table import create
from generalist_demo_compare import compare


def angular(data,s,code):
    """Compare to the prior observed orientation without executing a policy."""
    ix=s['ix'][data['ix'][s['ix']]>0]
    q0=rotations(data['prior'][ix,None])[:,0]
    x=rotations(code[ix,:4])
    t=s['target_rot'][ix,:4]
    phase=data['phase'][ix]
    out=[]
    for h in (0,3):
        q=x[:,h]
        y=t[:,h]
        error=gap.geodesic(q,y)
        motion=gap.geodesic(q0,y)
        pred=gap.geodesic(q0,q)
        def tangent(u):
            a=gap.relative(q0,u)
            return Rotation.from_quat(a.reshape(-1,4)).as_rotvec().reshape(len(ix),2,3)
        v,w=tangent(y),tangent(q)
        cosine=(v*w).sum(-1)/np.maximum(1.e-10,np.linalg.norm(v,axis=2)*np.linalg.norm(w,axis=2))
        for side,arm in enumerate(('left','right')):
            e=error[:,side]
            d=motion[:,side]
            p=pred[:,side]
            for stage,mask in [('all',np.ones(len(ix),bool))]+[(key,phase[:,h]==i) for i,key in enumerate(PHASES)]:
                active=mask&(d>1.)
                quiet=mask&(d<.2)
                out.append(dict(arm=arm,stage=stage,h=h,n=int(mask.sum()),active=int(active.sum()),quiet=int(quiet.sum()),
                    error=mean(e[mask]),previous=mean(d[mask]),output=mean(p[mask]),
                    active_error=mean(e[active]),active_previous=mean(d[active]),active_output=mean(p[active]),
                    active_cosine=mean(cosine[active,side]),active_null=mean(p[active]<.2),
                    active_improved=mean(e[active]<d[active]),quiet_output=mean(p[quiet])))
    return out


def table(rows):
    lines=['# Orientation relative to the last accepted action','',
           'The comparison uses non-reset, grid-aligned observations. The previous orientation is the recorded command at the preceding tick. Active rows require more than one degree of demonstrated rotation from that prior orientation. A forecast under 0.2 degrees counts as nearly stationary. The last column compares directions in the prior wrist frame. All angle magnitudes are in degrees.','',
           '| Model | Wrist | Offset | Active | Demo rotation | Predicted rotation | Error | Better than persistence % | Nearly stationary % | Cosine |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for model in rows:
        for r in model['angles']:
            if r['stage']!='all':continue
            fmt=lambda k,a=1:'—' if r[k] is None else f'{a*r[k]:.2f}'
            cells=[model['name'],r['arm'],str(r['h']),str(r['active']),fmt('active_previous'),fmt('active_output'),
                   fmt('active_error'),fmt('active_improved',100),fmt('active_null',100),fmt('active_cosine')]
            lines.append('| '+' | '.join(cells)+' |')
    return '\n'.join(lines)+'\n'


def process(job,d,q,s,ref,valid,event_index,pairs):
    dest=ROOT/job.name
    near={}
    changes={}
    detail={}
    angles=[]
    for f in sorted(job.glob('*/predictions.npz')):
        file=f.parent/'summary.json'
        if not file.is_file():continue
        r=read(file)
        name,key=r['name'],f.parent.name
        out=dest/key
        require(r['study']=='devplus' and r['signature']==signature(q) and r['predictions_sha256']==sha(f),
                'Wrong saved queries')
        code=load(f,d)
        existing=out/'summary.json'
        if not existing.exists() or read(existing)['sha256']!=r['predictions_sha256']:
            atomic(out/'cohorts.csv',csv_report(cohorts(d,code)))
            offsets.audit(f.parent,d,ref,valid,out)
            inspect(f,d,'devplus',dest=out)
        events_raw=edges(d,code)
        detail[key]=dict(name=name,groups=compact(events_raw))
        atomic(out/'grip-events.csv',csv_report(events_raw))
        atomic(out/'grip-groups.csv',csv_report(detail[key]['groups']))
        b=boundaries.run(d,code)
        near[key]=dict(name=name,source=str(f),rows=b)
        atomic(out/'boundaries.csv',csv_report(b))
        v=events.tables(d,code,event_index)
        changes[key]=dict(name=name,source=str(f),rows=v)
        atomic(out/'events.csv',csv_report(v))
        rpose=angular(d,s,code)
        angles.append(dict(job=job.name,index=key,name=name,angles=rpose))
        atomic(out/'orientation.csv',csv_report(rpose))
    require(len(angles)>0,'Missing completed predictions for '+str(job))
    save(dest/'grip.json',detail)
    save(dest/'events.json',changes)
    save(dest/'boundaries.json',near)
    save(dest/'orientation.json',angles)
    atomic(dest/'orientation.md',table(angles))
    atomic(dest/'boundaries.md',boundaries.display(near))
    atomic(dest/'events.md',events.report(changes))
    compare(dest)
    create(dest)
    signals.report(job,d,q,pairs)
    timing=onset.inspect(job,d,q)
    replan=gap.inspect(job,d,q,s)
    require(len(angles)==len(timing)==len(replan),'New row arrived during audit, rerun')
    return angles,replan,timing


def main():
    p=argparse.ArgumentParser()
    p.add_argument('jobs',nargs='+',type=Path)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    groups,q=blocks(complete=True)
    data,_=reference(groups,q)
    s=gap.support(data)
    ref,valid=offsets.reference(data)
    event=events.index(data)
    pairs=signals.matched(data)
    if args.check:
        z=angular(data,s,data['target'])
        require(all(x['error']==0 and x['active_improved']==1 and x['active_cosine']>.99999
                    for x in z if x['active']),'Perfect orientations')
        onset.test(data)
        signals.test(data,pairs)
        gap.verify(data,s)
    all_angles=[]
    all_gaps=[]
    all_timing={}
    for job in args.jobs:
        a,g,t=process(job,data,q,s,ref,valid,event,pairs)
        all_angles.extend(a)
        all_gaps.extend(g)
        all_timing.update({job.name+'/'+k:v for k,v in t.items()})
    if len(args.jobs)>1:
        root=ROOT/('compare-'+'-'.join(j.name for j in args.jobs))
        save(root/'orientation.json',all_angles)
        save(root/'replan.json',all_gaps)
        save(root/'anticipation.json',all_timing)
        atomic(root/'orientation.md',table(all_angles))
        atomic(root/'replan.md',gap.markdown(all_gaps))
        atomic(root/'anticipation.md',onset.markdown(all_timing))
        print(root,flush=True)


if __name__=='__main__':
    main()

