"""Offline checks of regrasp commands and wrist drift. No policy invocation.

A release followed by a close is a candidate retry. It does not prove object
contact, recovery or even that both commands concern the same object.
"""
from pathlib import Path
import argparse
import numpy as np
import torch
from generalist_demo_devplus import ROOT,blocks,reference,require,read,sha,signature
from generalist_demo_segments import load,save,atomic,csv_report,norm,rotations,mean
from generalist_demo_replan import geodesic
from generalist_demo_labels import PHASES


def opportunities(d,rows):
    desired=d['target'][:,:,22]>0
    early=np.flatnonzero(desired[:,3]!=desired[:,4])
    lookup={(int(e),int(t)):j for j,(e,t) in enumerate(zip(d['episode'],d['ix']))}
    out=[]
    for info in rows:
        ep=info['episode']
        ids=early[d['episode'][early]==ep]
        moments=d['ix'][ids]+4
        for n in range(1,len(ids)-1):
            j=ids[n]
            if desired[j,4]:continue
            start,release,again=map(int,moments[n-1:n+2])
            if start<=info['first_release'] or again-release>150:continue
            require(desired[ids[n-1],4] and desired[ids[n+1],4],'Expected alternating grip changes')
            out.append(dict(episode=ep,start=start,release=release,again=again,hold=release-start,gap=again-release,
                      phase=PHASES[int(d['phase'][j,4])],quick=release-start<=60))
    return out,lookup


def events(d,y,opps,lookup):
    result=[]
    pred=y[:,:,22]>0
    truth=d['target'][:,:,22]>0
    before=d['prior'][:,22]>0
    changes=pred!=np.column_stack((before,pred[:,:-1]))
    for opp in opps:
        entry=dict(opp)
        for k,want in (('start',True),('release',False),('again',True)):
            t=opp[k]
            ep=opp['episode']
            index=lookup[ep,t-t%4]
            h=t%4
            require(bool(truth[index,h])==want,'Bad reference change')
            entry[k+'_grid']=bool(changes[index,h] and pred[index,h]==want)
            entry[k+'_chunk']=bool((changes[index,:4]&(pred[index,:4]==want)).any())
            index=lookup[ep,t-4]
            entry[k+'_anticipate']=bool((changes[index,:9]&(pred[index,:9]==want)).any())
            entry[k+'_onset']=bool(pred[lookup[ep,t],0]==want)
        result.append(entry)
    grouped=[]
    for label in ('all','quick','longer'):
        subset=[r for r in result if label=='all' or r['quick']==(label=='quick')]
        if not subset:continue
        s=dict(group=label,n=len(subset),episodes=len({r['episode'] for r in subset}),
               gap_median=float(np.median([r['gap'] for r in subset])),
               span_median=float(np.median([r['again']-r['start'] for r in subset])),
               full_sequence_16=sum(r['again']-r['start']<=14 for r in subset))
        for mode in ('grid','chunk','anticipate','onset'):
            for part in ('start','release','again'):
                s[part+'_'+mode]=sum(r[part+'_'+mode] for r in subset)
            s['paired_'+mode]=sum(r['release_'+mode] and r['again_'+mode] for r in subset)
            s['triple_'+mode]=sum(all(r[p+'_'+mode] for p in ('start','release','again')) for r in subset)
        grouped.append(s)
    return grouped,result


def drift(d,code):
    ix=np.flatnonzero((d['ix']>0)&(d['ix']%4==0))
    target=d['target'][ix,:4]
    model=code[ix,:4]
    prev=d['prior'][ix]
    rt,ry,r0=rotations(target),rotations(model),rotations(prev[:,None])
    angle=geodesic(ry,r0)
    wanted=geodesic(rt,r0)
    out=[]
    for k,name in enumerate(('left','right')):
        g=21+k
        cols=slice(k*3,k*3+3)
        dtruth=target[:,:,cols]-prev[:,None,cols]
        dpred=model[:,:,cols]-prev[:,None,cols]
        millimeters=norm(dpred)*1000
        ref=norm(dtruth)*1000
        prior_closed=prev[:,g]>0
        stable=((target[:,:,g]>0)==prior_closed[:,None]).all(1)
        still=(ref.max(1)<1.)&(wanted[:,:,k].max(1)<.2)&stable
        move=ref[:,3]>5.
        dot=(dtruth[:,3]*dpred[:,3]).sum(1)/np.maximum(1.e-10,norm(dpred[:,3])*norm(dtruth[:,3]))
        for label,mask in [('all',np.ones(len(ix),bool)),('held',prior_closed&stable),('open',~prior_closed&stable)]+[
                         (segment,d['phase'][ix,0]==s) for s,segment in enumerate(PHASES)]:
            quiet=mask&still
            active=mask&move
            entry=dict(arm=name,segment=label,quiet=int(quiet.sum()),quiet_episodes=len(np.unique(d['episode'][ix[quiet]])),
                moving=int(active.sum()),quiet_max_mm=mean(millimeters[quiet].max(1)),
                quiet_max_deg=mean(angle[quiet,:,k].max(1)),quiet_peak_gt_5mm=mean(millimeters[quiet].max(1)>5),
                quiet_peak_gt_3deg=mean(angle[quiet,:,k].max(1)>3),quiet_ref_max_mm=mean(ref[quiet].max(1)),
                quiet_ref_max_deg=mean(wanted[quiet,:,k].max(1)),
                active_pred_mm=mean(millimeters[active,3]),active_ref_mm=mean(ref[active,3]),
                active_error_mm=mean(1000*norm(dpred[active,3]-dtruth[active,3])),
                active_improved=mean(1000*norm(dpred[active,3]-dtruth[active,3])<ref[active,3]),
                active_cos=mean(dot[active]),active_still=mean(millimeters[active,3]<1))
            out.append(entry)
    return out


def verify(d,opps,lookup):
    z,_=events(d,d['target'],opps,lookup)
    for g in z:
        require(all(g['triple_'+key]==g['n'] for key in ('grid','chunk','anticipate','onset')),'Perfect retries')
    for r in drift(d,d['target']):
        if r['quiet']:require(r['quiet_max_mm']<1 and r['quiet_max_deg']<.2,'Perfect quiet pose')
        if r['moving']:require(r['active_error_mm']==0 and r['active_cos']>.99999,'Active right wrist')
    bad=d['target'].copy()
    bad[:,:,22]*=-1
    wrong,_=events(d,bad,opps,lookup)
    require(all(r['triple_grid']==0 and r['paired_onset']==0 for r in wrong),'Inverted grip')
    print('PASS perfect movements and regrasp labels, inverted grip',flush=True)


def display(models):
    lines=['# Regrasp candidates and wrist drift','',
           'These counts describe command changes under demonstration observations. A release and another close within 150 ticks after the first part handling phase is a candidate regrasp. Quick means the preceding grip lasted at most 60 ticks. A pair requires both the release and second close. A triple also requires the first close. Each event uses its own expert observation. These counts cannot establish autonomous recovery or object identity.','',
           'Grid counts require the correct directional switch at its exact tick in the four-command prefix. Chunk counts permit a matching switch anywhere in that same prefix. Anticipation uses an observation four ticks before the expert switch and permits a four-tick error within that forecast.','',
           '| Model | Group | Candidates | Episodes | Grid release | Grid reclose | Paired exact | Paired chunk | Paired anticipation | Triple anticipation |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in models:
        for x in m['groups']:
            if x['group']=='longer':continue
            lines.append('| '+' | '.join([m['name'],x['group']]+[str(x[k]) for k in
                ('n','episodes','release_grid','again_grid','paired_grid','paired_chunk','paired_anticipate','triple_anticipate')])+' |')
    lines+=['','## Wrist command drift','',
        'Quiet windows keep a constant demonstrated grip sign and remain within 1 mm and 0.2° of the preceding expert command throughout all four target steps. Drift is the average maximum distance from that command over these steps. Moving windows have net reference displacement over 5 mm at the fourth step. Both use non-reset four-tick query starts. The controlled comparison uses the same demonstrated previous commands for every model.','',
        '| Model | Arm | Quiet windows | Drift mm | Drift degrees | Over 5 mm % | Moving windows | Ref mm | Output mm | Error mm | Cosine |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in models:
        for r in m['drift']:
            if r['segment']!='all':continue
            fmt=lambda k,mult=1:'—' if r[k] is None else f'{mult*r[k]:.2f}'
            cells=[m['name'],r['arm'],str(r['quiet']),fmt('quiet_max_mm'),fmt('quiet_max_deg'),
                   fmt('quiet_peak_gt_5mm',100),str(r['moving']),fmt('active_ref_mm'),fmt('active_pred_mm'),
                   fmt('active_error_mm'),fmt('active_cos')]
            lines.append('| '+' | '.join(cells)+' |')
    return '\n'.join(lines)+'\n'


def run(jobs,check=False):
    groups,q=blocks(complete=True)
    d,rows=reference(groups,q)
    opps,lookup=opportunities(d,rows)
    if check:verify(d,opps,lookup)
    combined=[]
    for job in jobs:
        out=ROOT/job.name
        study=[]
        for f in sorted(job.glob('*/predictions.npz')):
            src=f.parent/'summary.json'
            if not src.exists():continue
            meta=read(src)
            require(meta['study']=='devplus' and meta['signature']==signature(q)
                    and meta['predictions_sha256']==sha(f),'Invalid predictions')
            pred=load(f,d)
            attempts,traces=events(d,pred,opps,lookup)
            metric=drift(d,pred)
            name=meta['name']
            key=f.parent.name
            study.append(dict(name=name,job=job.name,trial=key,groups=attempts,drift=metric))
            atomic(out/key/'regrasp.csv',csv_report(traces))
            atomic(out/key/'drift.csv',csv_report(metric))
        require(study,'No complete results for '+str(job))
        combined.extend(study)
        save(out/'regrasp.json',study)
        atomic(out/'regrasp.md',display(study))
        print(out/'regrasp.md',len(study),flush=True)
    if len(jobs)>1:
        dest=ROOT/('compare-'+'-'.join(j.name for j in jobs))
        save(dest/'regrasp.json',combined)
        atomic(dest/'regrasp.md',display(combined))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('jobs',nargs='+',type=Path)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    run(args.jobs,args.check)

