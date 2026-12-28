"""Right-gripper initiation vs observation-conditioned imitation on dev data.

Offline only. Every event is paired with observation starts at event ±4
and ±12 ticks. This distinguishes predicting a switch in advance from
following a switch already underway under demonstration observations.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from generalist_demo_labels import OUT,PHASES,build,require
from generalist_demo_segments import load,save,atomic,csv_report,mean


def index(data):
    t=data['target'][:,:,22]>0
    ep,ix=data['episode'],data['ix']
    lookup={(int(e),int(i)):j for j,(e,i) in enumerate(zip(ep,ix))}
    early=np.flatnonzero(t[:,3]!=t[:,4])
    event=ix[early]+4
    keys=list(zip(ep[early],event))
    require(len(set(keys))==len(event)==686,'Expected all observed right gripper changes')
    def at(offset):
        return np.array([lookup.get((e,k+offset),-1) for e,k in keys])
    far,late,end=at(-12),at(4),at(12)
    require(min(far.min(),late.min(),end.min())>=0,'Missing paired observation')
    require(np.array_equal(data['target'][far,8:],data['target'][early,:8]),'Early overlap')
    require(np.array_equal(data['target'][early,8:],data['target'][late,:8]),'Late overlap')
    require(np.array_equal(data['target'][late,8:],data['target'][end,:8]),'End overlap')
    require(len(np.flatnonzero(t[:,11]!=t[:,12]))==len(event),'Offset consistency')
    stable=(t[early,4:9]==t[early,4:5]).all(1)&(t[late,:9]==t[early,4:5]).all(1)
    isolated=stable&(t[far,:12]==t[far,11:12]).all(1)
    return dict(far=far,early=early,late=late,end=end,onset=at(0),event=event,episode=ep[early],
                stable=stable,isolated=isolated,phase=data['phase'][early,4],uncertain=data['uncertain'][early,4],
                closed=t[early,4])


def tables(data,code,idx):
    t=data['target'][:,:,22]>0
    p=code[:,:,22]>0
    far,early,late,end=[idx[k] for k in ('far','early','late','end')]
    closed=idx['closed']
    sign=2*closed.astype(float)-1
    mark=data['jaw'][:,1]
    dx=sign*(mark[late]-mark[early])
    z=dict(pre_correct=p[early,3]==t[early,3],
           event_far_correct=p[far,12]==closed,event_correct=p[early,4]==closed,
           exact=(p[early,3]!=closed)&(p[early,4]==closed),
           same_plus4_correct=p[early,8]==t[late,0],fresh_plus4_correct=p[late,0]==t[late,0],
           fresh_plus12_correct=p[end,0]==t[end,0],same_plus12_correct=p[late,8]==t[end,0],
           plus4_sign_changed=p[early,8]!=p[late,0],jaw_correct_direction=dx>0)
    vals=dict(jaw_before=mark[early],jaw_after=mark[late],jaw_at_12=mark[end],
              jaw_signed_difference=dx,early_event_signed_confidence=code[early,4,22]*sign,
              fresh_signed_confidence=code[late,0,22]*sign)
    masks={'all':np.ones(len(early),bool),'stable':idx['stable'],'isolated':idx['isolated'],
           'quick_reversal':~idx['stable'],'stable_less_ambiguous':idx['stable']&~idx['uncertain']}
    for s,k in enumerate(PHASES):masks[k]=idx['stable']&(idx['phase']==s)
    table=[]
    for group,use in masks.items():
        for name,changed in [('both',np.ones(len(early),bool)),('open',~closed),('close',closed)]:
            v=use&changed
            if not v.any():continue
            select=v&(idx['onset']>=0)
            row=dict(group=group,direction=name,events=int(v.sum()),episodes=len(np.unique(idx['episode'][v])),
                     onset_observations=int(select.sum()),onset_correct=mean(p[idx['onset'][select],0]==closed[select]),
                     onset_jaw_median=float(np.median(mark[idx['onset'][select]])) if select.any() else None)
            row.update({k:mean(y[v]) for k,y in z.items()})
            row.update({k+'_median':float(np.median(y[v])) for k,y in vals.items()})
            table.append(row)
    return table


def verify(data,idx):
    tests=tables(data,data['target'],idx)
    for row in tests:
        require(all(row[x]==1 for x in ('exact','pre_correct','event_correct','same_plus4_correct',
            'fresh_plus4_correct','same_plus12_correct','fresh_plus12_correct')),'Reference mismatch')
        require(row['plus4_sign_changed']==0,'Reference agreement')
    bad=data['target'].copy()
    bad[idx['early'],8,22]*=-1
    changed=tables(data,bad,idx)[0]
    require(changed['fresh_plus4_correct']==1 and changed['same_plus4_correct']==0 and
            changed['plus4_sign_changed']==1,'Matched perturbation')
    print('Paired event preflight passed',len(idx['early']),int(idx['stable'].sum()),int(idx['isolated'].sum()))


def report(result):
    lines=['# Gripper initiation and refreshed observation accuracy','',
        'All 686 distinct right-gripper changes in 49 development demonstrations have observation windows at −12, −4, +4 and +12 ticks. The stable subset excludes an additional reversal within the next 12 ticks. The isolated subset also excludes a previous change in the preceding 11 ticks. The stage breakdown uses stable events and retrospective stage boundaries.','',
        'The exact column asks whether the forecast at −4 switches to the demonstrated sign precisely at the event. State accuracy at +4 compares two forecasts of the same command, one from the −4 observation and one using a refreshed +4 observation. The latter may already show the physical response to the demonstration command. Their difference is descriptive. It cannot isolate the effect of the jaw, image history or prediction horizon. None of these measurements establishes autonomous initiation.','',
        '| Model | Direction | Stable events | Exact % | At event % | At +4 from −4 % | At +4 from +4 % | At +12 from +12 % |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for trial,x in result.items():
        for r in x['rows']:
            if r['group']!='stable' or r['direction']=='both':continue
            cells=[x['name'],r['direction'],str(r['events'])]+[f'{100*r[k]:.1f}' for k in
                ('exact','event_correct','same_plus4_correct','fresh_plus4_correct','fresh_plus12_correct')]
            lines.append('| '+' | '.join(cells)+' |')
    lines+=['','## Demonstrated right-jaw angles','',
        '| Change | Median at −4 rad | Median at +4 rad | Median at +12 rad | Median signed change rad |',
        '|---|---:|---:|---:|---:|']
    for r in next(iter(result.values()))['rows']:
        if r['group']!='stable' or r['direction']=='both':continue
        lines.append('| '+' | '.join([r['direction']]+[f'{r[k]:.3f}' for k in
            ('jaw_before_median','jaw_after_median','jaw_at_12_median','jaw_signed_difference_median')])+' |')
    lines+=['','A positive signed change means that the observed joint moved in the direction of the commanded change. '
            'CSV files report per-stage counts, uncertain labels, and the subset with an observation exactly on the event.']
    return '\n'.join(lines)+'\n'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('job',type=int)
    p.add_argument('--layout',choices=('original','extended'),default='original')
    p.add_argument('--input',type=Path,default=Path('out/recheck/night-generalist-dev'))
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    data,_=build(args.layout)
    idx=index(data)
    if args.check:verify(data,idx)
    root=(OUT if args.layout=='original' else OUT/args.layout)/str(args.job)
    result={}
    for f in sorted((args.input/str(args.job)).glob('*/predictions.npz')):
        ref=f.parent/'summary.json'
        if not ref.exists():continue
        code=load(f,data)
        rows=tables(data,code,idx)
        name=json.loads(ref.read_text())['name']
        key=f.parent.name
        result[key]=dict(name=name,source=str(f),rows=rows)
        atomic(root/key/'events.csv',csv_report(rows))
    require(result,'No complete prediction files')
    save(root/'events.json',result)
    atomic(root/'events.md',report(result))
    print(root/'events.md',len(result))


if __name__=='__main__':
    main()

