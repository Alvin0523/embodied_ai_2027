"""Matched raw right-gripper forecasts around demonstration command changes.

Purely descriptive. No thresholds or intervention are proposed for execution.
"""
from pathlib import Path
import argparse
import numpy as np
import torch
from generalist_demo_devplus import ROOT,blocks,reference,require,read,sha,signature
from generalist_demo_segments import load,save,atomic,csv_report


def matched(d):
    z=d['target'][:,:,22]>0
    before=d['prior'][:,22]>0
    avail=d['ix']>0
    event=(z[:,:4]==before[:,None]).all(1)&(z[:,4:]!=before[:,None]).all(1)&avail
    quiet=(z==before[:,None]).all(1)&avail
    records=[]
    for i in np.flatnonzero(event):
        dist=np.abs(d['ix']-d['ix'][i])
        jaw=np.abs(d['jaw'][:,1]-d['jaw'][i,1])
        eligible=np.flatnonzero(quiet&(before==before[i])&(dist>16)&(d['episode']==d['episode'][i])
                  &(d['phase'][:,0]==d['phase'][i,0])&(jaw<=.10))
        if not len(eligible):continue
        j=eligible[dist[eligible].argmin()]
        records.append((int(i),int(j)))
    q=np.array(records)
    require(len(q)>0 and not np.any(q[:,0]==q[:,1]),'No controls')
    return q


def test(d,pairs):
    ideal=calculate(d,d['target'],pairs)
    for r in ideal:
        if r['h']==4:
            require(r['pair_win_rate']==1 and r['event_correct']==1 and r['quiet_false']==0,'Matched sign check')


def calculate(d,code,pairs):
    out=[]
    for name,sign in (('close',1),('open',-1)):
        i,j=pairs[d['target'][pairs[:,0],4,22]*sign>0].T
        a,b=sign*code[i,:,22],sign*code[j,:,22]
        for h in (0,3,4,8,15):
            x=a[:,h]
            y=b[:,h]
            diff=x-y
            out.append(dict(direction=name,h=h,events=len(i),episodes=len(np.unique(d['episode'][i])),
                unique_controls=len(np.unique(j)),median_event=float(np.median(x)),median_quiet=float(np.median(y)),
                median_advantage=float(np.median(diff)),pair_win_rate=float(((diff>0)+.5*(diff==0)).mean()),
                event_correct=float(((code[i,h,22]>0)==(sign==1)).mean()),
                quiet_false=float(((code[j,h,22]>0)==(sign==1)).mean())))
    return out


def report(job,d,q,pairs):
    folder=ROOT/job.name
    lines=['# Matched right-gripper forecasts','',
        'Each event is forecast four ticks in advance. Its comparison is the closest sampled query from the same episode and approximate segment, with the same prior gripper sign and a measured jaw angle within 0.10 rad. Starts must be more than 16 ticks apart. The demonstration holds the original sign for the entire comparison window. Reference signs around the event are stable throughout the forecast except for the change at offset 4. A comparison can be reused.','',
        'Scores are the original continuous model output, oriented positively toward the new command. A win means the event score is more favorable to changing than the comparison score. Ties count as half. These matched associations do not isolate any input modality. They do not imply a new threshold should be applied.','',
        '| Model | Change | Pairs | Comparison starts | Event median | Comparison median | Pair wins % | Correct event sign % |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    result={}
    for f in sorted(job.glob('*/predictions.npz')):
        s=f.parent/'summary.json'
        if not s.exists():continue
        raw=read(s)
        require(raw['signature']==signature(q) and raw['predictions_sha256']==sha(f),'Changed predictions')
        code=load(f,d)
        rows=calculate(d,code,pairs)
        key=f.parent.name
        atomic(folder/key/'signal.csv',csv_report(rows))
        result[key]=dict(name=raw['name'],rows=rows)
        for r in rows:
            if r['h']!=4:continue
            lines.append(f"| {raw['name']} | {r['direction']} | {r['events']} | {r['unique_controls']} | {r['median_event']:.3f} | {r['median_quiet']:.3f} | {r['pair_win_rate']*100:.1f} | {r['event_correct']*100:.1f} |")
    require(result,'No completed models')
    save(folder/'signal.json',result)
    atomic(folder/'signal.md','\n'.join(lines)+'\n')
    print(folder/'signal.md',flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('job',nargs='+',type=Path)
    args=a.parse_args()
    torch.set_num_threads(1)
    b,q=blocks(complete=True)
    data,_=reference(b,q)
    pairs=matched(data)
    test(data,pairs)
    for job in args.job:report(job,data,q,pairs)

