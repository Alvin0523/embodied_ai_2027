"""Diagnostic of signed grip feedback in completed single-state policy trials."""
from pathlib import Path
import sys,json
import numpy as np
from generalist_demo_late_wire import ROOT,sha,emit
from generalist_demo_late_report import OUT

def rates(previous,edges,conflict,mask):
    n=int(mask.sum())
    if not n:return dict(queries=0)
    weak=(abs(previous)<.5)&mask
    departure=(abs(abs(previous)-1)>.20)&mask
    return dict(queries=n,weak_feedback=int(weak.sum()),off_binary=int(departure.sum()),
        weak_fraction=round(float(weak.sum()/n),4),off_fraction=round(float(departure.sum()/n),4),
        transitions=int(edges[mask].sum()),revoked=int(conflict[mask].sum()),
        switching_queries=int(edges[mask].any(1).sum()),
        switches_given_weak=int(edges[weak].any(1).sum()),switches_given_other=int(edges[mask&~weak].any(1).sum()))
def analyze(path):
    row=json.loads((path/'summary.json').read_text())
    assert row['assisted'] and row['issued_equals_prefix'] and row['readback']['passed']
    for filename in ('trace.npz','physical.npz'):assert sha(path/filename)==row['hashes'][filename]
    with np.load(path/'trace.npz',allow_pickle=False) as t,np.load(path/'physical.npz',allow_pickle=False) as data:
        forecast=t['chunks'][:,:,15]
        previous=t['prior'][:,15]
        a=data['issued'][:,15]
        q=data['gripper_pos'][:,1]
    assert np.array_equal(a,forecast[:,:4].reshape(-1))
    assert np.array_equal(previous[1:],a[3:-1:4]) and previous[0] in (-1.,1.)
    pred=forecast[:,:4]<0
    changes=pred!=np.column_stack((previous<0,pred[:,:3]))
    repeat=pred!=np.roll(forecast[:,4:8]<0,1,axis=0)
    conflict=repeat&changes
    valid=np.arange(len(previous))>0
    releases=np.flatnonzero(np.r_[previous[0],a[:-1]]<0)
    releases=releases[a[releases]>=0]
    summary=dict(index=int(path.name),variant=row['variant'],probe=row['probe'],episode=row['episode'],
        split=row['split'],all=rates(previous,changes,conflict,valid),first_open_tick=None)
    if len(releases):
        r=int(releases[0]);j=r//4
        history=[]
        for k in range(max(1,j-5),min(j+3,len(previous))):
            history.append(dict(tick=4*k+1,prior=round(float(previous[k]),4),joint=round(float(q[4*k]),4),
              forecast_previous=forecast[k-1,4:8].astype(float).round(4),issued=forecast[k,:4].astype(float).round(4)))
        summary.update(first_open_tick=r+1,open_command=float(a[r]),measured_angle_before_open=float(q[r]),
          previous_forecast=float(forecast[j-1,4+r%4]) if j else None,history=history,
          to_release=rates(previous,changes,conflict,valid&(np.arange(len(previous))<=j)))
    return summary
def main(job,study):
    p=ROOT.parent/study/job
    out=OUT/job;out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for s in sorted(p.glob('*/summary.json')):
        a=analyze(s.parent)
        rows.append(a)
        print(a['index'],a['probe'],a['variant'],a['episode'],'weak',a['all']['weak_fraction'],'off',a['all']['off_fraction'],
          'reversed',a['all']['revoked'],'of',a['all']['transitions'],'first open',a['first_open_tick'],
          'forecast->issued',round(float(a.get('previous_forecast') or 0),3),round(float(a.get('open_command',0)),3))
    emit(out/'grip-prior.json',dict(definition='Query prior right command from the preceding generated prefix. Exclude first restored-history query. Weak below absolute 0.5. Off binary if absolute distance to closest signed unit value exceeds 0.2. Revoked is a transition contradicting the previous forecast for that same tick.',cases=rows))
if __name__=='__main__':main(sys.argv[1],sys.argv[2])

