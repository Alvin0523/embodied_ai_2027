"""Ordered contact check on held-out teaching traces. No prior label enters features.

The release check starts on the first tick after the supplied replacement
close. It can run online by retaining the first pickup height and the maximum
height reached during the current carry. The scene target is not an input.
"""
import json
import numpy as np
import torch
from frontier_late_cache import O, split_ids


def trajectory(row):
    # Query every 80ms (4 simulator control steps) with floor-only mapping to
    # the demonstration clock. Only prefix evidence is accumulated.
    start=row['i']+1
    ticks=start+(np.arange(row['j']-start+1)*12)//5
    ticks=ticks[ticks<=row['j']]
    pose=row['x'][ticks-row['v']-1].numpy()
    z=pose[:,3]
    peak=np.maximum.accumulate(z)
    return ticks, np.column_stack([peak-z[0],peak-z,pose[:,2],pose[:,4],
                                   pose[:,9],pose[:,0],pose[:,1]])


def calibrate(train):
    events=np.stack([trajectory(r)[1][-1] for r in train])
    low,high=np.percentile(events,[5,95],axis=0)
    return dict(min_lift=low[0],min_descent=low[1],low_z=low[2],high_z=high[2],
                max_step_100ms=high[3],max_base_command=high[4])


def candidates(x,c):
    rise,fall,dz,motion,base,finger,xy=x.T
    transferred=(rise>=c['min_lift'])&(fall>=c['min_descent'])
    near=(dz>=c['low_z'])&(dz<=c['high_z'])
    stopped=(base<=c['max_base_command'])&(motion<=c['max_step_100ms'])
    loaded=(finger>1.)&(finger<1.665)
    once=transferred & near & stopped & loaded
    repeat=np.zeros(len(once),dtype=bool)
    repeat[2:]=once[2:]&once[1:-1]&once[:-2]
    return dict(once=once,dwell=repeat,dwell_with_xy=repeat&(xy<=.05))


def review(rows,c):
    details=[]
    for r in rows:
        ticks,x=trajectory(r)
        assert len(x)>10
        flags=candidates(x,c)
        assert all(np.array_equal(v[:len(x)//2],candidates(x[:len(x)//2],c)[k])
                   for k,v in flags.items())
        entry=dict(episode=r['ep'])
        for k,mask in flags.items():
            idx=np.flatnonzero(mask)
            entry[k]=int(r['j']-ticks[idx[0]]) if len(idx) else None
        details.append(entry)
    result={}
    for k in ('once','dwell','dwell_with_xy'):
        leads=np.array([r[k] for r in details if r[k] is not None])
        result[k]=dict(n=len(rows),first4=int(sum(leads<=3)),early=int(sum(leads>3)),
                       within_400ms=int(sum(leads<=12)),early_over_1s=int(sum(leads>30)),
                       missing=len(rows)-len(leads),
                       median_lead_s=round(float(np.median(leads)/30),3) if len(leads) else None)
    return dict(counts=result,lead_frames=details)


def main():
    torch.set_num_threads(1)
    rows=torch.load(O/'geometry-windows.pt',weights_only=True,mmap=True,map_location='cpu')
    dev=[r for r in rows if r['dev']]
    allowed=[r for r in rows if not r['dev']]
    train=[r for i,r in enumerate(allowed) if i%10]
    calibration=allowed[::10]
    assert {r['ep'] for r in dev}==set(split_ids()) and len(dev)==44
    assert len(train)==617 and len(calibration)==69 and len({r['ep'] for r in rows})==730
    limits=calibrate(train)
    report=dict(limits=limits,calibration=review(calibration,limits),dev=review(dev,limits),
                scope='Thresholds are measured at the last eligible observation in 617 training '
                      'episodes, fifth or 95th percentile. Calibration and development are disjoint. '
                      'Finger load uses the existing range. Dwell needs three consecutive votes. '
                      'XY is an approximate 5 cm wrist-tip return test, not object placement. '
                      'Teacher forcing supplies an already correct grasp. No later actions count. '
                      'A near-event hit could precede a safe release. Timing is not a seating decision.')
    (O/'arrival.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(limits)
    for group in ('calibration','dev'):
        print(group,report[group]['counts'])


if __name__=='__main__':
    main()
