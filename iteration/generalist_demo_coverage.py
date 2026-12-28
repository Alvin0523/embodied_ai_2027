"""Measure how frequently a closure ordinal differs from a sustained post-release label.

The old labels are weak proxies. This reads only the train subset and keeps
duration and delay results in source frames to avoid assuming simulator rates.
"""
import json
from pathlib import Path
import numpy as np

ROOT=Path('out/galbot-live/validated')
OUT=Path('out/recheck/generalist-demo')
CACHE=Path('out/finish/cache')


def collect(ep):
    path=CACHE/f'{ep:03d}.npz'
    if not path.exists():
        return None
    with np.load(path) as z:
        assert not bool(z['dev'])
        r,u,v,ix,y,q=[z[k] for k in ('r','u','v','ix','y','raw')]
    r,u,v=map(int,(r,u,v))
    # Recover every command including short retries between the first release
    # and the sustained post-release close from overlapping 16-frame windows.
    values=np.full(u-r,np.nan)
    for i in np.flatnonzero((ix>=r)&(ix<u)):
        k=int(ix[i]-r)
        size=min(16,len(values)-k)
        values[k:k+size]=y[i,:size,15]
    assert np.isfinite(values).all()
    edges=np.flatnonzero(np.diff(np.r_[False,values<0,False])).reshape(-1,2)
    j=np.flatnonzero((ix>=u)&(ix<u+100)&(q[:,69]>1.1))
    loaded=int(ix[j[0]]-u) if len(j) else None
    return dict(episode=ep,release=r,sustained_label=u,duration=v-u,
                intervening_pulses=(edges+r).tolist(),first_observed_jaw_gt_1_1=loaded)


def main():
    ids=[int(p.stem) for p in sorted(ROOT.glob('???.json')) if json.loads(p.read_text())['split']=='train']
    rows=[r for i in ids if (r:=collect(i)) is not None]
    count=sum(bool(r['intervening_pulses']) for r in rows)
    times=[r['first_observed_jaw_gt_1_1'] for r in rows if r['first_observed_jaw_gt_1_1'] is not None]
    result=dict(total_train=len(ids),eligible_cached=len(rows),with_intervening_close=count,
                jaw_1_1_observed_within_100_frames=len(times),jaw_1_1_frames_p10_p50_p90=np.percentile(times,[10,50,90]).tolist(),
                note='Eligibility means the old weak finish label exists. A transient jaw command does not establish a failed pickup. Jaw readings are measured every fourth frame, referenced to a sustained close command, and do not establish a successful grasp.')
    print(result,next(r for r in rows if r['episode']==349),flush=True)
    result['episodes']=rows
    (OUT/'train-coverage.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
