"""Run the same optical onset test on isolated left-jaw reversals when present."""
import av
import json
import numpy as np
from pathlib import Path
import pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor

from generalist_demo_batch_lag import stats
from generalist_demo_clock import OUT,episodes


def inspect(r):
    root=Path(r['path'])
    batch=root.parent.name
    d=pq.read_table(next((root/'data').rglob('*.parquet')),columns=['observation.state','action'],use_threads=False)
    q=d['observation.state'].combine_chunks().values.to_numpy().reshape(-1,77)[:,65]
    a=d['action'].combine_chunks().values.to_numpy().reshape(-1,20)[:,14]
    edges=np.flatnonzero(np.diff(np.r_[False,a<0,False])).reshape(-1,2)
    if not len(edges):return
    # Use the first steady release after a substantial partial closure.
    use=[e for s,e in edges if e-s>=16 and e+21<len(a) and not (a[e:e+12]<0).any()
         and q[e]>.96 and abs(q[e]-q[e-4])<.05]
    if not use:return dict(batch=batch,episode=r['episode'],usable=False)
    k=int(use[0])
    measured=np.flatnonzero(q[k]-q[k:k+9]>.03)
    if not len(measured):return dict(batch=batch,episode=r['episode'],usable=False)
    frames=[]
    with av.open(str(next((root/'videos/observation.images.left_hand_camera_rgb').rglob('*.mp4')))) as src:
        stream=src.streams.video[0]
        stream.thread_count=1
        src.seek(int((k-8)/(30*stream.time_base)),stream=stream,backward=True)
        for f in src.decode(video=0):
            t=f.pts*stream.time_base*30
            if t<k-8:continue
            if t>k+20:break
            assert t==k-8+len(frames)
            frames.append(f.to_ndarray(format='gray')[108:158,35:195].astype(float))
    assert len(frames)==29
    motion=np.abs(np.diff(np.stack(frames),axis=0)).mean(axis=(1,2))
    base=float(np.median(motion[:7]))
    peak=float(np.percentile(motion[8:20],85))
    usable=peak>=3 and peak>=base*3
    offsets=[]
    for level in [.15,.25,.35]:
        active=motion>base+level*(peak-base)
        on=np.flatnonzero(active[:-1]&active[1:])
        if not len(on):usable=False
        offsets.append(int(on[0]-7) if len(on) else None)
    return dict(episode=r['episode'],batch=batch,usable=usable,tick=k,
                measured_onset=int(measured[0]),image_onsets=offsets)


if __name__=='__main__':
    train=episodes()
    with ThreadPoolExecutor(4) as workers:
        data=[x for x in workers.map(inspect,train) if x is not None]
    rows=[r for r in data if r['usable']]
    summary=dict(training=len(train),any_left_closure=len(data),all=stats(rows),
                 batch={k:stats([r for r in rows if r['batch']==k]) for k in sorted({r['batch'] for r in rows})})
    print(summary)
    (OUT/'left-wrist-alignment.json').write_text(json.dumps(dict(summary=summary,rows=data),indent=2))
