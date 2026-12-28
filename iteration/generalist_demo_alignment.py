"""Estimate visible jaw onset against the measured release in archived wrist RGB.

The estimate treats the first sustained local movement as an optical onset.
It does not assume the rendering stack has zero latency merely because the
container and state indices agree.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import av
import numpy as np
import pyarrow.parquet as pq

from generalist_demo_clock import OUT,episodes,releases


def one(r):
    ep=r['episode']
    root=Path(r['path'])
    d=pq.read_table(next((root/'data').rglob('*.parquet')),columns=['observation.state','action'],use_threads=False)
    q=d['observation.state'].combine_chunks().values.to_numpy().reshape(-1,77)
    a=d['action'].combine_chunks().values.to_numpy().reshape(-1,20)
    events=releases(a,q[:,69],1)
    if not events:return
    event=events[0]
    k=event['tick']
    frames=[]
    with av.open(str(next((root/'videos/observation.images.right_hand_camera_rgb').rglob('*.mp4')))) as src:
        stream=src.streams.video[0]
        stream.thread_count=1
        src.seek(int((k-8)/(30*stream.time_base)),stream=stream,backward=True)
        for f in src.decode(video=0):
            t=f.pts*stream.time_base*30
            if t<k-8:continue
            if t>k+20:break
            assert t==k-8+len(frames)
            frames.append(f.to_ndarray(format='gray')[108:158,35:195].astype(float))
    if len(frames)!=29:return
    motion=np.abs(np.diff(np.stack(frames),axis=0)).mean(axis=(1,2))
    # motion[j+7] is the transition arriving at image k+j.
    base=float(np.median(motion[:7]))
    peak=float(np.percentile(motion[8:20],85))
    if peak<3 or peak<base*3:return
    offsets=[]
    for level in [.15,.25,.35]:
        active=motion>base+level*(peak-base)
        on=np.flatnonzero(active[:-1]&active[1:])
        if not len(on):return
        offsets.append(int(on[0]-7))
    return dict(ep=ep,release=k,measured_onset=event['onset'],image_onsets=offsets,
                mean_abs_frame_delta=np.round(motion,3).tolist(),
                jaw_positions=np.round(q[k-8:k+21,69].astype(float),4).tolist())


def main():
    train=episodes()
    chosen=train[::8]
    with ThreadPoolExecutor(4) as workers:
        result=[v for v in workers.map(one,chosen) if v and v['measured_onset'] is not None]
    summary=dict(candidate_train_episodes=len(chosen),usable=len(result),
                 optical_onsets=[dict(Counter(x['image_onsets'][j] for x in result)) for j in range(3)],
                 measured_onsets=dict(Counter(x['measured_onset'] for x in result)),
                 image_minus_measured=[dict(Counter(x['image_onsets'][j]-x['measured_onset'] for x in result)) for j in range(3)])
    print(summary,flush=True)
    (OUT/'wrist-alignment.json').write_text(json.dumps(dict(summary=summary,notes=[
        'Every eighth train episode. First steady loaded opening. Right wrist grayscale frame difference over rows 108:158, columns 35:195. Two consecutive changes above 15%, 25%, or 35% of the increase from background to the motion-window 85th percentile. Require 3-fold optical contrast and minimum 3 intensity points.',
        'Jaw onset = first measured right jaw opening >0.03 rad from the command edge. Object motion and occlusion can delay apparent optical onset. This is an empirical lag estimate, not a reason to shift targets or access a future frame.'],rows=result),indent=2))


if __name__=='__main__':
    main()
