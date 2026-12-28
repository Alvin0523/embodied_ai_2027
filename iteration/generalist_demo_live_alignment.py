"""Apply the same wrist-motion test to archived 50 Hz development videos."""
from pathlib import Path
import json
import numpy as np
import av
from generalist_demo_clock import OUT,read


def compare(r):
    root=Path(r['source'])
    manifest=next((root/'run').glob('episodes/*/env_0000/episode_000000/manifest.json'))
    meta=read(manifest)
    k=r['tick']
    frames=[]
    with av.open(str(manifest.parent/'right_hand_camera_rgb.mp4')) as src:
        stream=src.streams.video[0]
        assert stream.average_rate==50 and meta['videos']['right_hand_camera_rgb']['frames']==meta['recorded_steps']+1
        assert abs(float(stream.duration*stream.time_base*50)-meta['recorded_steps']-1)<.001
        stream.thread_count=1
        src.seek(int((k-8)/(50*stream.time_base)),stream=stream,backward=True)
        for f in src.decode(video=0):
            t=f.pts*stream.time_base*50
            if t<k-8:continue
            if t>k+20:break
            assert t==k-8+len(frames)
            image=f.to_ndarray(format='gray')
            assert image.shape==(224,224)
            frames.append(image[108:158,35:195].astype(float))
    assert len(frames)==29
    motion=np.abs(np.diff(np.stack(frames),axis=0)).mean(axis=(1,2))
    base=float(np.median(motion[:7]))
    peak=float(np.percentile(motion[8:20],85))
    usable=peak>=3 and peak>=base*3
    offsets=[]
    for level in [.15,.25,.35]:
        active=motion>base+level*(peak-base)
        on=np.flatnonzero(active[:-1]&active[1:])
        offsets.append(int(on[0]-7) if len(on) else None)
    return dict(path=str(root),tick=k,usable=usable,onsets=offsets,delta=np.round(motion,3).tolist())


if __name__=='__main__':
    rows=[compare(r) for r in read(OUT/'physical-clock.json')['references']]
    print([(r['usable'],r['onsets']) for r in rows])
    (OUT/'live-wrist-alignment.json').write_text(json.dumps(dict(
        method='Same optical-onset contrast threshold and pixel region as generalist_demo_alignment. Tick zero is a reset frame. Joint history in these archives was logged every four ticks, so this test compares optical onset to the commanded edge only.',rows=rows),indent=2))
