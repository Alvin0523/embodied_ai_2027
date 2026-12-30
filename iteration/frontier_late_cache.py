"""Build causal audit windows from the allowed development list and completed previews.

Outcome timing determines audit windows only. Never expose IDs, audit group,
offsets, scores or privileged poses to a network or threshold function.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import av
import cv2
import numpy as np

R = Path('out/recheck')
O = R/'frontier-late'
S = Path('out/approach-study/confirm')
cv2.setNumThreads(1)


def read(p):
    return json.loads(p.read_text())


def split_ids():
    ids=read(R/'results/closure-0.json')['ids']
    assert len(set(ids))==len(ids)==44
    assert ids==read(R/'results/closure-1.json')['ids']
    return ids


def cases():
    for ep in split_ids():
        d=read(Path('out/galbot-live/validated')/f'{ep:03d}.json')
        assert d['split']=='dev' and int(d['episode'])==ep and d['fps']==30
        path=next((Path(d['path'])/'videos/observation.images.first_person_camera_rgb').rglob('*.mp4'))
        yield ('demo_end',str(ep),path,int(d['frames'])-43,30,3)
    seen=set()
    for item in read(R/'results/boundary-0.json')['details']:
        p=S/f"guardedC{item['batch']}"/item['trial']
        v=read(p/'summary.json')
        seen.add(v['scene_seed'])
        tick=round(v['scores']['1a_lid_lifted_1cm']*50)
        yield ('opening',str(p),next(p.rglob('first_person_camera_rgb.mp4')),tick+1,50,4)
    # Additional disjoint opening examples. One preview per scene, selected
    # deterministically before any model inference, with no threshold tuning.
    for n in range(57,69):
        for file in sorted((S/f'guardedC{n}').glob('*/summary.json')):
            v=read(file)
            lifted=v['scores'].get('1a_lid_lifted_1cm')
            stable=v['scores'].get('1b_lid_stable_open')
            if lifted is None or stable is None or v['scene_seed'] in seen:
                continue
            tick=round(lifted*50)
            if (tick+53)/50>=stable:
                continue
            seen.add(v['scene_seed'])
            yield ('extra_opening',str(file.parent),next(file.parent.rglob('first_person_camera_rgb.mp4')),
                   tick+1,50,4)


def frames(item):
    group,key,path,start,fps,stride=item
    times=start+np.arange(14)*stride
    gray,full=[],[]
    with av.open(str(path)) as v:
        stream=v.streams.video[0]
        stream.thread_count=1
        v.seek(int(start/(fps*stream.time_base)),stream=stream,backward=True)
        for frame in v.decode(video=0):
            t=round(float(frame.pts*stream.time_base)*fps)
            if t in times:
                im=frame.to_ndarray(format='rgb24')
                # Match the exact two resizes used in the prior frozen CNN study.
                crop=cv2.resize(im,(96,96),interpolation=cv2.INTER_AREA)
                gray.append(cv2.resize(cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY),
                                       (64,48),interpolation=cv2.INTER_AREA))
                full.append(cv2.resize(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),
                                       (256,192),interpolation=cv2.INTER_AREA))
            if t>=times[-1]:
                break
    assert len(gray)==14, (group,key,len(gray))
    return group,key,gray,full


def main():
    O.mkdir(exist_ok=True)
    items=list(cases())
    with ThreadPoolExecutor(max_workers=2) as pool:
        samples=list(pool.map(frames,items))
    groups,keys,gray,full=map(np.asarray,zip(*samples))
    np.savez_compressed(O/'windows.npz',groups=groups,keys=keys,gray=gray,full=full)
    imgs=[]
    for g in ('demo_end','opening','extra_opening'):
        indices=np.where(groups==g)[0]
        print(g,len(indices))
        for j in indices[:3]:
            imgs.append(np.hstack([full[j,t] for t in (0,6,13)]))
    assert cv2.imwrite(str(O/'window-check.jpg'),np.vstack(imgs))


if __name__=='__main__':
    main()
