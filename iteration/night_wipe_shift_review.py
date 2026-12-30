"""Independent after-run checks on night-shift, reading actual video and traces."""
from pathlib import Path
import json,sys
import numpy as np
import cv2
import av

from phase_advance import green,aligned
from night_wipe_shift import observed
from night_wipe import read,fixture,plan
from night_wipe_clip import facts


def check(d):
    s,individual,_=facts(d)
    with np.load(d/'robot.npz') as z:
        p,q,r,g=[z[k] for k in ('p','q','r','g')]
    cmd=np.load(d/'trace.npz')['cmd']
    start=s['cut']//4
    folder,_,_,prefix,_=fixture(plan()[s['pair']])
    assert np.array_equal(prefix,cmd[:s['cut']])
    with np.load(folder/'robot.npz') as z:
        gap=float(np.linalg.norm(p[start]-z['p'][start]))
    assert gap<.001
    roots,frames,tips=observed(p,r,q)
    b=roots.mean(1)
    shift=np.linalg.norm(b[start:]-b[start],axis=1).max()
    assert abs(shift-s['max_displacement_m'])<1.e-5
    height=tips[:,1,2]
    low=min([v for v in (s['halt'],s['lost'],s['wall_start'],s['steps']) if v is not None])//4
    bottom=start+int(np.argmin(height[start:max(start+1,low)]))
    screen=np.load('out/finish/sponge-motion.npz')['screen']
    good=set()
    total=0
    with av.open(str(next(d.rglob('right_hand_camera_rgb.mp4')))) as video:
        stream=video.streams.video[0]
        stream.thread_count=2
        video.seek(int((s['cut']-4)/50/stream.time_base),stream=stream,backward=True)
        prev=None
        for f in video.decode(video=0):
            t=round(f.pts*stream.time_base*50)
            if t<s['cut']-4 or t%4 or t>=s['steps']:
                continue
            rgb=f.to_ndarray(format='rgb24')
            fresh=prev is not None and not np.array_equal(prev,rgb)
            prev=rgb
            if t>=s['cut']:
                total+=1
                if fresh and aligned(green(rgb),screen) and .85<g[t//4,1]<1.665:
                    good.add(t)
    assert total==(s['steps']-s['cut'])//4
    data={}
    for face,x in individual.items():
        if not x['event']:
            continue
        a,end=x['window']
        n=sum(t in good for t in range(a,end+1,4))
        data[face]=dict(time=x['event_s'],supported=n,verified=x['credited_while_held'] and n==13)
    rise=None
    supported=None
    if s['lift'] and s['cleared_at']:
        t,u=s['lift'],s['cleared_at']
        rise=round(float((height[u//4]-height[t//4])*1000),2)
        supported=all(j in good for j in range(t,u+4,4))
    return dict(assisted=True,trial=s['trial'],scene=s['scene'],adjust=s['adjust'],prefix_gap_mm=1000*gap,
        travel_mm=round(float(shift*1000),1),lowest_tip_mm=round(float(height[bottom]*1000),2),
        contact=s['contact'],lift=s['lift'],retracted=s['cleared_at'],lift_supported=supported,rise_mm=rise,
        wrist_support=len(good),updates=total,verified_faces=data,reason=s['reason'],halt=s['halt'],
        lost=s['lost'],phase=s['phase'],retained_at_end=all(t in good for t in range(s['steps']-48,s['steps'],4)))


if __name__=='__main__':
    cv2.setNumThreads(1)
    for i in sys.argv[1:]:
        d=Path('out/recheck/night-shift/94411')/str(int(i))
        result=check(d)
        print(result,flush=True)
        (Path('out/recheck/night-faces')/('audit-94411-'+i+'.json')).write_text(json.dumps(result,indent=2))
