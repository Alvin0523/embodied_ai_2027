"""Test the frozen lateral slip signal on measured public robot logs."""
from pathlib import Path
import json
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation
from feedback_slide import lateral_slip,observation
from feedback_paired import H,read,O
from confirm_watch import atomic

def check():
    ok=np.array([(i*4,.282,-.16-i*.0006,1.154,True,True,True)for i in range(8)])
    assert lateral_slip(ok,1.15)
    assert not lateral_slip(ok[:-1],1.15)
    assert not lateral_slip(ok,1.154)
    assert not lateral_slip(ok,1.13)
    for i,j,val in ((3,0,8),(0,1,.2832),(5,2,-.16),(0,2,-.164),(7,3,np.nan),(5,4,0),(4,5,0),(7,6,0)):
        a=ok.copy()
        a[i,j]=val
        assert not lateral_slip(a,1.15),(i,j)
    print('Late lateral slip guards passed')

def trace(path):
    stats=read(path/'summary.json')
    if (stats.get('assisted') or stats.get('premature') or stats.get('unsupported')
        or not stats.get('verified_sponge') or not (path/'robot.npz').exists()):return
    h=read(path/'handoff.json')
    if h.get('press_retry'):return
    events=h.get('wiped')or[]
    dwell=next((a['tick']for a in events if a['phase']=='dwell'),None)
    if dwell is None:return
    wall=next((a['tick']for a in events if a['phase']=='wall' and a['tick']<=dwell),None)
    if wall is None:return
    g={a['tick']:a for a in h['gate']}
    marks=range(dwell,dwell+29,4)
    if wall not in g or any(t not in g for t in marks):return
    with np.load(path/'robot.npz')as z:
        poses=z['p'][:,1]
        rot=z['r'][:,1]
        angles=z['g'][:,1]
        if (dwell+28)//4>=len(poses) or int(z['stride'])!=4:return
    tip=poses-.210*Rotation.from_quat(rot).as_matrix()[:,:,0]
    assert all(abs(angles[t//4]-g[t]['angle'])<.0002 for t in [wall,*marks])
    rows=[observation(g[t],tip[t//4])for t in marks]
    requested=lateral_slip(rows,g[wall]['angle'])
    idx=path.parent.name+'_'+path.name
    # Hold out all trials starting after the detector was specified, even
    # if the original campaign was submitted before this time.
    ev=next(path.glob('run/episodes/*/env_0000/episode_000000/events.jsonl'))
    dt=ev.parents[2].name
    import re
    match=re.search(r'(2026\d{4}T\d{6}Z)',dt)
    if not match:
        start=json.loads(ev.open().readline())['utc']
        dt=''.join(s for s in start.split('.')[0] if s.isdigit()or s=='T')+'Z'
    else:dt=match[1]
    assert len(dt)==16 and dt.startswith('2026')
    return dict(key=idx,start=stats['scene'],time=dt,correction=requested,
                contact=bool(stats['points']['4b_wipe_wall_x_pos']),wall=wall,dwell=dwell,
                delta_y=rows[-1][2]-rows[0][2],profile=path.parents[1].name)

def replay():
    out=H.parent/'field/slide-review'
    out.mkdir(parents=True,exist_ok=True)
    groups=defaultdict(list)
    for p in sorted(H.glob('*/*/*/summary.json')):
        if not p.parent.parent.name.isdigit() or int(p.parent.parent.name)<100000:continue
        dest=out/(p.parent.parent.name+'_'+p.parent.name+'.json')
        if dest.exists():
            r=read(dest)
        else:
            r=trace(p.parent)
            atomic(dest,json.dumps(r,indent=1))
        if not r:continue
        groups['new'if r['time']>'20261229T111935Z'else 'archive'].append(r)
    for name,rows in groups.items():
        miss=[a for a in rows if not a['contact']]
        good=[a for a in rows if a['contact']]
        print(name,len(rows),'detected',sum(r['correction']for r in miss),'of',len(miss),
              'false',sum(r['correction']for r in good),'of',len(good))
    atomic(O/'GalBot-slide-observations.json',json.dumps(groups,indent=1))

if __name__=='__main__':
    check()
    replay()
