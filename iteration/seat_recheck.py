"""Audit the two projections on identical recorded inputs, before running any new sim."""
from seat_guard import Seated,np,cv2,F
from pathlib import Path
import json,concurrent.futures
cv2.setNumThreads(1)
def check(p):
    r=json.loads(p.read_text());t=r['release_tick']
    if not t:return
    with np.load(p.parent/'robot.npz') as data:q,g=data['q'],data['g'][:,1]
    v=cv2.VideoCapture(str(next(p.parent.rglob('first_person_camera_rgb.mp4'))))
    v.set(1,t)
    gates=[Seated(False),Seated(True)]
    allow=[None,None];consecutive=[0,0]
    for j in range(t,min(t+200,4*len(q),(r.get('permit' if r.get('assisted') else 'sponge_permit') or t+196)+4)):
        if not v.grab():break
        if (j-t)<20 or j%4:continue
        x=v.retrieve()[1][:,:,::-1]
        for i,m in enumerate(gates):
            valid=m.update(x,q[j//4],g[j//4],j-t)
            consecutive[i]=consecutive[i]+1 if valid else 0
            if consecutive[i]>=4 and allow[i] is None:allow[i]=j/50
        if all(allow):break
    v.release()
    box=r['scores'].get('3_part_in_box_stable')
    return dict(trial=p.parent.name,stable=box,original=allow[0],rotated=allow[1],
        early=allow[1] is not None and (box is None or box>allow[1]))
if __name__=='__main__':
    paths=sorted((F/'assisted').glob('a[2347]-*/summary.json'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        rows=[v for v in pool.map(check,paths) if v is not None]
    for v in rows:
        if v['early'] or v['original']!=v['rotated'] or v['trial'].startswith('a7'):print(v)
    print('total, negative, early',len(rows),sum(v['stable'] is None for v in rows),sum(v['early'] for v in rows))
    (F/'seat-rotation.json').write_text(json.dumps(rows,indent=2))
