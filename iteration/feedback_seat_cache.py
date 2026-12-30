"""Cache pre-decision sensor views. Source labels are kept in a separate manifest."""
import cv2,numpy as np,json,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from feedback_views import grasp_position,view
from g1_world_codec import observe
D=Path('out/recheck/dock/seating')
def read(p):return json.loads(p.read_text())
def gather():
    rows={}
    for key in ['confirm-external','confirm-replay']:
        for e in read(Path('out/recheck/hybrid-sponge')/(key+'.json')):
            rows[e['path']]=dict(group=key,path=e['path'],release=e['tick'],pack=e['pack'])
    for p in sorted(Path('out/recheck/hybrid').glob('*/*/*/summary.json')):
        s=read(p)
        if not s.get('release') or s.get('assisted') or s.get('premature'):continue
        name=p.parent.parent.parent.name
        group=next((w for w in ['panel','dock','gain','rail','seat','fresh'] if name.startswith(w+'-')),'prior')
        if str(p) in rows:continue
        # Older docking trials wrote the unshifted release in summary.json.
        # Recover the global observation index from accepted command edges.
        commands=np.load(p.with_name('trace.npz'))['cmd']
        release=s['release']
        if 'policy_release_tick' not in s:release+=s.get('dock_ticks',0)
        assert commands[release-1,15]<0<commands[release,15],p
        rows[str(p)]=dict(group=group,path=str(p),release=release,pack=s['events'].get('3_part_in_box_stable'))
    for row in rows.values():
        row['key']=hashlib.sha256((row['path']+('-global' if row['group']=='dock' else '')).encode()).hexdigest()[:15]
        s=read(Path(row['path']))
        row['scene']=s.get('scene',s.get('scene_seed',None))
        row['permit']=s.get('sponge_permit')
    return sorted(rows.values(),key=lambda r:r['group'] in ('prior','confirm-external','confirm-replay'))
def video(p,r,cam):
    cap=cv2.VideoCapture(str(next(p.rglob(cam+'_camera_rgb.mp4'))),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert cap.isOpened()
    cap.set(cv2.CAP_PROP_POS_FRAMES,r)
    return cap
def extract(r):
    dst=D/(r['key']+'.npz')
    if dst.exists():return 'ok'
    p=Path(r['path']).parent
    start=r['release']
    z=dict(np.load(p/'robot.npz'))
    if 'r' not in z or 'p' not in z:return 'missing'
    _,b=observe(z['q'],z['p'],z['r'])
    ref=grasp_position(z['q'][start//4],b[start//4])
    cams=[video(p,start,key) for key in ('first_person','right_hand')]
    images=[];hands=[];state=[]
    try:
        for i in range(245):
            if not all(c.grab() for c in cams):break
            if i%4:continue
            j=(start+i)//4
            if j>=len(b) or (r['permit'] and start+i>r['permit']):break
            im,hand=[cv2.cvtColor(c.retrieve()[1],cv2.COLOR_BGR2RGB) for c in cams]
            rect,palm,d=view(im,hand,z['q'][j],b[j],ref)
            images.append(rect);hands.append(palm);state.append([i,*d,z['g'][j,1]])
    finally:
        for cap in cams:cap.release()
    if not state:return 'empty'
    file=dst.with_suffix('.tmp.npz')
    np.savez(file,ortho=images,hand=hands,state=state,ref=ref)
    file.replace(dst)
    return 'new'
if __name__=='__main__':
    cv2.setNumThreads(1)
    D.mkdir(exist_ok=True,parents=True)
    cases=gather()
    (D/'list.json').write_text(json.dumps(cases,indent=2))
    print('start',len(cases))
    with ThreadPoolExecutor(max_workers=2) as ex:
        for i,(status,r) in enumerate(zip(ex.map(extract,cases),cases)):
            if i%8==0 or status not in ('ok','new'):print(i,status,r['path'],flush=True)
    print('complete')
