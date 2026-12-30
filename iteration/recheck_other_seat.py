"""Two offline confidence checks using the other tray, independent of sponge orientation."""
from wipe_next import *
from tray_geometry import camera,pixels,rectify,border,cv2,np
from seat_guard import Seated
from rim_anchor import OtherTray
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
def project(rgb,c,pos,angle):
    h=np.arange(-63,64,dtype='f')/350.
    u=np.array([np.cos(angle),np.sin(angle)])
    v=np.array([-u[1],u[0]])
    xy=pos-h[:,None,None]*u-h[None,:,None]*v
    maps=pixels(c,np.concatenate([xy,np.full((*xy.shape[:2],1),.83)],axis=2))
    patch=cv2.remap(rgb,maps.astype('f'),None,cv2.INTER_LINEAR)
    if np.mean(patch[20:-20,20:-20].sum(2)==0)>.08:return None
    return patch,pos,angle
def sample(row):
    c,k=row['id'].split('-');p=next((S/('guarded'+c)).glob(k+'-*/summary.json'))
    r=read(p);tick=r['release_tick'];gate=r.get('sponge_permit')
    with np.load(p.parent/'robot.npz') as d:q,g=d['q'],d['g'][:,1]
    cap=cv2.VideoCapture(str(next(p.parent.rglob('first_person_camera_rgb.mp4'))))
    cap.set(1,tick)
    lim=min(len(g)*4-1,gate if gate is not None else tick+800)
    modes=[Seated(),Seated()];anchor=OtherTray()
    counters=[0,0];first=[None,None];visible=[0,0]
    for t in range(tick,lim+1):
        if not cap.grab():break
        if t%4 or t-tick<20:continue
        ok,img=cap.retrieve()
        if not ok:break
        rgb=cv2.resize(img[:,:,::-1],(640,480),interpolation=cv2.INTER_AREA)
        a=camera(q[t//4]);rect=rectify(rgb,a);other=anchor.locate(rect)
        patch=None
        if other and other[1]>.37:
            _,u,v=border(rect)
            patch=project(rgb,a,other[0],float(np.arctan2(u[1],u[0])))
        for j,th in enumerate([.37,.54]):
            crop=patch if other and other[1]>th else None
            visible[j]+=int(crop is not None)
            counters[j]=counters[j]+1 if modes[j].vote(crop,g[t//4],t-tick) else 0
            if counters[j]>=4 and first[j] is None:first[j]=t/50
    cap.release()
    goal=row['valid']
    return dict(row,other_views=visible,other=first,invalid=[t is not None and (goal is None or t<goal) for t in first])
if __name__=='__main__':
    rows=read(O/'GalBot-seating-audit.json')
    with ThreadPoolExecutor(3) as pool:v=list(pool.map(sample,rows))
    n=sum(r['valid'] is not None for r in v)
    lines=['# Locating the box without the sponge landmark','',stamp()+' · [Original checks](GalBot-seating-audit.md) · [System](GalBot-final-plan.md)','',
        'Reuse the visual template for the occupied tray to locate the receiving box. The two confidence cutoffs come from the existing carry controller. Keep the original seat appearance and stability checks. Reuse the same recordings, durations and post-run labels. These are replayed detector decisions. The deployed policy has additional motion and withdrawal checks.','',
        '| Detection reference | Confirmed after stable packing | Premature or invalid |','|---|---|---|']
    for label,col,bad in [('Sponge','ready','early'),('Occupied tray','other','invalid')]:
        for j,th in enumerate(['original','rotated'] if col=='ready' else ['0.37','0.54']):
            good=sum(r[col][j] is not None and not r[bad][j] for r in v)
            early=sum(r[bad][j] for r in v)
            lines.append(f'| {label} · {th} | {good}/{n} | {early} |')
    lines+=['','| Trial | Seed | Box time | Views at 0.37 / 0.54 | First at 0.37 | First at 0.54 | Premature or invalid |','|---|---|---|---|---|---|---|']
    for r in v:lines.append('| '+' | '.join(map(str,[r['id'],r['seed'],r['valid'],' / '.join(map(str,r['other_views'])),*r['other'],any(r['invalid'])]))+' |')
    atomic(O/'GalBot-other-seat.md','\n'.join(lines)+'\n'); atomic(O/'GalBot-other-seat.json',json.dumps(v,indent=2))
    print('\n'.join(lines[6:12]+lines[-4:]),flush=True)
