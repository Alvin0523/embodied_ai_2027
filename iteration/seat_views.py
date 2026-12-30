"""Offline view study. Controller crops use the last visible rim estimate and public sensors.
The score field is used exclusively for evaluation labels. No simulator states enter the features.
"""
from wipe_next import S,st,done,read,placed,atomic,O,stamp
from tray_geometry import camera,pixels,rectify,border
from pathlib import Path
import numpy as np,cv2,json
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
ROOT=Path('out/recheck/seat-views')
def sample(p):
    v=read(p); t=v['release_tick']; key=v['stage'][-3:]+'-'+str(v['k'])
    z=p.parent
    row=dict(key=key,seed=v['scene_seed'],release=t/50.,credit=v['scores'].get('3_part_in_box_stable'),valid=bool(placed(v)),ready=False)
    if not (z/'rim.npy').exists():return row
    rim=np.load(z/'rim.npy')
    if not len(rim):return row
    center=rim[-1,1:3]
    with np.load(z/'robot.npz') as rec:q=rec['q'];g=rec['g'][:,1]
    cams=('first_person','right_hand')
    streams=[cv2.VideoCapture(str(next(z.rglob(cam+'_camera_rgb.mp4')))) for cam in cams]
    start=t-4
    for stream in streams:stream.set(1,start)
    frames=[];phi=None
    try:
        for tick in range(start,min(t+161,len(q)*4-1)):
            if not all(v.grab() for v in streams):break
            if tick!=start and (tick-t not in (0,40,60,80,100,120,140,160)):continue
            images=[v.retrieve()[1] for v in streams]
            if any(im is None for im in images):break
            head=cv2.resize(images[0],(640,480),interpolation=cv2.INTER_AREA)
            wrist=cv2.resize(images[1],(224,224),interpolation=cv2.INTER_AREA)
            c=camera(q[tick//4])
            if phi is None:
                br=border(rectify(head[:,:,::-1],c))
                phi=float(np.arctan2(br[1][1],br[1][0])) if br is not None else 0.
            u=np.array([np.cos(phi),np.sin(phi)]);w=np.array([-u[1],u[0]])
            h=np.arange(-112,112,dtype='f')/470.
            xy=center-h[:,None,None]*u-h[None,:,None]*w
            maps=pixels(c,np.concatenate((xy,np.full((*xy.shape[:2],1),.815)),axis=2))
            crop=cv2.remap(head,maps.astype('f'),None,cv2.INTER_LINEAR)
            frames.append((head,wrist,crop,maps[112,112],tick-t,g[tick//4]))
    finally:
        for stream in streams:stream.release()
    if len(frames)>0:
        dst=ROOT/(key+'.npz')
        np.savez(dst,**{n:np.array(a) for n,a in zip(('head','wrist','crop','pixel','tick','grip'),zip(*frames))})
        row['ready']=bool(frames[-1][4]>=100)
        row['last']=frames[-1][4]
    return row
def main():
    paths=[next((S/st(i)).glob(f'{k}-*/summary.json')) for i in range(14,56) for k,v in sorted(done(st(i)).items()) if v.get('release_tick') is not None and not v.get('assisted')]
    with ThreadPoolExecutor(2) as pool:rows=list(pool.map(sample,paths))
    atomic(ROOT/'index.json',json.dumps(rows,indent=2))
    print(stamp(),len(rows),sum(r['ready'] for r in rows))
    tiles=[]
    for r in rows:
        if not r['ready']:continue
        with np.load(ROOT/(r['key']+'.npz')) as a:
            j=int(np.where(a['tick']==100)[0][0])
            crop=a['crop'][j];wrist=a['wrist'][j]
            im=cv2.resize(np.hstack([crop,wrist]),(294,147))
            lab=np.full((26,294,3),30,np.uint8)
            cv2.putText(lab,r['key']+'   '+str(r['seed'])+'  '+('seated' if r['valid'] else 'miss'),(7,19),0,.52,(130,242,142) if r['valid'] else (125,175,240),1,cv2.LINE_AA)
            tiles.append(np.vstack([lab,im]))
    while len(tiles)%4:tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(O/'GalBot-rim-patches.jpg'),np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]))
if __name__=='__main__':main()
