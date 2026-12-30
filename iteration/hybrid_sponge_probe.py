"""Read-only saved-observation audit. Command history is a measurement comparator only."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from g1_world_codec import observe
from sponge_follow import detect,transform,arms,green
from sponge_wrist_axis import axis,wrap
from night_chain_angle_policy import AngleSeat
from tray_geometry import camera,plane,screen,world,pixels
from phase_advance import aligned

ROOT=Path('out/recheck')
DST=ROOT/'hybrid-sponge'
CASES=['evening/cross/94231/1','evening/cross/94231/4','evening/pickup/93685/9','evening/pickup/93685/0',
       'evening/extended/94294/1','evening/extended/94294/3','night-handoff/94394/3',
       'phase-advance/92912/3','phase-advance/92912/4','phase-advance/92912/5','phase-advance/92912/1','phase-advance/92912/6']
F=Path('out/finish')
def sensor(path):
    return cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
def frames(folder,begin,end):
    robot=dict(np.load(folder/'robot.npz'))
    stream=[sensor(next(folder.rglob(n+'_rgb.mp4'))) for n in ('first_person_camera','right_hand_camera')]
    try:
        for cap in stream:cap.set(cv2.CAP_PROP_POS_FRAMES,begin)
        for t in range(begin,min(end,len(robot['q'])*4)):
            if not all(cap.grab()for cap in stream):break
            if t%4:continue
            ims=[cap.retrieve()[1][:,:,::-1].copy()for cap in stream]
            q,p,r,g=[robot[k][t//4] for k in ('q','p','r','g')]
            yield t,q,p,r,g,*ims
    finally:
        for cap in stream:cap.release()
def analyze(name):
    folder=ROOT/name
    meta=json.loads((folder/'summary.json').read_text())
    t0=meta.get('release')or meta['release_tick']
    commands=np.load(folder/'trace.npz')['cmd']
    steps=len(commands)
    closes=np.flatnonzero(commands[t0:,15]<0)+t0
    stop=closes[0] if len(closes)else None
    seat=AngleSeat();permit=None;counter=0;last=None;ready=0
    vision=[]
    mean=json.loads((ROOT/'intent-wipe/fit.json').read_text())['angle_rad']
    offset=np.load(F/'sponge-contact.npz')['offset']
    for t,q,p,r,g,im,wrist in frames(folder,t0+4,min(steps,stop+72 if stop else t0+520)):
        state,b=observe(q,p,r)
        direction=transform(q,arms[1])
        tip=direction[:3,3]+direction[:3,:3]@offset
        projected=detect(im,q)
        if projected is not None:
            xy,yaw=projected
            control=b[:3,:3]@np.r_[xy,.79]+b[:3,3]
        else:
            xy=np.full(2,np.nan);yaw=np.nan;control=np.full(3,np.nan)
        if not permit:
            ok=seat.update(im,q,g[1],t-t0)
            z=cv2.resize(cv2.resize(im,(96,96),interpolation=cv2.INTER_AREA),(64,64),interpolation=cv2.INTER_AREA)[26:60,25:62].astype('f')
            delta=float(abs(last-z).mean()) if last is not None else 255.
            last=z
            counter=counter+1 if g[1]<.6 else 0
            ready=ready+1 if ok and counter>=12 and delta<6 else 0
            if ready>=4:permit=t
        sw=green(wrist);orient=axis(wrist)
        err=np.rad2deg(wrap(orient[0]-mean)) if orient else np.nan
        vision.append([t,*xy,yaw,*control[:2],*tip,*b[:3,3],*(sw if sw is not None else [0,0,0]),err,g[1],p[1,2]])
    rows=np.asarray(vision)
    np.savez(DST/(name.replace('/','-')+'.npz'),frames=rows,logs=np.asarray(seat.log))
    last=rows[(rows[:,0]>=t0+72)&(rows[:,0]<t0+140)]
    sel=last[np.isfinite(last[:,1])]
    obs=rows[rows[:,0]==stop] if stop is not None else rows[-1:]
    if len(obs):obs=obs[0]
    return [name,permit,stop, len(sel), np.nanmedian(sel[:,1:6],axis=0)if len(sel)else None,obs]
def main():
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=3)as pool:
        for name,permit,stop,n,early,obs in pool.map(analyze,CASES):
            print(name,permit,stop,n, None if early is None else early.round(3),np.round(obs[1:],3),flush=True)
if __name__=='__main__':main()
