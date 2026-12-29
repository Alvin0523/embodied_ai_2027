"""Offline release geometry audit. Results are read only after predicting each scene."""
from pathlib import Path
import json
from night_chain_geometry import *
from tray_geometry import locate
ROOT=Path('out/recheck/night-chain')
def evening():
    for f in sorted(Path('out/recheck/evening').glob('*/*/*/summary.json')):
        r=json.loads(f.read_text())
        if not r.get('release') or not f.with_name('robot.npz').exists():continue
        yield f,r['scene'],r['release'],bool(r['events'].get('3_part_in_box_stable'))
def archive():
    for f in sorted(Path('out/approach-study/confirm').glob('guardedC*/*/summary.json')):
        r=json.loads(f.read_text())
        if not r.get('release_tick') or not f.with_name('robot.npz').exists():continue
        yield f,r['scene_seed'],r['release_tick'],bool(r['scores'].get('3_part_in_box_stable'))
def frames(f,t,indices):
    z=np.load(f.with_name('robot.npz'))
    cap=cv2.VideoCapture(str(next(f.parent.rglob('first_person_camera_rgb.mp4'))),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    cap.set(cv2.CAP_PROP_POS_FRAMES,t+min(indices))
    try:
        for k in range(min(indices),max(indices)+1):
            if not cap.grab():break
            if k not in indices:continue
            ok,im=cap.retrieve()
            if not ok:break
            if (t+k)//4>=len(z["q"]):break
            q=z['q'][(t+k)//4]
            yield k,q,cv2.resize(im,(640,480),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
    finally:cap.release()
def test():
    cv2.setNumThreads(1)
    seen=[]
    off=np.load('out/finish/rim-fit.npz')['offset']
    for f,s,t,ok in evening():
        print(s,ok)
        row=[]
        for k,q,rgb in frames(f,t,[-20,-8,0,60,120]):
            c=camera(q);w=transform(q,arms[1]);part=w[:3,3]+w[:3,:3]@off
            top=rectify(rgb,c);rim=locate(top,True)
            out=rectify(rgb,c,np.clip(part[2]-.025,.81,.88) if k<=0 else .81)
            guess=screen(part[:2]);j,r,score=ring(out,guess)
            if rim is not None:
                v=screen(rim[0]);tray,e=desk(top,v,rim[1])
                print(k,(guess-v).round(1),(j-v).round(1),(j-tray).round(1),round(score,2),round(e,2),r)
                cv2.drawMarker(out,tuple(v.astype(int)),(0,255,0),cv2.MARKER_CROSS,10)
                cv2.drawMarker(out,tuple(tray.astype(int)),(0,0,255),cv2.MARKER_CROSS,10)
            cv2.circle(out,tuple(j),r,(255,0,0))
            row.append(out[106:320,198:434,::-1].copy())
        seen.append(np.hstack(row))
    cv2.imwrite(str(ROOT/'rings.jpg'),np.vstack(seen))
if __name__=='__main__':test()

def sample(rgb,q,pre,off):
    c=camera(q)
    top=rectify(rgb,c)
    rim=locate(top,True)
    if rim is None:return None
    w=transform(q,arms[1])
    part=w[:3,3]+w[:3,:3]@off
    v=screen(rim[0])
    tray,e=desk(top,v,rim[1])
    guess=screen(part[:2])
    j,r,score=ring(rectify(rgb,c,np.clip(part[2]-.025,.81,.88) if pre else .81),guess if pre else tray)
    u=np.array([np.cos(rim[1]),np.sin(rim[1])]);M=np.array([u,[-u[1],u[0]]])
    return np.r_[*(M@(x-tray) for x in [j,v,guess]),e,score,r,w[:3,0],part[2],rim[2],int(rim[3] is not None)]

def expert():
    cv2.setNumThreads(1)
    off=np.load('out/finish/rim-fit.npz')['offset']
    rows=[]
    for kind in ['seated','rim']:
        for f in sorted(Path('out/finish',kind).glob('???.npz')):
            z=np.load(f);row=sample(z['im'],z['raw'],kind=='rim',off)
            if row is None:continue
            rows.append(np.r_[int(f.stem),kind=='rim',z['dev'],row])
        print(kind,len(rows))
        np.save(ROOT/'expert.npy',np.array(rows))

def archived():
    cv2.setNumThreads(1)
    off=np.load('out/finish/rim-fit.npz')['offset']
    rows=[]
    for itr in [evening,archive]:
        for f,s,t,ok in itr():
            for k,q,rgb in frames(f,t,[-24,-16,-8,0,68,76,84,92,100,108,116,124]):
                row=sample(rgb,q,k<=0,off)
                if row is None:continue
                rows.append(np.r_[s,int(f.parts[-3][-2:]),int(f.parts[-2].split('-')[0]),ok,k,row])
        print(itr.__name__,len(rows))
        np.save(ROOT/'archive.npy',np.array(rows))

def seating():
    cv2.setNumThreads(1)
    rows=[]
    for f,s,t,ok in [*evening(),*archive()]:
        z=np.load(f.with_name('robot.npz'))
        seat=EdgeSeat();old=ContinuousSeat()
        ready=[0,0];approved=[None,None]
        for k,q,rgb in frames(f,t,range(4,241,4)):
            for i,m in enumerate([old,seat]):
                a=float(z['g'][(t+k)//4,1])
                ready[i]=ready[i]+1 if m.update(rgb,q,a,k) else 0
                if approved[i] is None and ready[i]>=4:approved[i]=k
        rows.append(dict(path=str(f),scene=s,packed=ok,release=t,approved=approved,
          old=old.log,new=seat.log,lost=[old.lost,seat.lost],seen=seat.evidence))
        if any(approved):print(s,ok,approved)
    (ROOT/'seat.json').write_text(json.dumps(rows))
    print('n',len(rows),sum(r['packed'] for r in rows))
def confirm(ignore_height=False):
    cv2.setNumThreads(1)
    rows=[]
    for f,s,t,ok in [*evening(),*archive()]:
        z=np.load(f.with_name('robot.npz'))
        seat=DiscSeat()
        votes=0;first=None
        z0=z['p'][t//4+1,1,2] if t//4+1<len(z['p']) else -1.
        for k,q,rgb in frames(f,t,range(4,225,4)):
            angle=float(z['g'][(t+k)//4,1])
            seat.cleared=ignore_height or bool(z['p'][(t+k)//4,1,2]-z0>.09)
            votes=votes+1 if seat.update(rgb,q,angle,k) else 0
            if votes>=4:first=k;break
        if first:print('pass',s,first,ok)
        rows.append(dict(path=str(f),scene=s,packed=ok,release=t,approved=first,
            evidence=seat.disc_log,lost=seat.lost,seen=len(seat.evidence)))
    (ROOT/('confirm-potential.json' if ignore_height else 'confirm.json')).write_text(json.dumps(rows))
    print('n',len(rows),sum(r['packed'] for r in rows))
def calibration():
    import torch
    from night_chain_policy import Centered
    from geometry import encode
    cv2.setNumThreads(1)
    rows=[]
    for f,s,t,ok in evening():
        m=Centered()
        z=np.load(f.with_name('robot.npz'))
        trace=np.load(f.with_name('trace.npz'))
        cmd=torch.from_numpy(trace['cmd'])
        summary=json.loads(f.read_text())
        start=summary['first_close']
        m.grasp_tick=start
        for i in range(start//4,summary['carry']//4+1):
            m.observe(z['q'][i],z['g'][i,1])
        before=cmd.clone()
        for k,q,rgb in frames(f,t,range(-140,1,4)):
            a=cmd[start:t+k]
            y=torch.zeros(4,21);vel=torch.zeros(4,3)
            prob=m.correct(rgb,q,a,y,vel,.0)
            assert torch.isfinite(y).all() and torch.isfinite(vel).all()
            if m.start is not None:
                assert np.linalg.norm(m.shift)<=.06000001
                assert m.start>=start
                if t+k-m.start<44:assert prob==0.
        assert torch.equal(before,cmd)
        row=dict(path=str(f),scene=s,pack=ok,release=t,calibrated=m.start,
                  vision=m.vision,events=m.events)
        print(s,ok,t,'calib',m.events[:1],len(m.vision))
        rows.append(row)
    (ROOT/'calibration.json').write_text(json.dumps(rows,indent=1))
