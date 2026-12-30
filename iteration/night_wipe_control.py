"""Independent public-video audit of assisted floor and X+ entry.

The controller never imports this evaluator. Redetect the sponge on the
archived wrist video, verify matching timestamps and measured jaw load, and
look for an actual upward withdrawal after floor contact. Regression controls
include a dropped pad which still generated raw floor credit and a retained
floor contact in a different scene. Partial arrays are explicitly incomplete.
"""
from pathlib import Path
import json
from hashlib import sha256
import av
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
import torch
from geometry import fk
from phase_advance import green,aligned
from night_wipe import read,fixture,plan

ROOT=Path('out/recheck')
OUTPUT=ROOT/'night-roll'
FLOOR='4b_wipe_floor'
WALL='4b_wipe_wall_x_pos'


def inspect(path):
    s=read(path/'summary.json')
    assert s['assisted']
    cmd=np.load(path/'trace.npz')['cmd']
    with np.load(path/'robot.npz') as z:
        assert z['stride']==4
        p,r,q,g=[z[k] for k in ('p','r','q','g')]
    actions=[]
    hits={}
    for line in next(path.rglob('events.jsonl')).open():
        e=json.loads(line)
        if e['type']=='score_point':
            hits[e['point']]=float(e['sim_time_s'])
        elif e['type']=='action':
            actions.append(e['values'])
    assert hits==s['scores'] and len(cmd)==s['steps']==4*len(g)
    assert np.allclose(cmd,np.asarray(actions),rtol=1e-5,atol=1.e-5)
    baseline='origin' in s
    cut=s['cut'] if baseline else s['transfer_at']
    steps=s['steps']
    assert (cmd[cut:,15]<0).all() and cut%4==0
    if baseline:
        folder,_,_,prefix,first=fixture(plan()[s['trial']])
        assert np.array_equal(cmd[:cut],prefix)
        assert sha256(prefix.tobytes()).hexdigest()==s['prefix_sha256']
        assert (cmd[cut:,16:]==0).all()
        with np.load(folder/'robot.npz') as z:
            delta=float(np.linalg.norm(z['p'][cut//4,1]-p[cut//4,1]))
        assert delta<.0005
    else:
        delta=None
    x=R.from_quat(r[:,1]).as_matrix()[:,:,0]
    tips=p[:,1]-.21*x
    z=tips[:,2]
    first=cut//4
    stop=min(k for k in (s.get('wall_start'),s.get('halt'),s.get('lost'),steps) if k is not None)//4
    low=first+int(np.argmin(z[first:max(first+1,stop)]))
    event=hits.get(FLOOR)
    center=int(round(event*50))//4 if event is not None else low
    hand=fk(torch.tensor(q))[:,0,1].numpy()
    desired=R.from_quat(cmd[4*low-1,10:14]).as_matrix()
    rotation=R.from_matrix(hand[low,:3,:3].T@desired).magnitude()
    lag=hand[low,:3,3]-cmd[4*low-1,7:10]
    commanded_tip=cmd[4*low-1,7:10]-.21*desired[:,0]
    measured_tip=hand[low,:3,3]-.21*hand[low,:3,0]
    onset=(s.get('contact') or 4*low)//4
    before=g[max(first,onset-8):onset,1]
    seated=g[onset:min(len(g),onset+10),1]
    jaw_shift=(np.median(before)-seated.min()) if len(before) else None
    screen=np.load('out/finish/sponge-motion.npz')['screen']
    support={}
    prev=None
    with av.open(str(next(path.rglob('right_hand_camera_rgb.mp4')))) as video:
        stream=video.streams.video[0]
        stream.thread_count=2
        video.seek(int((cut-4)/50/stream.time_base),stream=stream,backward=True)
        for frame in video.decode(video=0):
            tick=round(frame.pts*stream.time_base*50)
            if tick<cut-4 or tick%4 or tick>=steps:
                continue
            rgb=frame.to_ndarray(format='rgb24')
            fresh=prev is not None and not np.array_equal(prev,rgb)
            prev=rgb
            if tick>=cut:
                ok=fresh and aligned(green(rgb),screen)
                support[tick//4]=bool(ok and .85<g[tick//4,1]<1.665)
    assert len(support)==len(g)-first
    def observed(j):
        return sum(support.get(k,False) for k in range(j-6,j+7))
    last=min(t for t in (s.get('halt'),s['lost'],steps) if t is not None)
    def held(name):
        if name not in hits:
            return False
        j=round(hits[name]*50)//4
        return bool(s['valid'] and (j+6)*4<last and observed(j)==13)
    end=min(len(z),center+39)
    clear=next((j for j in range(center+1,end) if z[j]>=z[center]+.070 and (j+5)*4<last
                and all(support.get(k,False) for k in range(j,j+6))),None)
    result=dict(source=str(path),scene=s['scene'],trial=s['trial'],mode=s.get('mode'),cut=cut,
        prefix_error_mm=None if delta is None else round(delta*1000,4),steps=steps,
        tip_low_mm=round(float(z[low])*1000,1),tip_low_tick=low*4,
        command_lag_z_mm=round(float(lag[2])*1000,1),measured_rotation_error_deg=round(float(np.degrees(rotation)),2),
        command_tip_local_mm=(1000*commanded_tip).round(1).tolist(),
        measured_tip_local_mm=np.round(1000*measured_tip.astype(float),1).tolist(),
        peak_jaw_opening_mrad=round(float(jaw_shift)*1000,3) if jaw_shift is not None else None,
        supported_updates=sum(support.values()),total_updates=len(support),floor_window=observed(center),
        floor_window_basis='score' if event is not None else 'measured minimum',
        floor_event_s=event,floor_held=held(FLOOR),floor_held_and_cleared=held(FLOOR) and clear is not None,
        withdrawal_tick=None if clear is None else clear*4,wall_event_s=hits.get(WALL),wall_held=held(WALL),
        wall_window=observed(round(hits[WALL]*50)//4) if WALL in hits else None,
        end_support=sum(list(support.values())[-12:]),lost=s['lost'],halt=s.get('halt'),
        jaw_min_rad=round(float(g[first:,1].min()),4),jaw_max_rad=round(float(g[first:,1].max()),4))
    print(path,result['tip_low_mm'],result['command_lag_z_mm'],result['measured_rotation_error_deg'],
          result['supported_updates'],result['total_updates'],result['floor_window'],result['floor_event_s'],
          result['floor_held_and_cleared'],result['wall_held'],result['end_support'],flush=True)
    return result


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    negative=inspect(ROOT/'intent-wipe/93296/0')
    positive=inspect(ROOT/'intent-wipe/93296/2')
    assert negative['floor_event_s'] and not negative['floor_held'] and not negative['floor_held_and_cleared']
    assert positive['scene']==6361 and positive['floor_held_and_cleared']
    runs={}
    for group,job,n in [('night-wipe','94267',6),('night-roll',None,4)]:
        if job is None:
            receipt=ROOT/group/'job.id'
            if not receipt.exists():
                continue
            job=receipt.read_text().strip()
        paths=[ROOT/group/job/str(i) for i in range(n)]
        missing=[i for i,p in enumerate(paths) if not (p/'summary.json').exists()]
        rows=[inspect(p) for i,p in enumerate(paths) if i not in missing]
        runs[job]=dict(expected=n,missing=missing,rows=rows)
    assert all(i not in runs['94267']['missing'] for i in range(4))
    with np.load(ROOT/'envelope.npz') as z:
        delta=z['arr_4']
        keep=((z['arr_1']==0)&(abs(delta[:,0])<.30)&(abs(delta[:,1])<.29)
              &(delta[:,1]<-.10)&(np.linalg.norm(delta[:,:2],axis=1)>.185))
        envelope=dict(count=int(keep.sum()),percentiles=[10,50,90],
            commanded_local_tip_mm=np.round(np.percentile(1000*z['arr_5'][keep],[10,50,90],axis=0),1).tolist())
    result=dict(assisted=True,training_right_work=envelope,method='Archived wrist RGB redetection and measured jaw angle 0.85–1.665 rad for 13 updates around credit. Floor additionally requires at least 70 mm tip lift within 3.04 s and six aligned updates before any stop or loss. End support counts the last 12 updates. Measured minimum means the lowest tip before wall motion, loss or stop. It is an estimate from wrist pose. Jaw opening compares the eight updates before the seat proxy to the first ten after onset.',negative=negative,positive=positive,runs=runs)
    tmp=OUTPUT/'controls.tmp'
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(OUTPUT/'controls.json')


if __name__=='__main__':
    main()
