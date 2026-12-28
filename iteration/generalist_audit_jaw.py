"""Pre-command mechanical jaw movement across real reset previews and training."""
from pathlib import Path
import numpy as np,torch
from scipy.spatial.transform import Rotation
from generalist_audit import BASE,D,read,write
from generalist_audit_v2 import npz
from generalist_audit_v4 import CACHE,TRACK,unpack
from generalist_audit_camera import model_rows
def before(t,q,a):
    act=np.flatnonzero(a<0)
    stop=int(act[0])if len(act)else len(a)
    use=(t<=stop)&(t<=350)
    assert np.all(a[:stop]>=0) and use.any()
    result=dict(stop=stop,peak=float(q[use].max()),first=None)
    if stop>0:result.update(prior_min=float(a[:stop].min()),prior_max=float(a[:stop].max()))
    ids=np.flatnonzero(use&(q>.2))
    if len(ids):
        result.update(first=int(t[ids[0]]),count=len(ids),fully=int((use&(q>1.5)).sum()))
    return result
def train():
    path=D/'jaw-before-command-train.json'
    if path.exists():return read(path)
    from ground_data import load
    data=[]
    for row in read(BASE/'night-generalist-approach/train/index.json')['episodes']:
        assert row['split']=='train'
        _,a,q=load(int(row['episode']))
        assert not q[0].any()
        data.append(before(np.arange(0,352,4),q[:352:4,69],a[:,15]))
    assert len(data)==131
    write(path.name,data)
    return data
def collect():
    training=train()
    out=[]
    for row in model_rows():
        path=Path(row['folder'])
        z=npz(path,'robot')
        trace=npz(path,'trace')
        assert np.array_equal(z['q'][:,69],z['g'][:,1])
        s=before(z['tick'],z['g'][:,1],trace['cmd'][:,15])
        if s['first']is not None:
            j=np.where(z['tick']==s['first'])[0][0]
            p=z['p'][j,1]
            R=Rotation.from_quat(z['r'][j,1]).as_matrix()
            s.update(first_axis_tip=(p-.21*R[:,0]).tolist(),first_sensor_pose=p.tolist())
        s.update(variant=row['variant'],scene=row['scene'],folder=str(path))
        out.append(s)
    ref=np.array([r['peak'] for r in training])
    print('Training',len(ref),'above .2',sum(ref>.2),'above 1.5',sum(ref>1.5),'p10/50/90/100',np.percentile(ref,[10,50,90,100]))
    print('Live',len(out),'above .2',sum(r['peak']>.2 for r in out),'above 1.5',sum(r['peak']>1.5 for r in out))
    for r in out:
        if r['peak']>1.5:print(r['variant'],r['scene'],r['first'],r['stop'],r['first_axis_tip'])
    write('jaw-before-command.json',dict(training=len(ref),above_point2=int(sum(ref>.2)),above_1p5=int(sum(ref>1.5)),
      p10_med_p90_max=np.percentile(ref,[10,50,90,100]).tolist(),models=out,
      scope='Before the first negative right command and through tick 350, observing the driven right jaw angle every fourth tick. Axis tip is an approximate point 210 mm along the public wrist axis. This flags unexpected movement under open commands. It cannot identify contact force or the contacting object.'))
def montage():
    import av,cv2
    cv2.setNumThreads(1)
    times=[108,120,132,144,156,168]
    images=[]
    for side in ('0','1'):
        path=BASE/'night-generalist-v5-overlap/95511/0'/side/'run/episodes'
        for key in ('first_person_camera_rgb','right_hand_camera_rgb'):
            p=next(path.rglob(key+'.mp4'))
            row=[]
            with av.open(str(p))as f:
                s=f.streams.video[0]
                s.thread_count=1
                f.seek(int(times[0]/(50*s.time_base)),stream=s,backward=True)
                for frame in f.decode(video=0):
                    t=round(frame.pts*s.time_base*50)
                    if t not in times:continue
                    buf=frame.to_ndarray(format='bgr24')
                    if buf.shape[:2]==(480,640):buf=cv2.resize(buf,(288,216))
                    else:
                        assert buf.shape[:2]==(224,224)
                        buf=cv2.copyMakeBorder(buf,0,0,32,32,cv2.BORDER_CONSTANT)
                    row.append(buf)
                    if len(row)==len(times):break
            assert len(row)==len(times)
            images.append(np.hstack(row))
    assert cv2.imwrite(str(D/'jaw-95511.jpg'),np.vstack(images))
if __name__=='__main__':
    torch.set_num_threads(1)
    import sys
    if '--montage'in sys.argv:montage()
    collect()
