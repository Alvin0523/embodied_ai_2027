"""External check on evenly spaced TRAIN demonstrations from the simulation dataset.
No trained actor, historical thresholds or label generation are changed.
The original transfer is treated as always on to stress early authorization.
"""
import json,hashlib,cv2,torch,numpy as np
from pathlib import Path
from additional_lid import MoreViews,visual,region
from hybrid_lid import load,crop,reduce,criterion

D=Path('out/recheck/claude-evidence')
G=Path('out/recheck/g1-data/train-d6')
TRAIN=G/'train-index.json'
INDEX=Path('out/recheck/generalist-render/bar-v18/index.json')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
@torch.inference_mode()
def check(rec,mark,models):
    i=rec['episode_index']
    assert rec['split']==mark['split']=='train' and mark['episode']==rec['source_episode']
    assert rec['source_action_hash']==mark['action_hash']
    stem=G/'videos/chunk-000/observation.images.first_person_camera_rgb'/f'episode_{i:06}.mp4'
    cap=cv2.VideoCapture(str(stem),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==rec['frames']==mark['frames']
    stop=int(mark['stable_tick'])+250
    images=[];profiles=[];motion=[]
    for t in range(stop):
        if not cap.grab():break
        if t%4:continue
        ok,im=cap.retrieve();assert ok
        rgb=im[:,:,::-1].copy()
        images.append(crop(rgb));profiles.append(visual(rgb));motion.append(region(rgb))
    cap.release()
    assert len(images)==(stop+3)//4
    base=MoreViews();base.min_mean=.76;base.min_quiet=10
    z=reduce(torch.from_numpy(np.stack(images)))
    x=torch.stack([z,z[(torch.arange(len(z))-12).clamp_min(0)]],1)
    prediction=torch.stack([m(x).sigmoid() for m in models],1).numpy()
    a=(np.stack(profiles)@base.prototypes.T).max(1)
    b=(np.stack(profiles)@base.bank.T).max(1)
    normal=learned=None;history=[]
    for j,(v,w,m) in enumerate(zip(a,b,motion)):
        sim=max(float(v),float(w))
        _,ok=base.check(float(v),m)
        base.recent.append(sim)
        extra=(len(base.recent)==36 and min(base.recent)>.74 and np.mean(base.recent)>.81
               and base.quiet>=16 and base.repeat==0 and base.settled_now())
        if extra:base.enabled=True
        if normal is None and (ok or extra):normal=j*4
        history.append((float(prediction[j].min()),base.repeat==0,sim))
        if learned is None and criterion(history[-28:],base,v):learned=j*4
    used=min([x for x in (normal,learned)if x is not None],default=None)
    return dict(episode=mark['episode'],baseline=normal,supplement=learned,merged=used,proxy=mark['stable_tick'])
def main():
    torch.set_num_threads(1);cv2.setNumThreads(1)
    index=read(INDEX);train=read(TRAIN)
    assert index['split']==train['split']=='train' and train['episodes']==index['count']==802
    source={r['episode']:r for r in index['records']}
    models=load()
    rows=[]
    for i in np.linspace(0,801,48,dtype=int):
        rec=train['records'][i]; rows.append(check(rec,source[rec['source_episode']],models))
        if len(rows)%8==0:print('Completed',len(rows),flush=True)
    out={}
    for k in ['baseline','supplement','merged']:
        v=[r[k]-r['proxy']for r in rows if r[k] is not None]
        out[k]=dict(fired=len(v),early=sum(x<0 for x in v),min_delay_ticks=min(v,default=None))
    print(out)
    (D/'lid-train-check.json').write_text(json.dumps(dict(train=sha(TRAIN),source=sha(INDEX),report=out,rows=rows),indent=2))
if __name__=='__main__':main()
