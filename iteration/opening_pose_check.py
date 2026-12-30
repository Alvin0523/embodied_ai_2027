"""Audit target commands and approach to the first sustained right close, with no scorer inputs to control."""
from pathlib import Path
import numpy as np,json,csv,pyarrow.parquet as pq
from progress_watch import O,atomic
def segment(a,c=15):
    return np.flatnonzero(np.diff(np.r_[False,a[:,c]<0,False])).reshape(-1,2)
def measure(a):
    v=a[:,16:]@np.array([[1,-1,-1],[1,1,1],[1,1,-1],[1,-1,1]])/4
    yaw=np.r_[0,np.cumsum(v[:,2])/50]
    c,s=np.cos(yaw[:-1]),np.sin(yaw[:-1])
    xy=np.cumsum(np.stack([v[:,0]*c-v[:,1]*s,v[:,1]*c+v[:,0]*s],1)/50,0)
    g=next((i for i,j in segment(a) if j-i>=30),None)
    if g is None:return None
    peak=int(np.argmax(a[:g,2]))
    b=max(0,g-10);e=g+10
    return dict(g=int(g),left_before=int((a[:g,14]<0).sum()),left_height=float(a[:g,2].max()),right_height=float(a[:g,9].max()),yaw=float(np.rad2deg(yaw[g])),yaw_at_left_high=float(np.rad2deg(yaw[peak])),x=float(xy[g-1,0]),y=float(xy[g-1,1]),right_x=float(a[b:e,7].mean()),right_y=float(a[b:e,8].mean()),right_z=float(a[b:e,9].mean()),left_x=float(a[b:e,0].mean()),left_y=float(a[b:e,1].mean()),left_z=float(a[b:e,2].mean()),width=float((a[b:e,1]-a[b:e,8]).mean()))
if __name__=='__main__':
    print('Task:',pq.read_table('pilot/batch1_16/meta/tasks.parquet').to_pylist()[:1])
    out={};demos=[]
    for i in csv.DictReader(open('out/anchor-check/manifest.csv')):
        if i['split']!='train':continue
        k=int(i['episode'])
        p=Path(json.load(open(f'out/galbot-live/validated/{k:03d}.json'))['path'])
        a=np.stack(pq.read_table(next((p/'data').rglob('*.parquet')),columns=['action'])['action'].to_numpy())
        m=measure(a)
        if m is not None:demos.append(m)
        if k in (1,68,71,377):
            out['demo'+str(k)]=m
            print('demo',k,segment(a,14)[:2].tolist(),segment(a)[:2].tolist())
    print('training',len(demos),'any left before',sum(x['left_before']>0 for x in demos))
    for i in (4,7):
        p=next(Path('out/approach-study/confirm/screen').glob(f'{i}-*/trace.npz'))
        a=np.load(p)['cmd']
        print('test',i,segment(a,14)[:4].tolist(),segment(a)[:4].tolist())
        out['run'+str(i)]=measure(a)
    stats={k:np.percentile([x[k] for x in demos],[5,50,95]).tolist() for k in demos[0]}
    print('name train 5%/median/95% then demo 1 68 71 377 and runs 4 7')
    for k in stats:
        print(k,np.round(stats[k],3),[round(z[k],3) if z else None for z in out.values()])
    atomic(O/'GalBot-opening-pose.json',json.dumps(dict(training=len(demos),left_before=sum(x['left_before']>0 for x in demos),training_percentiles=stats,examples=out,note='First right close lasting at least 30 steps. Commanded yaw is integrated from reset and is not a measured heading relative to the chamber. Wrist targets are robot-frame metres averaged from 10 ticks before to 9 ticks after closure.'),indent=2))
