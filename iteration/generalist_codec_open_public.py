"""Measured public finger motion for training demonstrations only. No image or (nontraining) HDF imports."""
import sys,time,torch
sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
from generalist_codec_open import *
from generalist_codec_audit import train_rows,load
from geometry import fk
INPUT=OUT/'tracks'
def features(row):
    e=int(row['episode'])
    path,a,q,_=load(row)
    # Search the initial part of every demonstration, independent of action labels.
    steps=min(len(q),1600)
    q=q[:steps]
    w=fk(torch.from_numpy(q))[:,0].numpy()
    c,u,half=fingers(q,w[...,:3,3],w[...,:3,:3])
    t=np.arange(steps)
    return dict(episode=e,split='train',frames=len(a),action_hash=row['action_hash'],
                ix=t,pad=c[:,[0,1],[0,1]].astype('f'),outer=c[:,[0,1],[1,0]].astype('f'),
                rot=u[:,[0,1],[0,1]].astype('f'),wrist=w[...,:3,3],grip=q[:,[65,69]],axes=q[:,:6],drive=a[:steps,16:20],
                current=a[:steps,14:16],posture=q[:,46:65])
def ready(row):
    p=INPUT/f"{int(row['episode']):03}.npz"
    return p
def retrieve(row):
    d=dict(np.load(ready(row)))
    assert d['split']=='train' and d['action_hash']==row['action_hash'] and int(d['episode'])==int(row['episode'])
    return d
def run():
    torch.set_num_threads(1)
    INPUT.mkdir(exist_ok=True,parents=True)
    rows=train_rows();measured={r['episode']for r in index()}
    rows.sort(key=lambda r:(int(r['episode'])not in measured,int(r['episode'])))
    start=time.monotonic()
    for j,r in enumerate(rows):
        dest=ready(r)
        if not dest.exists():
            g=features(r);tmp=dest.with_suffix('.tmp.npz')
            np.savez(tmp,**g);tmp.replace(dest)
        if j%100==0 or j==215:print('Public only',j+1,round(time.monotonic()-start,1),flush=True)
    print('Locked',len(rows),flush=True)
if __name__=='__main__':run()
