"""Build paired sensory tests with identical state and action histories in separate renders.

No success labels are used. The held-out scenes are excluded from the consistency loss.
"""
from pathlib import Path
import hashlib, json, os
import av, cv2, numpy as np
from collections import defaultdict
D=Path('out/recheck/night-style')
CAMS=('first_person_camera_rgb','left_hand_camera_rgb','right_hand_camera_rgb')
HOLD={1217,5962,6361,6841,3190,6427}
def read(f):return json.loads(f.read_text())
def digest(p):
    with np.load(p/'robot.npz') as z,np.load(p/'trace.npz') as tr:
        assert z['stride']==4
        chunks=[z[k][:90] for k in ('q','p','r','g','prev')]+[tr['cmd'][:360]]
        assert all(np.isfinite(k).all() for k in chunks)
        return hashlib.sha256(b''.join(k.tobytes() for k in chunks)).hexdigest()
def frames(p,cam,ids):
    frames=[]
    path=next(p.rglob(cam+'.mp4'))
    with av.open(str(path)) as container:
        s=container.streams.video[0]
        assert s.average_rate==50 and s.start_time==0 and (not s.frames or s.frames>int(ids[-1]))
        s.thread_count=1
        for t,frame in enumerate(container.decode(video=0)):
            if t==ids[len(frames)]:
                assert abs(float(frame.pts*s.time_base)*50-t)<1.e-3
                frames.append(frame.to_ndarray(format='rgb24'))
                if len(frames)==len(ids):break
    assert len(frames)==len(ids)
    return np.stack(frames)
def index():
    rows=[]
    for gp in read(D/'groups.json'):
        paths=gp['paths']
        small=[]
        for path in paths:
            p=Path(path)
            try:
                assert digest(p)==gp['key']
                assert read(p/'run/local-scene.json')['seed']==gp['seed']
                x=frames(p,CAMS[0],[0,64,144])
                small.append((str(p),x[:,::10,::10].astype(np.float32)))
            except (StopIteration,AssertionError) as err:
                print('Excluded invalid timebase or state',str(p),type(err).__name__)
        if len(small)<2:continue
        a,b=max(((j,k) for j in range(len(small)) for k in range(j)),key=lambda ij:np.mean(np.abs(small[ij[0]][1]-small[ij[1]][1])))
        err=float(np.mean(np.abs(small[a][1]-small[b][1])))
        rows.append(dict(scene=gp['seed'],group=gp['key'],held=gp['seed'] in HOLD,
                        frames=[small[a][0],small[b][0]],probe_mae=err))
        print('Selected',gp['seed'],err,flush=True)
    assert len(rows)>=10 and len(set(r['scene'] for r in rows if not r['held']))>=8
    path=D/'pairs.json'
    path.with_suffix('.partial').write_text(json.dumps(rows,indent=2))
    path.with_suffix('.partial').replace(path)
    return rows
def encode():
    import torch
    from joint_features import Whole
    from front_data import odom,state,fk,projection,visual
    from landing_policy import pixels
    model=Whole()
    proj=projection().cuda()
    ts=torch.arange(0,360,12)
    for g,row in enumerate(read(D/'pairs.json')):
        path=D/f'cached-{g:02d}.pt'
        if path.exists():
            assert torch.load(path,weights_only=True,map_location='cpu')['spec']==row
            continue
        parts=[]
        for name in row['frames']:
            p=Path(name)
            assert digest(p)==row['group']
            rgb={c:frames(p,c,ts.numpy()) for c in CAMS}
            with np.load(p/'robot.npz') as z,np.load(p/'trace.npz') as tr:
                q=torch.from_numpy(z['q'][ts.numpy()//4])
                actions=torch.from_numpy(tr['cmd'][:360].astype('f'))
            arm=fk(q)[:,0,:,:3,3].flatten(1)
            body=state(odom(actions),ts)
            emb=[]
            for j in range(0,len(q),4):
                pack=model.build({c:x[j:j+4] for c,x in rgb.items()},q[j:j+4])
                emb.append(visual(pack['vl'],pack['image'],proj).cpu())
            im,point=map(torch.cat,zip(*(pixels([rgb[c][j] for c in CAMS]) for j in range(len(q)))))
            parts.append(dict(im=im,p=point,x=torch.cat([torch.cat(emb),arm,body],1)))
        out={k:torch.stack([p[k] for p in parts]) for k in ('im','p','x')}
        assert torch.equal(out['x'][0,:,384:],out['x'][1,:,384:]) and all(torch.isfinite(v).all() for v in out.values())
        out.update(spec=row,t=ts)
        torch.save(out,path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
        print('Encoded',g,row['scene'],flush=True)
if __name__=='__main__':
    cv2.setNumThreads(1)
    import sys
    if sys.argv[1:]==['--index']:index()
    elif sys.argv[1:]==['--encode']:encode()
    else:raise ValueError('use --index or --encode')
