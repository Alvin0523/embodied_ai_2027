"""Full camera round trip for the verifier on saved releases. Does not issue actions."""
from feedback_seat_live import MultiSeat,D,np,torch,CAMS
from feedback_seat_cache import read,video,cv2
from hybrid_sponge import Track
from hybrid_confirm import ConfirmSeat
from finish_pack import compact,image
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import json
def check(r,models):
    p=Path(r['path']).parent
    rel=int(r['release'])
    v=[video(p,rel,k) for k in ('first_person','right_hand')]
    z=dict(np.load(p/'robot.npz'))
    track=Track()
    g=MultiSeat.__new__(MultiSeat)
    g.__dict__.update(models.__dict__)
    g.old=ConfirmSeat(track)
    g.frames=models.frames.copy()
    assert not g.frames and g.ref is None
    tracklog=[];prior=None;opened=0;votes=[0,0];permit=[None,None];modes=[]
    for t in range(min(1144,4*len(z['q'])-rel)):
        if r['permit'] and rel+t>r['permit']:break
        if not all(c.grab() for c in v):break
        if t%4:continue
        frames=[cv2.cvtColor(c.retrieve()[1],cv2.COLOR_BGR2RGB) for c in v]
        j=(t+rel)//4
        obs=dict(joint_pos=z['q'][j],eef_pos=z['p'][j],eef_quat=z['r'][j],gripper_pos=z['g'][j])
        obs[CAMS[0]],obs[CAMS[2]]=frames
        g.observe(obs)
        if not t:continue
        track.update(obs,t)
        hand=float(z['g'][j,1]);opened=opened+1 if hand<.6 else 0
        a=compact(image(frames[0]))[26:60,25:62].astype('f')
        delta=np.abs(a-prior).mean() if prior is not None else 255.
        prior=a
        changed=g.update(frames[0],obs['joint_pos'],hand,t)
        e=g.audit[-1]
        event=g.old.events[-1] if g.old.events and g.old.events[-1]['elapsed']==t else {}
        tracklog.append(dict(t=t,open=opened,angle=hand,delta=float(delta),fresh=e['fresh'],
            ordinary=e['ordinary'],classic=e['classic'],accepted=changed,
            belief=e['scores'],moved=float(e['displacement'][2]) if e['displacement'] is not None else None,
            valid=bool(event) and not g.lost,lost=bool(g.lost),
            **{key:event.get(key) for key in ['rise','edge','disagreement','centered']}))
        for k,x in enumerate((e['ordinary'],changed)):
            votes[k]=votes[k]+1 if x and opened>=12 and delta<6. else 0
            if votes[k]>=4 and permit[k] is None:
                permit[k]=rel+t
                if k==1:modes.append(('fusion' if e['learned'] else 'edge',t))
        if all(permit) or (t>244 and permit[1]) or g.lost:break
    for c in v:c.release()
    pack=r['pack']
    def label(tick):
        if tick is None:return 'hold'
        return 'pass' if pack is not None and rel<=pack*50<=tick else 'unsafe'
    return dict(scene=r['scene'],trace=tracklog,release=rel,pack=pack,path=r['path'],group=r['group'],recorded=label(r['permit']),old=label(permit[0]),new=label(permit[1]),verified=bool(pack and pack*50>=rel),proposals=permit,mode=modes)
if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    from feedback_seat_cache import gather
    rows=gather()
    for row in rows:
        name=Path(row['path']).parts[-4]
        if name.startswith(('field-','point-','mix-','guide-','closed-')):row['group']='fresh'
    selected=[r for r in rows if r['group'] in ('panel','dock','gain','rail','seat','fresh')]
    # Use the registered 55 to prevent comparing different selections.
    selected=[r for r in selected if r['path'] in {s['path']for s in json.loads((D/'corroborated-v3.json').read_text())}]
    models=MultiSeat(None,corroborate=True)
    out=[]
    for row in selected:
        a=check(row,models)
        out.append(a)
        print(a['path'],a['recorded'],a['old'],a['new'],a['mode'],flush=True)
    print(Counter((r['verified'],r['recorded'],r['old'],r['new']) for r in out))
    (D/'details-55.json').write_text(json.dumps(out,default=lambda v:v.item()))
