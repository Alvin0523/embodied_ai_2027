"""Post-run matching by reset seed and the visible floor band. No policy changes."""
from wipe_next import *
import cv2,numpy as np
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
cache=Path('out/recheck/render')
cache.mkdir(exist_ok=True,parents=True)
def inspect(p):
    r=read(p);k=r['k'];c=r['stage'][-3:]
    dst=cache/(c+'-'+p.parent.name+'.json')
    if dst.exists():return read(dst)
    cap=cv2.VideoCapture(str(next(p.parent.rglob('first_person_camera_rgb.mp4'))))
    assert cap.isOpened()
    sig=[]
    for t in range(17):
        assert cap.grab()
        if t in (0,4,16):
            im=cv2.resize(cap.retrieve()[1],(320,240))
            sig.append(int(np.median(im[69:86,:,1])))
    cap.release()
    with np.load(p.parent/'robot.npz') as z:
        import hashlib
        key=hashlib.sha256(b''.join(z[s][0].tobytes() for s in ('q','p','r','g','prev'))).hexdigest()[:16]
    val=dict(batch=c,k=k,name=r['approach'],aim=r['aim'],seed=r['scene_seed'],band=sig,robot=key,
        background='bright' if min(sig)>160 else 'dark' if max(sig)<140 else 'other',
        stable=int('1b_lid_stable_open' in r['scores']),permit=int(r['permit'] is not None),placed=int(placed(r)))
    atomic(dst,json.dumps(val))
    return val
def inspect_all():
    results=[]
    paths=[p for i in [38,39,40,41,43,44,45,49,50,51,52,53] for p in sorted((S/st(i)).glob('*/summary.json'))]
    with ThreadPoolExecutor(3) as pool:results=list(pool.map(inspect,paths))
    a={(r['batch'],r['k']):r for r in results}
    lines=['# Appearance check for repeated simulator starts','',stamp()+' · [Architecture](GalBot-final-plan.md) · [Source measurements](GalBot-render-audit.json)','',
       'The same seed reproduced starting robot positions. It did not always reproduce the scene appearance. The floor in the head camera can be bright blue or dark gray. We grouped each recording by the median green value in a floor strip at frames 0, 4 and 16. The strip covers rows 69 to 85 inclusive after resizing to 320 × 240. Values below 140 throughout count as dark, and above 160 throughout as bright. This is a post-run diagnostic. Matching the strip cannot guarantee identical lighting, sensors or physics.','',
       '[First camera views](first-views.jpg) show two positions. The left image in each row is the successful run. The right is its repeat. Top row 3190, bottom 9479. At each position joints, both wrists, fingers and previous actions were identical at reset. First wheel commands differed by up to 0.163 and 0.193 respectively. No causal attribution to background alone is possible.','',
       'Each comparison reports outcomes for the two policies in column order. The subset is exploratory. Keep the full counts, including every failure.','',
       '| Comparison | Pairs | Same robot state | Same floor and state | Stable lids, all | Stable lids, same floor | Packed, same floor |','|---|---:|---:|---:|---|---|---|']
    for batches,group,title in [([49],range(4),'C49 aligned / future hands'),([49],range(4,8),'C49 direct / paired pickup'),([50],range(8),'C50 absolute / relative'),([38,39,40,41],range(8),'C38–41 left-led / spatial'),([43,44],range(8),'C43–44 spatial / average'),([43,44,45],range(8),'C43–45 spatial / average'),([51],range(8),'C51 spatial / history'),([52],range(8),'C52 aligned / future hands'),([53],range(8),'C53 direct / paired pickup')]:
        pairs=[(a['C'+str(i),k],a['C'+str(i),k+8]) for i in batches for k in group if ('C'+str(i),k) in a and ('C'+str(i),k+8) in a]
        if not pairs:continue
        assert all(x['seed']==y['seed'] for x,y in pairs)
        if batches[0]==38:
            pairs=[(x,y) if x['name']=='left2' else (y,x) for x,y in pairs]
            assert all(x['name']=='left2' and y['name']=='fusion2' for x,y in pairs)
        rig=[(x,y) for x,y in pairs if x['robot']==y['robot']]
        both=[(x,y) for x,y in rig if x['background']==y['background']!='other']
        def stat(rows,key):return ' / '.join(str(sum(r[j][key] for r in rows)) for j in [0,1]) if rows else '—'
        lines.append('| '+' | '.join(map(str,[title,len(pairs),len(rig),len(both),stat(pairs,'stable'),stat(both,'stable'),stat(both,'placed')]))+' |')
    lines+=['','A blocked pickup says nothing about pickup performance. Require both policies to reach the pickup stage. The comparison from recorded openings is separate.','']
    atomic(O/'GalBot-render-audit.md','\n'.join(lines))
    atomic(O/'GalBot-render-audit.json',json.dumps(results,indent=2))
    print('\n'.join(lines[-10:]),flush=True)
if __name__=='__main__':inspect_all()
