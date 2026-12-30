"""Offline placement test on public camera and robot evidence only, no live actions.
Run at project root with .train-env/bin/python -B iteration/phase_seat_probe.py.
"""
from pathlib import Path
import json
import cv2
import numpy as np
from tray_geometry import camera, pixels, rectify, border
from seat_guard import Seated
from seat_check import crop

OUT = Path('out/recheck/phase-review')
cv2.setNumThreads(1)
TIME = np.arange(0,101,4)
H = np.arange(-63,64,dtype='f') / 350.
YY,XX = np.ogrid[-63:64,-63:64]
RADIUS = np.hypot(YY, XX)
REGIONS = [RADIUS < 25, (RADIUS>=25)&(RADIUS<45), RADIUS<45]


def patch_at(rgb, c, center, angle):
    u = np.array([np.cos(angle),np.sin(angle)])
    v = np.array([-u[1],u[0]])
    xy = center-H[:,None,None]*u-H[None,:,None]*v
    maps = pixels(c,np.concatenate([xy,np.full((*xy.shape[:2],1),.83)],axis=2))
    patch = cv2.remap(rgb,maps.astype('f'),None,cv2.INTER_LINEAR)
    if np.mean(patch[20:-20,20:-20].sum(2)==0)>.08:
        return None
    return patch,center,angle


def extract(row):
    """Keep a pre-release rim position fixed only while base motion is negligible."""
    home = Path(row['summary']).parent
    t = row['release_tick']
    cap = cv2.VideoCapture(row['cameras']['first_person'])
    assert abs(cap.get(cv2.CAP_PROP_FPS)-50)<.01
    cap.set(cv2.CAP_PROP_POS_FRAMES,t)
    frames=[]
    for i in range(101):
        assert cap.grab()
        if i%4==0:
            frames.append(cap.retrieve()[1][:,:,::-1].copy())
    cap.release()
    with np.load(home/'robot.npz') as z:
        joints=z['q'][(t+TIME)//4]
        fingers=z['g'][(t+TIME)//4,1]
    with np.load(home/'trace.npz') as z:
        base=z['cmd'][t:t+100,16:]
    center=None
    if (home/'rim.npy').exists():
        rim=np.load(home/'rim.npy')
        center=rim[-1,1:3]
    live=Seated()
    remembered=Seated()
    patches=[]
    direct_votes=[]
    carried_votes=[]
    fresh=[]
    for elapsed,rgb,q,g in zip(TIME,frames,joints,fingers):
        image=cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA)
        c=camera(q)
        here=crop(image,q)
        if elapsed==0:
            line=border(rectify(image,c))
            yaw=np.arctan2(line[1][1],line[1][0]) if line is not None else 0.
        direct_votes.append(live.vote(here,g,elapsed))
        if here is not None and elapsed>=20:
            fresh.append(int(elapsed))
            if center is None:
                center=here[1]
                yaw=here[2]
        patch=patch_at(image,c,center,yaw) if center is not None else None
        carried_votes.append(remembered.vote(patch,g,elapsed))
        patches.append(patch[0] if patch is not None else np.zeros((127,127,3),dtype=np.uint8))
    gap=max(np.diff(fresh+[100]),default=0)
    meta=dict(source=row['source'], tracked=len(fresh), max_gap=int(gap),
              visible=len(remembered.log), has_rim=row['rim_record'],
              open=bool(np.max(fingers[-12:])<.45),
              stationary=bool(np.max(np.abs(base[4:]))<.01),
              original_check=bool(all(direct_votes[-3:])),
              remembered_check=bool(all(carried_votes[-3:])),
              direct_last=np.round(live.log[-1][1:4],3).tolist() if live.log else [],
              carry_last=np.round(remembered.log[-1][1:4],3).tolist() if remembered.log else [])
    return meta, np.stack(patches)


def gather(rows):
    samples=[extract(r) for r in rows]
    keys=[r['source'] for r in rows]
    np.savez_compressed(OUT/'seat-probe-rgb.npz',keys=keys,
                        rgb=np.stack([s[1] for s in samples]),meta=json.dumps([s[0] for s in samples]))
    for s,_ in samples:
        if s['source'] in ('C57-0','C65-6','C66-1','C65-4','C23-0','C60-5','C62-1'):
            print(s,flush=True)


def rows_for_probe():
    data=json.loads((OUT/'seat-manifest.json').read_text())
    return [x for x in data['releases'] if x['eligible']['event_by_2s']]


def features(rgb):
    """Per-release temporal summaries. Multiple views are not independent examples."""
    gs=[cv2.cvtColor(f,cv2.COLOR_RGB2GRAY).astype('f') for f in rgb]
    late=np.median(gs[-8:],axis=0)
    edges=np.abs(late-cv2.GaussianBlur(late,(11,11),3))
    f=[]
    for roi in REGIONS:
        f.extend([late[roi].mean(),late[roi].std(),edges[roi].mean(),
                  np.mean(late[roi]<100),np.percentile(late[roi],10)])
    for thresh in (80,140):
        y,x=np.nonzero((late<thresh)&REGIONS[2])
        if len(x)>3:
            axes=np.linalg.eigvalsh(np.cov([x,y]))
            f.extend([np.hypot(y.mean()-63,x.mean()-63),*np.sqrt(np.maximum(0,axes))])
        else:
            f.extend([45.,0.,0.])
    blurred=[cv2.GaussianBlur(x,(5,5),1.2) for x in gs]
    for roi in REGIONS:
        motion=np.array([np.mean(np.abs(a[roi]-b[roi])) for a,b in zip(blurred,blurred[1:])])
        for start,end in ((0,5),(5,12),(12,18),(18,25)):
            f.extend([np.mean(motion[start:end]),np.max(motion[start:end])])
        f.extend([np.mean(np.abs(blurred[i][roi]-blurred[-1][roi])) for i in [0,5,10,15,20]])
    return f


def cross_validate(x, y, rows, usable):
    prob=np.full((len(rows),2),np.nan)
    for fold in range(5):
        held=np.array([r['fold']==fold for r in rows])
        fit=(~held)&usable
        test=held&usable
        assert not {rows[i]['scene'] for i in np.where(fit)[0]} & {rows[i]['scene'] for i in np.where(test)[0]}
        assert len(set(y[fit]))==2
        for idx,seed in enumerate((411,412)):
            cv2.setRNGSeed(seed)
            rf=cv2.ml.RTrees_create()
            rf.setMaxDepth(4)
            rf.setMinSampleCount(2)
            rf.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER,256,0.))
            rf.train(x[fit],cv2.ml.ROW_SAMPLE,y[fit])
            votes=rf.getVotes(x[test],0)
            assert votes[0].tolist()==[0,1]
            prob[test,idx]=votes[1:,1]/256.
    return prob


def metric(rows, key):
    return {name:sum(bool(r[key])==a and r['target']==b for r in rows)
            for name,a,b in [('true_advance',True,True),('false_alarm',True,False),
                             ('missed',False,True),('held_negative',False,False)]}


def examples(rows, rgb):
    names=('C57-0','C65-6','C66-1','C65-4','C60-5','C62-1','C55-4','C65-5','C60-4')
    index={r['source']:i for i,r in enumerate(rows)}
    tiles=[]
    for key in names:
        i=index[key]
        frames=rgb[i,[0,5,10,15,20,25]]
        strip=np.hstack(list(frames))[:,:,::-1].copy()
        header=np.full((23,strip.shape[1],3),(29,31,31),dtype='uint8')
        label='post-release point' if rows[i]['post_release_event_by_2s'] else 'no post-release point'
        cv2.putText(header,key+'  '+label+'    /    release through +2 seconds at 0.4 s spacing',
                    (5,16),0,.46,(227,227,227),1,cv2.LINE_AA)
        tiles.extend([header,strip])
    assert cv2.imwrite(str(OUT/'seat-probe-cases.jpg'),np.vstack(tiles))


def evaluate(rows):
    with np.load(OUT/'seat-probe-rgb.npz') as cache:
        assert cache['keys'].tolist()==[r['source'] for r in rows]
        rgb=cache['rgb']
        meta=json.loads(str(cache['meta']))
    examples(rows,rgb)
    x=np.array([features(a) for a in rgb],dtype='f')
    y=np.array([r['post_release_event_by_2s'] for r in rows],dtype='int32')
    usable=np.array([v['visible']>=16 and v['open'] and v['stationary'] for v in meta])
    assert np.isfinite(x).all()
    prob=cross_validate(x,y,rows,usable)
    for r,v,p in zip(rows,meta,prob):
        record=json.loads(Path(r['summary']).read_text())
        v.update(scene=r['scene'],fold=r['fold'],target=r['post_release_event_by_2s'],
                 enabled=bool(record.get('enable_next')),recorded_permission=record.get('sponge_permit') is not None,
                 recorded_delay_s=(record['sponge_permit']-r['release_tick'])/50 if record.get('sponge_permit') else None,
                 rf=[round(float(n),4) if np.isfinite(n) else None for n in p],
                 learned50=bool(np.all(p>=.5)),learned80=bool(np.all(p>=.8)))
    keys=['original_check','remembered_check','learned50','learned80']
    active=[v for v in meta if v['enabled']]
    out={'note':'Each source contributes one example through 2 seconds after release. Three final visual votes at ticks 92/96/100 compare the cropped detectors only. The live policy requires a fourth vote and additional guards. Recorded permissions cover the entire preview and are shown only on runs where enabled. A missing rim uses first direct reacquisition. Predictions use five scene folds, votes must pass for both RF seeds. The two fits are not independent trials. Offline only.',
         'eligible':len(rows),'usable':int(usable.sum()),'active':len(active),
         'all_two_second_checks':{k:metric(meta,k) for k in keys},
         'active_checks':{k:metric(active,k) for k in [*keys,'recorded_permission']}}
    out['active_differences']={}
    for k in keys:
        out['active_differences'][k]={
            label:[r['source'] for r in active if r['target']==pos and r[k]==advance and r['recorded_permission']!=advance]
            for label,pos,advance in [('new_true',True,True),('new_false',False,True),
                                      ('lost_true',True,False),('removed_false',False,False)]}
    print(json.dumps(out,indent=2))
    for v in meta:
        print(v['source'],int(v['target']),'active' if v['enabled'] else 'old',v['tracked'],v['visible'],
              int(v['original_check']),int(v['remembered_check']),v['rf'])
    out['sources']=meta
    (OUT/'seat-probe.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    import sys
    rows=rows_for_probe()
    if '--reuse-rgb' not in sys.argv:
        gather(rows)
    evaluate(rows)
