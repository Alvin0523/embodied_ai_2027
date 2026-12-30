"""Post-release seat confirmation. Leave out all recordings of an evaluated reset."""
from recheck_other_seat import *
from seat_check import features
def collect_case(row):
    c,k=row['id'].split('-')
    path=next((S/('guarded'+c)).glob(k+'-*/summary.json'))
    r=read(path);release=r['release_tick'];t0=release+100
    with np.load(path.parent/'robot.npz') as z:q,g=z['q'],z['g'][:,1]
    stop=min(4*len(g)-1,r.get('sponge_permit') or release+800,release+800)
    model=OtherTray();xs=[];times=[]
    v=cv2.VideoCapture(str(next(path.parent.rglob('first_person_camera_rgb.mp4'))))
    v.set(1,t0)
    for t in range(t0,stop+1):
        if not v.grab():break
        if t%8!=release%8 or g[t//4]>.45:continue
        good,b=v.retrieve()
        if not good:break
        rgb=cv2.resize(b[:,:,::-1],(640,480),interpolation=cv2.INTER_AREA)
        a=camera(q[t//4]);rect=rectify(rgb,a);other=model.locate(rect)
        if not other or other[1]<.37:continue
        _,u,_=border(rect)
        patch=project(rgb,a,other[0],float(np.arctan2(u[1],u[0])))
        if patch is None:continue
        x=features(patch[0])
        if x is not None:
            xs.append(x);times.append(t/50.)
    v.release()
    return row,np.asarray(xs,dtype='f'),np.array(times)
def test(items,seed):
    got=[]
    for r,x,t in items:
        train=[(s,a,b) for s,a,b in items if s['seed']!=r['seed'] and len(a)>=4]
        assert all(row['seed']!=r['seed'] for row,_,_ in train)
        cv2.setRNGSeed(seed)
        a=np.concatenate([v[np.linspace(0,len(v)-1,12,dtype=int)] for s,v,b in train])
        y=np.repeat([int(s['valid'] is not None) for s,v,b in train],12).astype('i')
        assert len(np.unique(y))==2
        forest=cv2.ml.RTrees_create()
        forest.setMaxDepth(5);forest.setMinSampleCount(6);forest.setActiveVarCount(18)
        forest.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER,96,0.))
        assert forest.train(a,cv2.ml.ROW_SAMPLE,y)
        when=None;peak=None
        if len(x):
            votes=forest.getVotes(x,0)
            prob=votes[1:,np.flatnonzero(votes[0]==1)[0]]/votes[1:].sum(axis=1)
            peak=float(prob.max())
            for j in range(3,len(x)):
                if t[j]-t[j-3]<.49 and min(prob[j-3:j+1])>=.8:
                    when=float(t[j]);break
        ok=r['valid'] is not None and when is not None and r['valid']<=when
        got.append(dict(run=r['id'],scene=r['seed'],valid=r['valid'],count=len(x),first=when,peak=peak,good=ok,invalid=(when is not None and not ok)))
    return got
if __name__=='__main__':
    rows=read(O/'GalBot-other-seat.json')
    assert len(rows)==24 and len(set(r['seed'] for r in rows))==19
    with ThreadPoolExecutor(3) as pool:items=list(pool.map(collect_case,rows))
    results={seed:test(items,seed) for seed in (3401,3402)}
    lines=['# Learned box check on previously recorded releases','',stamp()+' · [System](GalBot-final-plan.md) · [Reference detectors](GalBot-other-seat.md) · [Detailed outputs](GalBot-seat-learning.json)','',
           'A small random forest classifies the projected box patch using intensity and edge features. The other tray supplies the reference, so a sponge detection is unnecessary. Each training recording contributes 12 patches from two seconds after release onward. All recordings from the evaluated scene are excluded. The classifier requires four consecutive observations at least 80% positive by tree vote. Missing views count as abstentions. The simulator only supplies labels after the rollout.','',
           'There are 24 recordings from 19 scenes, including 13 verified placements. Two seeds use the same recordings. These are offline checks on compressed videos. The number of examples is too small to certify a deployed gate.','',
           '| Fit | Correct approvals | Incorrect or early | Abstained |','|---|---|---|---|']
    for seed,v in results.items():
        lines.append(f"| {seed} | {sum(r['good'] for r in v)}/13 | {sum(r['invalid'] for r in v)} | {sum(r['first'] is None for r in v)}/24 |")
    lines+=['','| Trial | Seed | Verified box time | Views | Approval 3401 | Approval 3402 |','|---|---|---|---|---|---|']
    for a,b in zip(*results.values()):
        lines.append('| '+' | '.join(map(str,[a['run'],a['scene'],a['valid'],a['count'],a['first'],b['first']]))+' |')
    atomic(O/'GalBot-seat-learning.md','\n'.join(lines)+'\n')
    atomic(O/'GalBot-seat-learning.json',json.dumps(results,indent=2))
    print('\n'.join(lines[8:12]+lines[-4:]),flush=True)
