"""Diagnostic using archived cameras and public observations only."""
from pathlib import Path
import numpy as np,cv2
from night_chain import save,read
from night_chain_angle_policy import AngleSeat,ContinuousSeat
from night_chain_probe import evening,archive,frames

ROOT=Path('out/recheck/night-chain-angle')

def review(item):
    f,s,t,packed=item
    z=np.load(f.with_name('robot.npz'))
    old,new=ContinuousSeat(),AngleSeat()
    first=[None,None];lost=[None,None];seen=[0,0];votes=[0,0];last=None;opening=0
    stop=245 if packed else read(f)['steps']-t
    for k,q,rgb in frames(f,t,range(4,stop,4)):
        angle=z['g'][(t+k)//4,1]
        opening=opening+1 if angle<.6 else 0
        im=cv2.resize(cv2.resize(rgb,(96,96),interpolation=cv2.INTER_AREA),(64,64),interpolation=cv2.INTER_AREA)[26:60,25:62].astype('f')
        delta=float(abs(last-im).mean()) if last is not None else 255.
        last=im
        for i,g in enumerate([old,new]):
            vote=g.update(rgb,q,angle,k)
            if g.log and g.log[-1][0]==k:seen[i]+=1
            if g.lost and lost[i] is None:lost[i]=k
            votes[i]=votes[i]+1 if opening>=12 and vote and delta<6. else 0
            if votes[i]>=4 and first[i] is None:first[i]=k
        if old.lost and new.lost:break
    summary=read(f)
    pack=summary.get('events',summary.get('scores',{})).get('3_part_in_box_stable')
    result=dict(path=str(f),scene=s,tick=t,until=k,seen=seen,lost=lost,permit=first,
                fallback=sum(x['fallback'] for x in new.events),pack=pack,
                valid=[bool(a and pack and (t+a)/50>=pack) for a in first],history=new.events)
    if any(first):print(s,t,pack,first,seen,lost,result['valid'],flush=True)
    return result

def regression():
    from concurrent.futures import ThreadPoolExecutor
    cv2.setNumThreads(1)
    ROOT.mkdir(parents=True,exist_ok=True)
    files=[(Path(r['path']),r['scene'],r['tick'],bool(r['pack'])) for r in read(ROOT/'release-list.json')]
    with ThreadPoolExecutor(max_workers=3) as pool:
        data=list(pool.map(review,files))
    save(ROOT/'recheck.json',data)
    totals=dict(records=len(data),packed=sum(bool(x['pack']) for x in data),
                  correct=[sum(x['valid'][i] for x in data) for i in range(2)],
                  bad=[sum(bool(x['permit'][i]) and not x['valid'][i] for x in data) for i in range(2)])
    print(totals,flush=True)
    save(ROOT/'aggregate.json',totals)
if __name__=='__main__':regression()
