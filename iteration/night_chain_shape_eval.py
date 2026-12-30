"""Offline shadow evaluation only. Never commands motion or infers a score."""
from collections import deque
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from night_chain import save,read
from night_chain_shape_fit import ROOT,features,vote
from night_chain_shape_data import register
from night_chain_angle_policy import AngleSeat,ContinuousSeat
from night_chain_probe import frames

STAGES=['legacy','angle','visual_window','guarded_shape','union','union_with_clearance']

class Outline:
    """Independent score on each freshly registered overhead camera crop."""
    def __init__(self):
        self.models=[cv2.ml.RTrees_load(str(ROOT/f'ring-{s}.xml')) for s in (805,806)]
        self.threshold=read(ROOT/'training.json')['threshold']
        self.history=deque(maxlen=8)
        self.rows=[]
    def offer(self,rgb,q,t,seat):
        if not seat.events or seat.events[-1]['elapsed']!=t or seat.lost:
            self.history.clear()
            return False,False
        e=seat.events[-1]
        p=register(rgb,q)
        if p is None:
            self.history.clear()
            return False,False
        x=features(p[0])[None]
        score=min(vote(m,x)[0] for m in self.models)
        if self.history and t!=self.history[-1][0]+4:self.history.clear()
        self.history.append([t,score])
        signal=bool(len(self.history)==8 and min(a[1] for a in self.history)>self.threshold)
        dx,dy,radial=e['ring']
        stable=bool(t>=92 and len(seat.history)==16 and len(seat.window)==12 and
                    seat.log[-1][4]<.025 and e['rise']>.035)
        # Preserve geometric support. Strong similarity to expert imagery never
        # overrides an off-center or geometrically unsupported disc.
        geometry=bool(abs(dx)<=12 and abs(dy)<=12 and radial>=.52 and (e['edge'] or e['centered']))
        eligible=signal and stable and geometry
        self.rows.append([t,score,dx,dy,radial,e['rise'],int(stable),int(geometry),int(eligible)])
        return signal,eligible

def review(r):
    f=Path(r['path']);t=r['tick'];z=np.load(f.with_name('robot.npz'))
    old=ContinuousSeat();seat=AngleSeat();shape=Outline()
    votes=np.zeros(len(STAGES),int);first=[None]*len(STAGES);last=None;opening=0
    baseline=read(f)
    z0=float(z['p'][t//4+1,1,2])
    # Same 244 ticks on packed records as the prior screen. Follow every negative
    # to recorded termination or permanent, shared loss of evidence.
    stop=min(baseline['steps']-t,245) if r['pack'] else baseline['steps']-t
    for k,q,rgb in frames(f,t,range(4,stop,4)):
        angle=z['g'][(t+k)//4,1]
        opening=opening+1 if angle<.6 else 0
        im=cv2.resize(cv2.resize(rgb,(96,96),interpolation=cv2.INTER_AREA),(64,64),interpolation=cv2.INTER_AREA)[26:60,25:62].astype('f')
        delta=float(abs(last-im).mean()) if last is not None else 255.
        last=im
        a=old.update(rgb,q,angle,k)
        b=seat.update(rgb,q,angle,k)
        c,d=shape.offer(rgb,q,k,seat)
        clearance=z['p'][(t+k)//4,1,2]-z0>.090
        signal=np.array([a,b,c,d,b or d,clearance and (b or d)])
        votes=np.where(signal & (opening>=12) & (delta<6.),votes+1,0)
        for i in range(len(votes)):
            if votes[i]>=4 and first[i] is None:first[i]=k
        if old.lost and seat.lost:break
    valid=[bool(a and r['pack'] and r['pack']<=(t+a)/50) for a in first]
    result=dict(r,until=k,permit=first,valid=valid,observations=shape.rows)
    if any(first) or r['scene']==3541:print(r['scene'],r['tick'],r['pack'],first,flush=True)
    return result

def additional(f):
    rec=read(f);t=rec.get('release') or rec.get('release_tick')
    e=rec.get('events') or rec.get('scores')
    return dict(path=str(f),scene=rec.get('scene'),tick=t,pack=e.get('3_part_in_box_stable'))

def main():
    cv2.setNumThreads(1)
    archive=read(ROOT.parent/'night-chain-angle/release-list.json')
    independent=[additional(ROOT.parent/k/'summary.json') for k in
        ['evening/extended/94294/3','frontier-chain/93102/4','frontier-chain/93102/6',
         'night-handoff/94394/0','night-handoff/94394/1']]
    for name,items in [('independent',independent),('archive',archive)]:
        with ThreadPoolExecutor(max_workers=3) as pool:
            data=list(pool.map(review,items))
        save(ROOT/(name+'.json'),data)
        out={k:[sum(x['valid'][i] for x in data),
                   sum(x['permit'][i] is not None and not x['valid'][i] for x in data)] for i,k in enumerate(STAGES)}
        print(name,out,flush=True)
        save(ROOT/(name+'-results.json'),out)
if __name__=='__main__':main()
