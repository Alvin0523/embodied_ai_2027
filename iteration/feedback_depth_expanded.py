"""Independent checks of archived +X contacts, with the original depth fit locked."""
from pathlib import Path
import json
import numpy as np
from generalist_report import O
from feedback_depth_prospective import D,evaluate
from confirm_watch import atomic
def read(f):return json.loads(f.read_text())

def compare():
    fixed=read(O/'x-slip-frozen.json')
    folds=read(O/'GalBot-slide-observations.json')
    ours={a['key']:a for a in folds['archive']}
    keys=set()
    for a in fixed:
        k='_'.join(a['path'].split('/')[-2:])
        keys.add(k)
        assert (a['flag'],a['credit'],a['wall'],a['dwell'])==(ours[k]['correction'],ours[k]['contact'],ours[k]['wall'],ours[k]['dwell'])
    assert len(keys)==len(fixed)==170
    marks=read(D/'depth-prospective-142.json')
    test=marks['test']
    assert len(set(test))==len(test)==142 and not set(test)&set(marks['development'])
    estimator=read(D/'near-risk-34.json')
    model=[np.array(estimator[k])for k in ('mu','std','w','b')]
    assert estimator['trained']==34
    results=[]
    for k in test:
        a=read(D/'depth-wall-v1'/(k+'.json'))
        assert a['job']==k and a['model']==estimator['model']
        x=np.array([v['depth']for v in a['samples']])
        estimate=float(evaluate(np.r_[x.mean(0),x[-1]-x[0]],model))
        credit=bool(a['label'])
        flag=None
        if k in keys and a['ticks'][0]==ours[k]['dwell']-12:
            assert credit==ours[k]['contact']
            flag=ours[k]['correction']
        results.append(dict(id=k,success=credit,depth=estimate<.5,slip=flag))
    def count(data,key):
        miss=[r[key]for r in data if not r['success']]
        good=[r[key]for r in data if r['success']]
        return (sum(miss),len(miss),sum(good),len(good))
    assert count(results,'depth')==(33,45,19,97)
    paired=[r for r in results if r['slip']is not None]
    assert len(paired)>90
    lines=['# First wall detection comparison','',
           'The earlier depth check scored 20/21 on additional recorded presses. The expanded sample contains those cases. The same model correctly classified 111/142 without refitting. It missed 12 of the 45 failures and suggested another attempt on 19 of the 97 successes.',
           '','| Evidence | Cases | Misses detected | Successful contacts flagged |','|---|---:|---:|---:|']
    for label,data,name in [('Depth on later data',results,'depth'),('Depth on common cases',paired,'depth'),('Slip on common cases',paired,'slip')]:
        a,b,c,d=count(data,name)
        lines.append(f'| {label} | {len(data)} | {a}/{b} | {c}/{d} |')
    lines+=['','Depth Anything V2 Small was evaluated on four head-camera views per attempt. The slip rule reads the wrist position, jaw angle and visual grip checks. I verified all 170 archived time windows and flags against a separate implementation. The slip thresholds were chosen after studying earlier runs, including common cases. The comparison is retrospective and favors the slip rule. Assess new episodes separately before concluding that either method is more reliable.',
           '','[Frozen detector review](x-slip-review.md) · [Pilot results](GalBot-pilots.md) · [Per-run decisions](GalBot-depth-expanded.json)','']
    atomic(O/'GalBot-depth-expanded.md','\n'.join(lines))
    atomic(O/'GalBot-depth-expanded.json',json.dumps(results,indent=1))
    print(*lines[6:9],sep='\n')
if __name__=='__main__':compare()
