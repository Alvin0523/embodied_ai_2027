"""Regression tests against completed logs only. No camera score is fed back into inference."""
from grip_validation import *
import json,collections
def recheck():
    from carry_submit import O,atomic
    counts=collections.Counter()
    for f in S.glob('guarded*/*/summary.json'):
        r=read(f);p=f.parent
        if not (p/'guard.npy').exists() or r['stage'].startswith('guardedC'):continue
        if (p/'lid-motion.npy').exists():
            counts['lid_runs']+=1
            g,h=np.load(p/'guard.npy'),np.load(p/'lid-motion.npy')
            counts['previous_early']+=int(r['premature'])
            if r.get('transfer') is not None:
                allow=[i for i in np.where((h[:,1]>=10)&(h[:,2]==0))[0] if i>=35 and g[i-35:i+1,1].min()>.69 and i*4>=r['transfer']]
                if allow:
                    counts['would_admit']+=1
                    counts['would_admit_early']+=int(allow[0]*.08<r['scores'].get('1b_lid_stable_open',float('inf')))
        if not (p/'robot.npz').exists() or not (p/'trace.npz').exists():continue
        counts['grip_runs']+=1
        with np.load(p/'robot.npz') as z,np.load(p/'trace.npz') as t:
            g=z['g'][:,1];pose=t['pose'][:,1,2];c=t['cmd'][:,15]<0
        for suffix,rise,gap in [('',.105,1.72),('_revised',.08,1.66)]:
          hold=0
          for i in range(1,len(g)):
            hold=hold+1 if c[i*4-1] else 0
            if hold>=8 and pose[i]-pose[i-hold]>rise and min(g[i-2:i+1])>1. and max(g[i-2:i+1])<gap:
                counts['would_carry'+suffix]+=1
                counts['carry_before_lift_event'+suffix]+=int(i*.08<r['scores'].get('2_part_lifted_1cm',float('inf')))
                break
    print(counts)
    assert counts['would_admit_early']==0 and counts['would_admit'] and counts['would_carry']
    atomic(O/'GalBot-packing-replay.json',json.dumps(counts,indent=2))
if __name__=='__main__':recheck()
