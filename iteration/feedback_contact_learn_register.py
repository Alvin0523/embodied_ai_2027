"""Register randomized residual training separately from all score checks."""
from pathlib import Path
import json,random,fcntl
from feedback_panel_seeds import known,groups,digest,ROOT
from feedback_pack_panel import REGISTER
from confirm_watch import atomic
from hybrid_launch import H,D
R=H.parent/'contact-learning'
def register():
    R.mkdir(parents=True,exist_ok=True)
    with (D/'match-submit.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        file=R/'registered.json'
        assert digest(ROOT/'seeds.json')==REGISTER
        panel=json.loads((ROOT/'seeds.json').read_text())['cases']
        excluded,n=known()
        prior=set(excluded)|set(panel['reserved'])|set(panel['matched'])
        if not file.exists():
            keys=list(sorted(set(range(10001))-prior))
            a=random.Random(202612291749)
            b=random.Random(409168327)
            a.shuffle(keys)
            assignments=[]
            for pair,x in enumerate(keys[:24]):
                first=b.getrandbits(1)
                for k in (0,1):
                    assignments.append(dict(pair=pair,start=x,arm=first^k,prob=.5))
            obj=dict(training=assignments,probe=keys[24:36],excluded=sorted(prior),
                     panel_registration=REGISTER,budget=48,
                     outcome='Y+ credited after the decision with retained grip and normal withdrawal',
                     model='Binary residual, no change or up to 16 mm toward the centre, before contact only',
                     arms='One per condition, independently randomized order within a pair',
                     fit='One on-policy REINFORCE update with a fixed 0.5 baseline, then disjoint validation')
            atomic(file,json.dumps(obj,sort_keys=True,indent=2))
        a=json.loads(file.read_text())
        starts={row['start'] for row in a['training']}
        assert len(starts)==24 and not starts.intersection(a['excluded'])
        assert len(set(a['probe']))==12 and not starts.intersection(a['probe'])
        assert not set(a['probe']).intersection(a['excluded'])
        for i in range(24):
            u,v=a['training'][2*i:2*i+2]
            assert u['pair']==v['pair']==i and u['start']==v['start'] and u['arm']+v['arm']==1
        print(digest(file),len(starts),len(a['probe']),len(a['excluded']))
if __name__=='__main__':register()
