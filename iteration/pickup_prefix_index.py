"""Build an index of replayable command prefixes, for assisted diagnostics only.
No state restoration or score-conditioned control, no rows for training or final evaluation.
"""
from pathlib import Path
import json, hashlib, numpy as np
from confirm_watch import O,S,read,atomic
from collections import Counter
def build():
    out=[]; rejected=Counter();scenes=set()
    for i in (14,15,16,17,18,19,20,26,27):
        stage='guardedC'+str(i)
        files=sorted((S/stage).glob('*/summary.json'))
        assert len(files)==8 and len({read(f)['k'] for f in files})==8
        for path in files:
            r=read(path)
            assert not r.get("assisted") and r['stage']==stage
            t=r['permit'];stable=r['scores'].get('1b_lid_stable_open')
            if t is None:rejected['no pickup permission']+=1;continue
            if r.get('premature') or stable is None or stable*50>t:
                rejected['permission before stable opening']+=1;continue
            assert t%4==0 and t>12
            with np.load(path.parent/'trace.npz') as trace,np.load(path.parent/'robot.npz') as robot:
                assert int(robot['stride'])==4
                a=trace['cmd'][:t]; finger=robot['g'][t//4-2:t//4+1,1]
            assert a.shape==(t,20) and np.isfinite(a).all() and len(finger)==3
            if not ((a[:,15]>0).all() and (abs(finger)<.15).all()):
                rejected['right hand not continuously commanded open or readings not open']+=1
                continue
            s=r['scene_seed']
            out.append(dict(stage=stage,k=r['k'],seed=s,cut_exclusive=t,first_per_seed=s not in scenes,
                seconds=t/50,stable_at=stable,source=str(path.parent/'trace.npz'),command_key='cmd',
                prefix_sha256=hashlib.sha256(a.tobytes()).hexdigest()))
            scenes.add(s)
    assert len(out)+sum(rejected.values())==72
    summary=dict(recordings=72,accepted=len(out),distinct_scene_seeds=len(scenes),rejected=dict(rejected))
    print(summary);print([(v['stage'],v['k'],v['seed']) for v in out if v['first_per_seed']])
    body=dict(summary=summary,scope='C14–20 and C26–27, frozen prior to C21 results. Assisted diagnostic only. The first qualifying recording per scene is ordered by batch and slot, without using subsequent outcomes. Replay must revalidate the stable lid and open fingers before counting the trial. Scores are for offline checks only.',records=out)
    atomic(O/'GalBot-pickup-prefixes.json',json.dumps(body,indent=2))
if __name__=='__main__':build()
