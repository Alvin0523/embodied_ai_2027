"""Assisted chamber entry. Hold the hand above the rim until it is aligned.

Replay ends on the first 120 mm public anchor-distance crossing in 93296.
Both variants use the same live W12 descent, pressure and withdrawal policy.
No simulator feedback. The recorded scores are read only after each run.
"""
from pathlib import Path
import json
import os
import sys
from hashlib import sha256


def plan():
    return [dict(source=i,mode=m,scene=(6361 if i==2 else 5962))
            for i in (0,1,2) for m in ('align','inset') if i!=2 or m=='align']


PREVIOUS = Path('out/recheck/intent-wipe/93296')
DIGEST = ('2f0c9527e99112812b9269d5323d7b80bd129fd41f488cc093ffd434214276c0',
          'd71794c62190266fdd85fad6f677b718f91dccfc7bb18f90540e0506d62830e2',
          '89608e442ba47b21bc6216c31afba69ed9b6bb2eae3a4641cbaf35b11bc8c4e4')
BUDGET=1120


def fixture(spec):
    import numpy as np
    from frontier_wipe import read
    index=spec['source']
    folder=PREVIOUS/str(index)
    s=read(folder/'summary.json')
    prior=read(Path(s['source'])/'summary.json')
    assert s['scene']==spec['scene']==prior['scene'] and s['valid'] and s['assisted']
    a=np.load(folder/'anchor.npy')
    tick=int(s['transfer_at']+4*np.flatnonzero(a[:,3]<=.120)[0])
    assert s['next_grip']<tick and (s['lost'] is None or s['lost']>tick)
    with np.load(folder/'trace.npz') as z:
        prefix=z['cmd'][:tick].astype('f')
    assert prefix.shape==(tick,20) and sha256(prefix.tobytes()).hexdigest()==DIGEST[index]
    assert (prefix[s['next_grip']:,15]<0).all()
    assert (prefix[prior['release_tick']:s['next_grip'],15]>0).all()
    return folder,s,prior,prefix


def trial(i):
    from evening_budget import BASE,alive
    root=BASE/'wipe'
    assert __debug__ and alive() and not (root/'STOP').exists()
    import numpy as np
    from wipe_trial import Wipe,Record,run,atomic,read
    from frontier_wipe import Transfer,ordered
    from evening_wipe_entry import Entry
    spec=read(root/'plan.json')[i]
    assert spec in plan()
    folder,s,prior,prefix=fixture(spec)
    dst=root/os.environ['SLURM_ARRAY_JOB_ID']/str(i)
    dst.mkdir(parents=True,exist_ok=False)
    cut=len(prefix)
    wipe=Wipe(0,prefix,s['next_grip'])
    wipe.cut,wipe.prefix=cut,prefix
    anchor=Entry(spec['mode'])
    wipe.anchor=anchor
    live=Transfer(wipe)
    anchor.gate=live.gate
    model=Record(live)
    print('Assisted high alignment',spec,cut,flush=True)
    limit=cut+BUDGET
    result=run(model,dst/'run',4,limit,rate=50,local_scene_seed=s['scene'])
    model.save(dst/'robot.npz',4)
    issued=np.concatenate(wipe.cmd)[:result['steps']]
    np.savez(dst/'trace.npz',cmd=issued,log=np.asarray(wipe.log))
    np.save(dst/'anchor.npy',np.asarray(anchor.log))
    atomic(dst/'wrist-evidence.json',json.dumps(live.gate.samples))
    atomic(dst/'entry.json',json.dumps(anchor.tracking))
    events=[json.loads(line) for line in next(dst.rglob('events.jsonl')).read_text().splitlines()]
    hits={e['point']:e['sim_time_s'] for e in events if e['type']=='score_point'}
    acted=np.array([e['values'] for e in events if e['type']=='action'])
    assert acted.shape==issued.shape and np.allclose(acted,issued,rtol=1e-5,atol=1e-5)
    assert np.array_equal(issued[:cut],prefix) and (issued[cut:,15]<0).all()
    assert (issued[cut:,16:]==0).all()
    valid=bool(live.passed and wipe.armed and ordered(dict(prior,next_grip=s['next_grip']),hits,cut))
    lost=wipe.failed
    end=min(t for t in (lost,anchor.halt,result['steps']) if t is not None)
    credited=[k for k,t in hits.items() if valid and k.startswith('4b_wipe_')
              and anchor.allowed is not None and (anchor.allowed+25)/50<=t<end/50]
    sustained=bool(valid and lost is None and anchor.halt is None and live.gate.retained()
                   and result['steps']==limit)
    withdrawal=getattr(anchor,'withdraw',None)
    cleared=bool(withdrawal is not None and anchor.log[-1][4]-anchor.log[withdrawal][4]>.06)
    row=dict(assisted=True,trial=i,source=str(folder),scene=s['scene'],mode=spec['mode'],
             cut=cut,next_grip=s['next_grip'],limit=limit,steps=result['steps'],
             prefix_sha256=DIGEST[spec['source']],valid=valid,armed=wipe.armed,
             fresh_handoff=live.passed,lost=lost,begin_descent=anchor.allowed,
             halt=anchor.halt,reason=anchor.reason,contact_index=getattr(anchor,'contact_index',None),
             withdraw_index=withdrawal,cleared=cleared,scores=hits,credited=credited,
             retained_candidate=sustained,floor_with_retention=sustained and cleared and '4b_wipe_floor' in credited,
             prior_lost=s['lost'],prior_floor_with_retention=s['floor_with_retention'])
    atomic(dst/'summary.json',json.dumps(row,indent=2))
    print(json.dumps(row),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        from evening_wipe_check import check
        check()
    elif not sys.argv[1:]:
        trial(int(os.environ['SLURM_ARRAY_TASK_ID']))
    else:
        raise ValueError('Use --check or submit the wipe plan')
