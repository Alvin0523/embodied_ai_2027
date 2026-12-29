"""Matched assisted alignment restarts. Only a public controller runs after the cut."""
from pathlib import Path
from hashlib import sha256
import json
import os
import sys

OUT=Path('out/recheck/night-wipe')
SOURCES=(
    ('evening/wipe/93713/1',3828,'3bda0d25f3dc60c08d9d480cf048a39b7075daefdb35de28b8d4d9eeabebe8d5'),
    ('evening/wipe/93713/3',3812,'8b1e7c21796421d1125fda741062877910b133fabfeda9d499e51d032a78d2e4'),
    ('intent-wipe/93296/2',2364,'2f5c50e404205ce92a35877130d8d007304c82a6a13ce38792e8c02ae6bb7d1c'))
LIVE_STEPS=1120


def plan():
    return [dict(origin=i,mode=m,scene=6361 if i==2 else 5962)
            for i in range(3) for m in ('direct','inward')]


def read(path):
    return json.loads(path.read_text())


def fixture(spec):
    import numpy as np
    assert spec in plan()
    name,cut,digest=SOURCES[spec['origin']]
    folder=Path('out/recheck')/name
    r=read(folder/'summary.json')
    transfer=read(Path(r['source'])/'summary.json') if spec['origin']<2 else r
    opening=read(Path(transfer['source'])/'summary.json')
    assert r['assisted'] and r['valid'] and r['fresh_handoff'] and r['lost'] is None
    assert spec['scene']==opening['scene']==transfer['scene']==r['scene']
    assert r['next_grip']==transfer['next_grip'] and r['steps']>cut>r['next_grip']+124
    if spec['origin']<2:
        assert r['reason']=='alignment timeout' and r['mode']=='inset' and cut<r['halt']
        # Twelve updates to settle after the first measured XY match.
        ticks=[x[0] for x in read(folder/'entry.json') if x[1]<.01]
        assert ticks[0]+48==cut
    else:
        # First measured 30 mm entry of the previous retained reference.
        j=np.flatnonzero(np.load(folder/'anchor.npy')[:,3]<.030)[0]
        assert int(j)*4+transfer['transfer_at']==cut
    with np.load(folder/'trace.npz') as z:
        prefix=z['cmd'][:cut].astype('f')
    assert prefix.shape==(cut,20) and np.isfinite(prefix).all() and sha256(prefix.tobytes()).hexdigest()==digest
    closed=prefix[:,15]<0
    changes=np.flatnonzero(np.diff(np.r_[False,closed]))
    assert len(changes)==3 and changes[1:].tolist()==[opening['release_tick'],r['next_grip']]
    assert changes[0]%4==0 and changes[0]<opening['permit']<r['next_grip']
    return folder,r,dict(opening,next_grip=r['next_grip']),prefix,int(changes[0])


def evaluate(w,s,events,steps):
    from frontier_wipe import ordered
    hits={e['point']:float(e['sim_time_s']) for e in events if e['type']=='score_point'}
    valid=bool(w.armed and ordered(s,hits,w.cut) and
               not any(k.startswith('4b_wipe_') and t<w.cut/50 for k,t in hits.items()))
    stop=min(t for t in (w.lost,w.halt,steps) if t is not None)
    floor=hits.get('4b_wipe_floor',float('inf'))*50
    wall=hits.get('4b_wipe_wall_x_pos',float('inf'))*50
    clear=bool(valid and w.clear is not None and w.clear<stop and w.touch is not None
               and w.down is not None and w.down+25<=floor<=w.clear)
    retained=bool(valid and w.halt is None and w.lost is None and w.gate.retained()
                  and steps==w.cut+LIVE_STEPS)
    side=bool(clear and w.wall is not None and w.wall+25<=wall<stop)
    credited=(['4b_wipe_floor'] if clear else [])+(['4b_wipe_wall_x_pos'] if side else [])
    return dict(valid=valid,scores=hits,credited=credited,
                retained_at_withdrawal=clear,retained_candidate=retained,
                floor_with_retention=clear and retained,
                wall_with_retention=side and retained and w.phase=='finished')


def trial(index):
    from evening_budget import alive
    if not __debug__ or not alive() or (OUT/'STOP').exists():
        raise RuntimeError('Outside experiment window')
    import numpy as np
    from benchmark import run
    from heading_trace import Record
    from confirm_watch import atomic
    from night_wipe_policy import Lower
    spec=plan()[index]
    folder,r,s,prefix,first=fixture(spec)
    dst=OUT/os.environ['SLURM_ARRAY_JOB_ID']/str(index)
    dst.mkdir(parents=True,exist_ok=False)
    w=Lower(prefix,first,s['next_grip'],spec['mode'])
    model=Record(w)
    limit=w.cut+LIVE_STEPS
    print('ASSISTED only',spec,w.cut,limit,flush=True)
    result=run(model,dst/'run',4,limit,rate=50,local_scene_seed=spec['scene'])
    steps=result['steps']
    model.save(dst/'robot.npz',4)
    cmd=np.concatenate(w.cmd)[:steps]
    np.savez(dst/'trace.npz',cmd=cmd)
    atomic(dst/'wrist-evidence.json',json.dumps(w.gate.samples))
    atomic(dst/'entry.json',json.dumps(w.log))
    atomic(dst/'orientation.json',json.dumps(w.attitude))
    events=[json.loads(line) for line in next(dst.rglob('events.jsonl')).read_text().splitlines()]
    sent=np.array([e['values'] for e in events if e['type']=='action'])
    assert sent.shape==cmd.shape and np.allclose(sent,cmd,rtol=1e-5,atol=1.e-5)
    verify(w,cmd)
    summary=dict(assisted=True,trial=index,**spec,source=str(folder),cut=w.cut,steps=steps,limit=limit,
                 prefix_sha256=sha256(prefix.tobytes()).hexdigest(),next_grip=s['next_grip'],
                 armed=w.armed,fresh_handoff=w.armed,begin_descent=w.down,contact=w.touch,
                 lift=w.lift,cleared_at=w.clear,wall_start=w.wall,wall_proxy=w.wall_touch,
                 lost=w.lost,halt=w.halt,reason=w.reason,phase=w.phase,
                 axis_error_at_cut=w.attitude[0][1],min_axis_error=min(r[1] for r in w.attitude),
                 **evaluate(w,s,events,steps))
    atomic(dst/'summary.json',json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


def verify(w,cmd):
    import numpy as np
    assert np.array_equal(cmd[:w.cut],w.prefix) and np.isfinite(cmd).all()
    assert (cmd[w.cut:,15]<0).all() and (cmd[w.cut:,16:]==0).all()
    assert (cmd[w.cut:,:7]==cmd[w.cut-1,:7]).all() and (cmd[w.cut:,10:16]==cmd[w.cut-1,10:16]).all()
    assert np.max(np.abs(np.diff(cmd[w.cut-1:,7:10],axis=0)))<=w.rate+1e-6
    if w.halt is not None:
        assert (cmd[w.halt:,7:10]==cmd[w.halt-1,7:10]).all()


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        from night_wipe_check import check
        check()
    elif sys.argv[1:]==['--plan']:
        print(json.dumps(plan(),indent=2))
    elif sys.argv[1:] in ([],['night-wipe']):
        trial(int(os.environ['SLURM_ARRAY_TASK_ID']))
    else:
        raise ValueError('Use --check, --plan or a Slurm array')
