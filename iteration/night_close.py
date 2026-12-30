"""Live assisted side-approach test. A full simulator episode starts at reset.

The opening, extraction and replacement prefix is replayed from commands.
There is no simulator shortcut, restore, state injection or task-state input.
The subsequent transfer and optional stroke are live public-sensor feedback.
"""
import json
import os
import sys
from hashlib import sha256
from pathlib import Path
import numpy as np
from frontier_stage_audit import arm,report,span,meets_dwell
from night_start import allowed
from night_close_policy import Approach,OUT

LIMIT=2100
SOURCES=(
    (0,3724,'91c5f170c72971148982b7ce622ee034a53cbff9c08af4a187944db373e148bb'),
    (2,3716,'c7df91b377b3ea25995d26cd4759e691e847e7b24afe86bf6c4b079f3d03be86'),
)


def plan():
    return [dict(source=k,scene=1217,cut=cut,prefix_sha256=digest,mode=mode,steps=LIMIT)
            for mode in ('clear','side','press') for k,cut,digest in SOURCES]


def fixture(spec):
    assert spec in plan()
    folder=OUT.parent/'evening/install/93712'/str(spec['source'])
    r=json.loads((folder/'summary.json').read_text())
    assert r['scene']==spec['scene'] and r['assisted'] and r['physical_placement']
    assert not r['failure'] and r['valid_prefix'] and r['hand_clear']
    assert r['meter_start']<r['cut']<r['release']<r['unloaded']<r['exit_tick']
    assert r['exit_tick']+64==spec['cut']
    with np.load(folder/'trace.npz') as z:
        cmd=z['cmd'][:spec['cut']].astype('f')
    assert cmd.shape==(spec['cut'],20) and np.isfinite(cmd).all()
    assert sha256(cmd.tobytes()).hexdigest()==spec['prefix_sha256']
    assert (cmd[r['meter_start']:r['release'],15]<0).all()
    assert (cmd[r['release']:,14:16]>0).all() and (cmd[r['release']:,16:]==0).all()
    return folder,r,cmd


def check_meter(m,rows):
    # Run after the simulator exits. The independent meter cannot influence
    # control. Require a continuous valid installed state before movement.
    samples={v[0]:v for v in rows}
    cut=m.cut
    before=[samples[t] for t in range(cut-50,cut+1)]
    after=[row for row in rows if row[0]>cut]
    assert len(after)>=51
    lifted=any(samples[t][5]>.08 for t in range(m.pickup+1,m.release))
    seated=all(x[7] and x[6]<=.05 for x in before)
    open_lid=all(x[4] for x in before)
    retained=all(x[7] and x[6]<=.05 for x in after)
    kept_inside=all(x[6]<=.05 for x in after)
    stable_close=span([x[3] for x in after])
    first=next((x[0] for x in after if x[2]<=.005),None)
    rebound=bool(first and any(x[2]>.01 for x in after if x[0]>first))
    return dict(pre_lift=lifted,pre_seated=seated,pre_stable_open=open_lid,
        eligible_physical_start=lifted and seated and open_lid,official_stage5_at_cut=bool(before[-1][9]),
        maximum_part_distance_mm=round(1000*max(x[6] for x in after),3),position_kept=kept_inside,
        undisturbed=retained,disturbance_at=next((x[0] for x in after if not x[7] or x[6]>.05),None),
        initial_lid=before[-1][2],minimum_lid=min(x[2] for x in after),final_lid=after[-1][2],
        first_near_shut=first,rebound=rebound,stable_closed_ticks=stable_close[1],
        stable_end=meets_dwell(stable_close[1]))


def validate(m,sent):
    a=sent[m.cut:]
    assert np.array_equal(sent[:m.cut],m.prefix)
    assert np.isfinite(a).all() and (a[:,14:16]>0).all()
    assert np.max(abs(a[:,16:]))<=1.
    until=m.started or len(sent)
    assert not sent[m.cut:until,16:].any()
    if m.mode=='clear':assert not a[:,16:].any()
    if m.arrival:assert not sent[m.arrival:,16:].any()
    if m.press_at:assert m.accepted and m.mode=='press' and m.press_at>m.accepted>=m.arrival


def clearance(m,steps):
    # A commanded retraction is insufficient. Verify actual wrist-tip motion
    # and a steady final 51-tick window of separation before counting a press.
    right=bool(m.started and all(p['tip'][1][2]>=m.anchor[2]+.18
               for p in m.log if p['tick']>=m.started))
    if not (m.finished and m.finished<=steps-51 and m.stage=='done' and not m.cause):
        return dict(right_clear=right,left_clear=False)
    stroke=[p['tip'][0][2] for p in m.log if m.press_at<=p['tick']<=m.withdraw_at]
    late=[p for p in m.log if p['tick']>=steps-52]
    descent=float(stroke[0]-min(stroke))
    recovered=float(min(p['tip'][0][2] for p in late)-min(stroke))
    left=bool(len(late)>=13 and descent>=.08 and recovered>=.08
              and all(max(abs(g) for g in p['grip'])<.45 for p in late))
    return dict(right_clear=right,left_clear=left,descent_m=descent,recovered_m=recovered)


def run(index):
    from benchmark import run as benchmark_run
    from heading_trace import Record
    assert __debug__ and allowed(OUT) and 0<=index<len(plan())
    spec=plan()[index]
    assert json.loads((OUT/'plan.json').read_text())==plan()
    folder,record,a=fixture(spec)
    m=Approach(a,record['meter_start'],record['release'],spec['mode'])
    dst=OUT/os.environ['SLURM_ARRAY_JOB_ID']/str(index)
    dst.mkdir(parents=True,exist_ok=False)
    assert allowed(OUT)
    rec=Record(m)
    arm(dst,m.pickup)
    result=benchmark_run(rec,dst/'run',4,m.cut+spec['steps'],rate=50,local_scene_seed=spec['scene'])
    rec.save(dst/'robot.npz',4)
    sent=np.concatenate(m.cmd)
    events=[json.loads(x) for x in next(dst.rglob('events.jsonl')).read_text().splitlines()]
    actual=np.asarray([e['values'] for e in events if e['type']=='action'])
    assert len(actual)==len(sent)==result['steps'] and np.allclose(sent,actual,atol=1e-5,rtol=1e-5)
    validate(m,sent)
    points={e['point']:e['sim_time_s'] for e in events if e['type']=='score_point'}
    physics=report(dst,m.pickup,len(sent))
    evidence=check_meter(m,[json.loads(x) for x in (dst/'measurements.jsonl').read_text().splitlines()])
    valid=bool(m.handoff and evidence['eligible_physical_start'] and
               points.get('3_part_in_box_stable',float('inf'))<m.pickup/50)
    hand=clearance(m,len(sent))
    clear_end=bool(hand['right_clear'] and hand['left_clear'])
    complete=bool(valid and clear_end and evidence['undisturbed'] and evidence['stable_end']
                  and not evidence['rebound'] and evidence['first_near_shut'] is not None
                  and evidence['first_near_shut']>=m.press_at)
    summary=dict(assisted=True,pre_wipe=True,diagnostic_only=True,source=str(folder),scene=spec['scene'],
        index=index,mode=m.mode,cut=m.cut,steps=len(sent),valid_prefix=valid,
        handoff=m.handoff,clearance=m.right_clear,base_ready=m.started,side_arrived=m.arrival,
        side_view=m.accepted,stroke_at=m.press_at,withdrawal=m.withdraw_at,
        finished=m.finished,early_withdrawal=m.fit_stop,stage=m.stage,failure=m.cause,
        physical_press_closed=complete,hand=hand,measurements=evidence,physics=physics,events=points,
        note='Recorded install prefix before wiping, followed by live control. No closure points inferred.')
    np.savez_compressed(dst/'trace.npz',cmd=sent)
    (dst/'control.json').write_text(json.dumps(m.log,allow_nan=False))
    (dst/'history.json').write_text(json.dumps(m.history,allow_nan=False))
    (dst/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(summary,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        from night_close_check import check
        check()
    else:
        assert not sys.argv[1:]
        run(int(os.environ['SLURM_ARRAY_TASK_ID']))
