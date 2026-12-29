"""Isolated evaluation for later phases. Only the local runner calls report after server exit."""
from pathlib import Path
import json,os,math,struct
def arm(dst,cut):
    path=Path(dst).resolve()/'measurements.jsonl'
    assert path.parent.is_dir() and not path.exists() and cut>=50
    script=Path(__file__).resolve().parents[1]/'pilot/frontier-measure.sh'
    assert os.access(script,os.X_OK)
    os.environ.update(PYTHON_BIN=str(script),FRONTIER_START=str(int(cut)-49),FRONTIER_METRICS=str(path))
def meets_dwell(n):
    # Same step and float32 accumulation as _hold. At 50 Hz, sample 50 rounds down.
    f32=lambda x:struct.unpack('f',struct.pack('f',x))[0]
    t=0.
    for _ in range(n):
        t=f32(t+f32(.02))
        if t>=1.:return True
    return False
def span(flags):
    best=run=0
    for v in flags:
        run=run+1 if v else 0
        best=max(run,best)
    return best,run
def report(dst,cut,steps):
    path=Path(dst)/'measurements.jsonl'
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    assert [r[0] for r in rows]==list(range(cut-49,steps+1))
    assert all(len(r)==11 and abs(r[1]-.02)<1e-7 and all(math.isfinite(v) for v in r) for r in rows)
    a,b=rows[:50],rows[50:]
    assert len(b)>=50
    ref=max(x[10] for x in a)
    peak=max(x[10] for x in b)
    fresh=[x[10]-ref>=.01 for x in b]
    lift=next((i for i,v in enumerate(fresh) if v),None)
    settled=[lift is not None and i>lift and r[7] for i,r in enumerate(b)]
    best,final=span([x[3] for x in b]); h,end=span(settled)
    return dict(diagnostic_only=True,steps_after_cut=len(b),
      wipe_stage_done=bool(b[-1][8]),replacement_stage_done=bool(b[-1][9]),
      lid_start=round(a[-1][2],5),lid_end=round(b[-1][2],5),
      open_through_prior_second=all(x[4] for x in a),open_at_cut=bool(a[-1][2]>=.4),
      closed_longest_s=best/50,closed_final_s=final/50,
      returned_closed_one_second=bool(a[-1][2]>=.4 and meets_dwell(final)),
      elevated_at_cut=max(x[5] for x in a)>=.01,new_lift_mm=round(1000*(peak-ref),3),
      new_lift_at=None if lift is None else b[lift][0],
      longest_lift_s=span(fresh)[0]/50,target_end_mm=round(1000*b[-1][6],2),
      target_longest_s=h/50,target_final_s=end/50,settled_after_lift=bool(meets_dwell(end) and max(x[5] for x in a)<.01))
