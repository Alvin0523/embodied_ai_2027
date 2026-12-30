"""Compare the first 11 seconds of commanded motion using time-aligned windows."""
import numpy as np
from pathlib import Path
import json, csv, time, os, io, traceback, fcntl
from progress_watch import O, atomic
J=Path('out/joint-pilot')
def row(a):
    assert a.ndim==2 and a.shape[1]==20 and len(a)>=550 and np.isfinite(a).all()
    v=a[:550,16:]@np.array([[1,-1,-1],[1,1,1],[1,1,-1],[1,-1,1]],np.float32)/4
    moving=np.linalg.norm(v[:,:2],axis=1)
    yaw=v[:250,2]
    yaw=yaw[np.abs(yaw)>.1]
    step=np.linalg.norm(np.diff(a[:550,7:10],axis=0),axis=1)*1000
    boundary=np.arange(1,550)%4==0
    return dict(speed_first_7=float(moving[:350].mean()),moving_7_to_11=float((moving[350:]>.02).mean()),
        yaw_reversals_5=int((yaw[1:]*yaw[:-1]<0).sum()),wrist_p50_mm=float(np.median(step)),
        boundary_p50_mm=float(np.median(step[boundary])),within_p50_mm=float(np.median(step[~boundary])),
        wrist_p95_mm=float(np.percentile(step,95)),close_seconds_11=float((a[:550,15]<0).sum()/50))
def baseline():
    dest=J/'motion-reference.json'
    if not dest.exists():
        from ground_data import load,ids
        dev=ids('dev')
        assert len(dev)==49
        data=[dict(group='development',source=str(i),stable='',**row(load(i)[1])) for i in dev]
        for p in sorted(Path('out/grounded/eval').glob('control-*/trial-*/diagnostics.json')):
            m=json.loads(p.read_text())
            a=np.load(p.with_name('trace.npy'))[:,-80:].reshape(-1,20)
            data.append(dict(group='incumbent',source=p.parent.parent.name+'/'+p.parent.name,stable=int(m['points']['1b_lid_stable_open']),**row(a)))
        assert len(data)==55
        atomic(dest,json.dumps(data))
    return json.loads(dest.read_text())
def collect(base):
    rows=list(base)
    for p in sorted((J/'results').glob('autonomous-*/summary.json')):
        m=json.loads(p.read_text())
        a=np.load(p.with_name('trace.npz'))['cmd'][:m['sim_steps']]
        rows.append(dict(group=m['mode']+'-'+str(m['step']),source=p.parent.name,stable=int('1b_lid_stable_open' in m['scores']),**row(a)))
    out=io.StringIO()
    writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    atomic(O/'GalBot-motion.csv',out.getvalue())
    groups={}
    for name in dict.fromkeys(r['group'] for r in rows):
        batch=[r for r in rows if r['group']==name]
        groups[name]=dict(n=len(batch),**{k:round(float(np.median([r[k] for r in batch])),4) for k in list(rows[0])[3:]})
    atomic(J/'motion.json',json.dumps(groups,indent=1))
    print(time.ctime(),len(rows)-55,'autonomous traces',flush=True)
    return len(rows)>=63
if __name__=='__main__':
    lock=open(J/'motion.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    base=baseline()
    while time.time()<float(Path('out/galbot-live/deadline').read_text()) and not (J/'STOP').exists():
        try:
            if collect(base):break
        except Exception:traceback.print_exc()
        time.sleep(25)
