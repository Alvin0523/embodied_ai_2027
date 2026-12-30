"""Offline public-stream intervention probes and synthetic integration contracts."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from hybrid_drop import Nudge,install,CAMS
from night_chain_probe import frames

D=Path('out/recheck/hybrid-sponge/drop')


def inputs(path,t):
    z=dict(np.load(path.with_name('robot.npz')))
    for e,q,rgb in frames(path,t,range(-8,1,4)):
        j=(t+e)//4
        assert np.array_equal(q,z['q'][j])
        yield dict(joint_pos=q,eef_pos=z['p'][j],eef_quat=z['r'][j],gripper_pos=z['g'][j],**{CAMS[0]:rgb})


def score(row):
    h=Nudge('nudge');t=row['tick']
    for i,obs in enumerate(inputs(Path(row['path']),t)):h.inspect(obs,t-8+4*i)
    shift=h.proposal()
    if h.valid:
        detail=dict(gap=h.gap,delta=h.delta.tolist(),z=float(h.pos[2]),
                    shift=None if shift is None else shift.tolist())
    else:detail=dict(gap=None,shift=None)
    return dict(row,**detail)


def contract(row,kind,fail=None):
    path=Path(row['path'])
    start=row['tick']
    obs=list(inputs(path,start))
    hold=torch.tensor(np.load(path.with_name('trace.npz'))['cmd'][start-1])
    assert hold[15]<0
    p=SimpleNamespace(cmd=[hold[None]]*((start-8)//4),pack_mode='original',release_tick=None)
    def approved(angle,wrist,entry):
        if fail=='recheck' and entry[0]>=start+24:return False
        return entry[0]>=start
    p.drop_gate=SimpleNamespace(dropped=False,update=approved,ready=0)
    def original(data,raw,arm):
        t=len(p.cmd)*4
        open_grip=p.drop_gate.update(data['gripper_pos'][1],arm,[t])
        cmd=hold.repeat(16,1)
        if open_grip:p.release_tick=t;cmd[:,15]=1.
        return cmd
    p.pack=original
    h=install(p,kind)
    shifts=[]
    for i in range(9):
        t=len(p.cmd)*4
        if i<3:data=obs[i]
        else:
            # Static known geometry. Change the peripheral pixel only to unit-test
            # the command state machine, never to simulate sensor outcomes.
            data={k:v.copy()for k,v in obs[-1].items()}
            if fail!='stale':data[CAMS[0]][0,0,0]^=i
            if fail=='load':data['gripper_pos'][1]=1.7;p.drop_gate.dropped=True
        cmd=p.pack(data,None,None)
        assert cmd.shape==(16,20) and torch.isfinite(cmd).all()
        if i>=2:
            assert torch.equal(cmd[0,9:15],hold[9:15])
            shifts.append((cmd[0,7:9]-hold[7:9]).numpy())
        p.cmd.append(cmd[:4])
        if fail in ['stale','load'] and i==3:
            assert not h.active and cmd[0,15]<0 and p.release_tick is None
            assert h.events[-1]['reason']=='support'
            break
        if i<8 or fail:assert cmd[0,15]<0 and p.release_tick is None
        else:assert cmd[0,15]>0 and p.release_tick==start+24
        if i>=2:assert not cmd[:,16:].any()
    v=np.array(shifts)
    if kind=='dwell':assert np.max(abs(v))==0.
    elif not fail:
        assert .010<np.linalg.norm(v[-1])<.016001
        assert np.max(np.linalg.norm(np.diff(v,axis=0),axis=1))<.005
    assert h.events[0]['event']=='begin' and h.events[-1]['event']==('resume' if fail else 'release')
    print('contract',kind,fail,h.events,flush=True)


def main():
    cv2.setNumThreads(1)
    rows=json.loads((D/'archive.json').read_text())
    old=set(r['path']for r in rows)
    for p in sorted(D.parent.parent.glob('hybrid/*/*/*/summary.json')):
        if str(p)in old:continue
        r=json.loads(p.read_text())
        if not r.get('release'):continue
        rows.append(dict(idx=len(rows),path=str(p),scene=r['scene'],tick=r['release'],pack=r['events'].get('3_part_in_box_stable')))
    with ThreadPoolExecutor(max_workers=3)as pool:
        result=list(pool.map(score,rows))
    (D/'checks.json').write_text(json.dumps(result,indent=2))
    for records in (result[:61],result[61:]):
        for success in [True,False]:
            subset=[r for r in records if bool(r['pack'])==success]
            print('preflight',len(records),'packed',success,len(subset),'proposal',[r['idx']for r in subset if r['shift'] is not None])
    for r in result[55:]:print(r)
    for variant in ['nudge','dwell']:contract(rows[59],variant)
    for fail in ['load','stale','recheck']:contract(rows[59],'nudge',fail)


if __name__=='__main__':main()
