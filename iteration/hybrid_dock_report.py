"""Paired development-only comparison. Explicitly count timeouts and unfinished runs."""
from pathlib import Path
import json, datetime
import numpy as np
from generalist_report import O, Z, save_file

def load(p):
    return json.loads(p.read_text())

def rows(root):
    plan=load(root/'plan.json')
    job=(root/'job.id').read_text().strip()
    for i, spec in enumerate(plan):
        path=root/job/str(i)
        if (path/'summary.json').exists():
            d=load(path/'summary.json')
            assert not d['assisted'] and spec['scene']==d['scene']
            yield (spec['scene'],spec['rng']),d,path,spec

def stats(row):
    valid=not (row.get('premature') or row.get('unsupported'))
    return np.array([int(valid and bool(row['stable'])),int(valid and row['verified_lift']),
      int(valid and row['verified_pack']),int(valid and row['verified_sponge']),
      int(valid and any(v and k.startswith('4b_wipe') for k,v in row['points'].items()))])

def report():
    h=Path('out/recheck/hybrid')
    old={k:(r,s) for k,r,_,s in rows(h/'panel-ref') if s['development_group']=='comparison'}
    assert len(old)==40
    lines=['# Base alignment on matched starts','',datetime.datetime.now(Z).strftime('%d %b %H:%M SGT'),
      '', 'Each cell shows the reference count → aligned count on the same completed starts and seeds. Timeouts remain in the denominator. Early or unsupported results receive zero credit here.','',
      '| Test | Pairs | Settled | Stable lid | Lift | Packed | Sponge | Any wipe | Lid gains / losses |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in ('dock-v3','dock-full','dock-yaw','dock-repeat'):
        root=h/name
        if not (root/'job.id').exists():continue
        a=[];b=[];ready=0
        for key, row, folder, spec in rows(root):
            ref, config=old[key]
            assert {k:v for k,v in spec.items() if k!='dock'}==config
            a.append(stats(ref));b.append(stats(row));ready+=int(row['dock_ready'])
        if not a:
            lines.append(f'| {name} | 0 | — | — | — | — | — | — | — |')
            continue
        delta=np.array(b)[:,0]-np.array(a)[:,0]
        vals=[f'{l} → {r}' for l,r in zip(np.sum(a,axis=0),np.sum(b,axis=0))]
        lines.append(f'| {name} | {len(a)} | {ready} | '+' | '.join(vals)+f' | {(delta>0).sum()} / {(delta<0).sum()} |')
    lines+=['','The single-start v3 check overlaps the full group. Report it separately. Heading-only runs leave translation to the learned policy. The repeat uses a second set of matched seeds. These are development previews.','']
    save_file(O/'GalBot-alignment.md','\n'.join(lines))
if __name__=='__main__':report()
