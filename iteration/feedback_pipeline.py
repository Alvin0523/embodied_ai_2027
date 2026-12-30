"""Numerical stage-by-stage comparison. Never imported by the acting policy."""
from generalist_report import O,save_file
from hybrid_launch import H,read,stamp,plan_for
from collections import Counter
from pathlib import Path
import csv,io
ref=H/'panel-ref'
keys=('lifted','open','permission','close','lift','carry','release','placed','approve','sponge','floor','x−','x+','y−','y+','new','insert','close lid')
def stages(s):
    p=s['points']
    steps=[p['1a_lid_lifted_1cm'],s['stable'] is not None,s['permission'] is not None,s['first_close'] is not None,
           s['verified_lift'],s['carry'] is not None,s['release'] is not None,s['verified_pack'],
           s.get('sponge_permit') is not None and not s['unsupported'] and s['verified_pack'],s['verified_sponge'],
           p['4b_wipe_floor'],*[p['4b_wipe_wall_'+n]for n in ('x_neg','x_pos','y_neg','y_pos')],
           p['5a_new_part_lifted_1cm'],p['5b_new_part_placed_stable'],p['6_lid_closed_stable']]
    return {k:bool(v)for k,v in zip(keys,steps,strict=True)}
def collect(root,filterby):
    results={}
    j=(root/'job.id').read_text().strip()
    for i,p in enumerate(read(root/'plan.json')):
        if root==ref and i>=24:continue
        if p['scene'] not in filterby:continue
        f=root/j/str(i)/'summary.json'
        if not f.exists():continue
        s=read(f)
        assert not s['assisted'] and s['scene']==p['scene'] and s['scene'] not in results
        ok=not (s.get('premature')or s.get('unsupported'))
        results[p['scene']]=dict(file=str(f.resolve()),job=j+'_'+str(i),name=root.name,scene=p['scene'],eligible=ok,
                credit=s['score'] if ok else 0,raw=s['score'],stop=s.get('early_stop') or 'end',**stages(s))
    return results
def run():
    scenes=[p['scene']for p in plan_for('field-left')]
    series=[ref]+sorted([p.parent for p in H.glob('*/job.id')if p.parent.name.startswith(('field-','mix-','refine-'))],key=lambda r:int((r/'job.id').read_text()))
    panels={root.name:collect(root,scenes) for root in series}
    original=panels[ref.name]
    assert len(original)==8
    out=['# GalBot · paired development starts','',stamp(),
         '', 'First reference repeat on eight fixed starts, with the first four used to design changes. Each count records a measured step, including progress earned before a later guard failed. The score column gives excluded trials zero. A release does not establish placement. Approval requires prior placement. Wall order varies. A blank trial is pending. These are previews from reset.',
         '', '| Variant | Done | Excluded | Stable lid | Lift | Carry | Release | Placed | Approved | Sponge | Any wipe | Sum of eligible points | Same starts, original |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,seq in panels.items():
        v=list(seq.values())
        stats=[str(len(seq))+'/8',sum(not r['eligible'] for r in v),*[sum(r[k]for r in v) for k in ['open','lift','carry','release','placed','approve','sponge']],
            sum(any(r[k]for k in keys[10:15])for r in v),sum(r['credit']for r in v),sum(original[sc]['credit'] for sc in seq)]
        out.append('| '+name+' | '+' | '.join(map(str,stats))+' |')
    out+=['','## Each start','',
          '| Start | Change | Trial | Last stage | Surfaces | Raw /13 | Audit |','|---|---|---:|---|---|---:|---|']
    flat=[]
    for sc in scenes:
        for name,seq in panels.items():
            if sc not in seq:continue
            r=seq[sc];flat.append(r)
            last=next((k for k in reversed(keys)if r[k]),'none')
            wipe=', '.join(k for k in keys[10:15] if r[k])or '—'
            if last in keys[10:15]:last='wiping'
            out.append(f"| {sc} | {name} | [{r['job']}]({r['file']}) | {last} | {wipe} | {r['raw']} | {'OK' if r['eligible']else 'EXCLUDED'} |")
    out+=['','## What each phase requires','',
           '| Stage | '+' | '.join(panels)+' |','|---|'+'---:|'*len(panels)]
    for k in keys:
        out.append('| '+k+' | '+' | '.join(str(sum(r[k]for r in rows.values())) for rows in panels.values())+' |')
    out+=['','## Wiping changes on selected prior starts','',
          'Each row is a fresh reset using the same upstream variant and seed as the linked earlier run. These five cases were selected because they previously reached the sponge. Keep their results separate from the eight starts above.',
          '', '| Start | Wipe change | Earlier trial | Earlier score | Current trial | Current score | Surfaces |',
          '|---|---|---|---:|---|---:|---|']
    for entry in sorted(H.glob('join-*/job.id')):
        root=entry.parent
        for i,test in enumerate(read(root/'plan.json')):
            if 'targeted_pair' not in test:continue
            source,idx=test['targeted_pair']
            source={'approach':'rail-approach'}.get(source,source)
            before=H/source
            expected=read(before/'plan.json')[idx]
            assert expected['scene']==test['scene'] and expected['rng']==test['rng']
            old=(before/'job.id').read_text().strip()
            prev=before/old/str(idx)/'summary.json'
            trial=entry.read_text().strip()
            cur=root/trial/str(i)/'summary.json'
            hit='—';pts='—';label=trial+'_'+str(i)
            if cur.exists():
                s=read(cur)
                assert not s['assisted'] and s['scene']==test['scene']
                hit='excluded' if s.get('premature') or s.get('unsupported') else str(s['score'])
                marks=stages(s)
                pts=', '.join(k for k in keys[10:15]if marks[k])or 'none'
                label=f'[{label}]({cur.resolve()})'
            out.append(f"| {test['scene']} | {test['wallctl']} | [{old}_{idx}]({prev.resolve()}) | {read(prev)['score']} | {label} | {hit} | {pts} |")
    out+=['','## Sponge lift comparison from reset','',
           'Each variant starts from the same four development cases. These are selected failures and prior gains. Sensor tracking error is measured on the last active lift command.','',
           '| Job | Lift | Start | Wrist error | Reached floor | Wipe points | Score /13 | Stop |','|---|---|---:|---:|---|---:|---:|---|']
    for entry in sorted(H.glob('*/job.id')):
        if not entry.parent.name.startswith(('lift-','relief-','finish-','panel20-','spatial-','client-')):continue
        root=entry.parent
        job=entry.read_text().strip()
        for i,case in enumerate(read(root/'plan.json')):
            if 'lift_mode' not in case:continue
            base=root/job/str(i)
            label=job+'_'+str(i)
            error='—'
            facts='— | — | — | pending'
            if (base/'summary.json').exists():
                s=read(base/'summary.json')
                assert not s['assisted'] and s['scene']==case['scene']
                marks=stages(s)
                if (base/'handoff.json').exists():
                    seq=read(base/'handoff.json').get('lift_fit',[])
                    if seq:error=str(round(seq[-1]['angle_rad']*57.29578,1))+'°'
                credit='excluded' if s.get('premature') or s.get('unsupported') else s['score']
                stop=(s.get('blocked') or {}).get('reason',s.get('early_stop') or 'end of window')
                facts=f"{int(marks['floor'])} | {sum(int(marks[k]) for k in keys[10:15])} | {credit} | {stop}"
                label=f'[{label}]({(base/"summary.json").resolve()})'
            out.append(f"| {label} | {root.name} | {case['scene']} | {error} | {facts} |")
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(flat[0]))
    w.writeheader();w.writerows(flat)
    save_file(O/'GalBot-pipeline.csv',f.getvalue())
    save_file(O/'GalBot-pipeline.md','\n'.join(out)+'\n')
    print('\n'.join(out[8:8+len(panels)]))
if __name__=='__main__':run()
