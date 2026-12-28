"""Summarize per-run ledgers and paired counterfactuals. No data from a controller."""
from pathlib import Path
from generalist_audit import BASE,D,read,write
from generalist_audit_modality import ROOT,GROUPS,canonical
from datetime import datetime,timezone,timedelta
import numpy as np
import os

def lines_live(lanes):
    summaries=[]
    lines=['## Closed-loop development previews','',
        '| Job and row | Scene | Checkpoint | Lift 1 cm at tick | Stable | First left close | First right close | Wrist jump at reset L/R mm | Speed m/s | Achieved lateral m |',
        '| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |']
    for tag in lanes:
        jid=(BASE/tag/'job.id').read_text().strip()
        doc=read(D/f'{tag}-{jid}.json')
        startup=read(D/f'startup-{jid}.json')
        motion=read(D/f'motion-{jid}.json')
        stats=dict(job=jid,reviewed=0,actions=0,queries=0,missing=doc['pending'],excluded=doc['failed'],
              complete=0,lift=0,stable=0,early=0,close_before_lift=0,frozen_queries=0,contexts_max=0.,
              previous_max=0.,decode_max=0.,server_max=0.,body_disagreement_mm=0.,speed=[],lateral=[])
        for r in doc['rows']:
            if not r['source_reviewed']:continue
            idx=str(r['index'])
            ledger=r['ledger']
            hand=r['outcome']['first_close']
            lift=r['events'].get('1a_lid_lifted_1cm')
            stable='1b_lid_stable_open' in r['events']
            mm=startup[idx]['lag0_mm']
            diag=motion[idx]
            left=diag['metrics'].get('left_close')
            speed=diag['metrics']['0_160_speed']
            lateral=diag['measured_root']['160'][1]
            stats['actions']+=r['steps']
            stats['queries']+=ledger['queries']
            stats['reviewed']+=1
            stats['complete']+=int(r['complete'])
            stats['lift']+=int(lift is not None)
            stats['stable']+=int(stable)
            stats['early']+=int(r['outcome']['premature'])
            stats['close_before_lift']+=int(hand is not None and (lift is None or hand<round(lift*50)))
            stats['frozen_queries']+=sum(ledger['repeated_updates'])
            stats['contexts_max']=max(stats['contexts_max'],ledger['maximum_context_error'])
            stats['previous_max']=max(stats['previous_max'],ledger['maximum_previous_error'])
            stats['decode_max']=max(stats['decode_max'],ledger['maximum_decode_error'])
            stats['server_max']=max(stats['server_max'],ledger['maximum_applied_error'])
            stats['body_disagreement_mm']=max(stats['body_disagreement_mm'],diag['measured_root']['max_disagreement_mm'])
            stats['speed'].append(speed)
            stats['lateral'].append(lateral)
            lines.append(f"| {jid}/{idx} | {r['scene']} | {r['variant']} | {round(lift*50) if lift is not None else '—'} | {'yes' if stable else 'no'} | {left if left is not None else '—'} | {hand if hand is not None else '—'} | {mm[0]:.1f}/{mm[1]:.1f} | {speed:.3f} | {lateral:.3f} |")
        summaries.append(stats)
    lines+=['','The wrist jump is the displacement of the first target from each measured wrist. Speed is the mean commanded planar speed over the first 160 ticks. Lateral travel is the measured base displacement relative to its initial frame, estimated independently from both wrists. The grip columns record commanded closure. They do not establish physical contact.','']
    lines+=['In 131 matched training episodes with the same all-zero reset, the first wrist displacement medians were 0.63 and 0.93 mm. The corresponding 90th percentiles were 2.56 and 2.86 mm. Mean commanded speed over the first 160 ticks had a median of 0.451 m/s. Both wrists rose 10 cm at median tick 52. The first right close occurred at median tick 653, with 10th percentile 548.','']
    for s in summaries:
        lines.append(f"Job {s['job']} has {s['reviewed']} verified previews, {s['actions']:,} exact issued actions, {s['queries']:,} checked predictions, {s['lift']} brief lifts, {s['stable']} stable openings, {s['early']} first right closes without a prior stable lid, {len(s['missing'])} pending trials and {len(s['excluded'])} audit exclusions.")
        lines.append('')
    if sum(s['reviewed'] for s in summaries)==16:
        lines+=['The current-only seed 7193 closed the left hand at ticks 64 and 60 and maintained closure through tick 1799. These were the only two early left closures observed. Only 22 of 802 training demonstrations commanded any left closure through the same interval. An open left gripper can still contact the handle.','']
    lines+=['The same two development scenes were reused across checkpoints. These are correlated short trials. No complete benchmark result follows from a preview.','']
    return lines,summaries

def intervals(v,digits=2):
    m,low,high=v
    return f'{m:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]'

def lines_modality():
    jid=(ROOT/'job.id').read_text().strip()
    audited=read(D/f'modality-{jid}.json')
    zeroref=read(D/f'matched-reset-{jid}.json')
    y,index,weights=canonical(read(ROOT/'matches.json'))
    assert audited['windows']==980 and audited['donor_cycles']==24
    lines=['## Controlled input changes','',
         'Each row uses the same 49 development episodes with 20 time points each. Within each recording batch an entire donor episode was chosen using only measured pose and history. The visual swap exchanges the GR00T vision-language packet for the same task prompt. The state swap exchanges joints, wrist pose, prior base controls and history together. Both normalization paths change together for wheel tests.','',
         'Values show the change in right-wrist prediction error in millimetres. A positive value means the exchange made the prediction less accurate. Intervals are descriptive 95% percentiles across 4,096 resamples of the 24 donor cycles. They condition on fixed model weights and matching.','',
         '| Checkpoint | Unchanged | Visual packet | All state | Passive wheel coordinates | Driven wheel coordinates |',
         '| --- | ---: | ---: | ---: | ---: | ---: |']
    data=[]
    for idx,r in audited['profiles'].items():
        assert max(r['controls'].values())<1.e-5
        metrics=r['metrics']['all']['right_mm']
        cells=[r['name'],f"{metrics['base']:.2f}"]+[intervals(metrics[g]['delta']) for g in GROUPS]
        lines.append('| '+' | '.join(cells)+' |')
        with np.load(ROOT/jid/idx/'measurements.npz') as f:
            def error(out):
                return [np.linalg.norm((out-y)[:,:4,group],axis=2).reshape(49,20,4) for group in
                     [slice(0,3),slice(3,6),slice(18,21)]]
            before=np.stack(error(f['unaltered']))
            data.append(np.stack([np.stack(error(f[k]))-before for k in GROUPS]))
    stack=np.stack(data).mean(0)
    out={}
    for field,i,columns,sc in [('right_mm',1,slice(None),1000),('left_mm',0,slice(None),1000),
                        ('approach_body',2,slice(0,5),1),('approach_right_mm',1,slice(0,5),1000),
                        ('later_right_mm',1,slice(11,20),1000)]:
        out[field]={}
        for g,z in zip(GROUPS,stack):
            ep=z[i,:,columns,:].mean((1,2))*sc
            out[field][g]=[float(ep.mean()),*np.percentile(weights@ep,[2.5,97.5]).tolist()]
    lines+=['',f"Across the {len(data)} verified checkpoints, each episode counts once after averaging the per-checkpoint differences. The first five queries per episode cover ticks 0, 24, 72, 120 and 144. Body error combines the two linear components and yaw rate.",'',
        '| Error increase | Visual packet | All state | Passive wheels | Driven wheels |',
        '| --- | ---: | ---: | ---: | ---: |']
    for k,v in out.items():
        lines.append('| '+k.replace('_',' ')+' | '+' | '.join(intervals(v[g],4 if k=='approach_body' else 2) for g in GROUPS)+' |')
    lines+=['','Four development resets share exactly the same robot observations. In two independent pairs, the image packet varies with the instruction held fixed. All state-only swaps reproduce unaltered predictions exactly on these resets. A camera-only swap produces the donor output exactly. The sample size establishes image sensitivity, with limited evidence about its benefit.','']
    rows=[zeroref['rows'][k] for k in audited['profiles']]
    changes=[v['shift_mm'][1] for v in rows]
    lines+=[f"At identical reset measurements, image swaps moved the average right-wrist prediction by {min(changes):.1f}–{max(changes):.1f} mm across checkpoints. Identity and complete-donor controls were checked independently on all 980 queries. The counterfactual test measures sensitivity and held-out error. Only simulator runs establish closed-loop progress.",'']
    return lines,dict(cards=len(data),effects=out)

def reference():
    stock=read(D/'night-generalist-ref-94496.json')
    rows=stock['rows']
    assert len(rows)==4 and not stock['failed'] and all(r['source_reviewed'] for r in rows)
    assert all(r['outcome']['first_close']==0 and r['score']==0 for r in rows)
    counts=read(D/'draws-checked.json')
    assert len(counts['checkpoints'])==24
    samples=read(D/'edge-coverage.json')['train']
    assert samples['right_represented_4']==1808
    return [
        '## Recommendation',
        '',
        'Test translations relative to the measured wrists, with absolute 6D rotations, in the same GR00T action expert. Keep motion history and the training-only future objective. Require both accurate onset and a stationary base during the alignment window. All actions, including the grippers and base, must originate from one predicted chunk. Keep the diagnostics below outside the controller.',
        '',
        'The reference checkpoint used 16 training demonstrations, 81,824 action rows and 1,000 fine-tuning updates. The optional 96-demo initialization also used only training episodes. Independent checks reproduced its draw hash. Job 94496 ran the stock prediction path at 30 and 50 Hz on the same two nominal starts. All four 1,450-tick previews closed the right hand on the first command and scored zero. All 5,800 commands matched 1,162 saved predictions. The reset camera pixels differed between starts with the same scene seed.',
        '',
        'Job 94515 finished eight full training-split fits. All 24 checkpoints passed independent checks of the sample sequence, normalization, finite weights and zero output on 108 padded channels. The two training seeds consumed 207,552 and 207,576 examples respectively from 165,913 distinct windows over 802 training episodes. There are 49 development episodes and 49 sealed episodes. The latter were excluded.',
        '',
        'Only 1,808 of 10,686 observed right-hand command changes and 24 of 224 left-hand changes occur inside the executed four actions of any training window. All are supervised at predicted index 4 in a 16-action target. Include additional causal camera observations just before contact and at the command change. Preserve genuine retries.',
        '',
        '## Reset and tracking evidence',
        '',
        'The retained first observation has all-zero joints in 131 training and four development episodes. The other 671 training demonstrations begin away from that exact reset. The 131 matched episodes have median commanded speed 0.137 m/s over the first 16 actions, rising to a mean speed with median 0.451 m/s over 160 ticks. This makes a small first base command plausible. The far larger first wrist target jump in live runs is the more consistent mismatch.',
        '',
        'The native future model at seed 7193 achieved lateral displacements of 0.925 and 0.961 m by tick 160. From tick 160 to 350 it commanded lateral displacements of −0.210 and −0.149 m. The middle 80% of matched demonstrations commanded +0.00006 to +0.01177 m in the same interval. Accurate initial travel alone failed to maintain alignment.',
        '',
        'On 481 development queries with both past and desired planar speed below 0.01 m/s, the eight checkpoints had mean first-four planar velocity errors of 0.0176–0.0268 m/s. Repeating the previous accepted command would have an error of 0.0002. On 64 early queries requiring a velocity change of at least 0.04 m/s, all models beat that comparison, with errors of 0.083–0.094 against 0.111 m/s. Repetition was evaluated only as an offline reference.',
        '',
        'Validate changes against matched reset trajectories, through-contact alignment, actual stable openings and the timing of right-hand closure. The reference traces suggest unintended drift and inconsistent timing. They do not identify zero-noise sampling or the coordinate representation as a unique cause.',
        '']

def main():
    lanes=['night-generalist-live-a','night-generalist-live-b']
    a,live=lines_live(lanes)
    b,mod=lines_modality()
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%d %b %H:%M SGT')
    total={k:sum(s[k] for s in live) for k in ('reviewed','actions','queries','lift','stable','early','complete')}
    lead=(f"The {total['reviewed']} verified previews recorded {total['lift']} one-centimetre lid lifts, {total['stable']} stable openings and {total['early']} first right closes without prior stable opening. All {total['actions']:,} emitted commands matched {total['queries']:,} predicted chunks. Complete episodes total {total['complete']}.")
    lines=['# Independent GR00T checks','',stamp,'',lead,'',*reference(),*a,*b]
    path=D/'panels.md'
    tmp=path.with_suffix('.tmp.'+str(os.getpid()))
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(path)
    write('panels.json',dict(time=stamp,live=live,modality=mod))
    print(stamp,[(v['job'],v['reviewed'],v['actions'],v['lift'],v['stable'],v['early']) for v in live],mod['cards'])
    print(mod['effects']['right_mm'],mod['effects']['approach_body'])

if __name__=='__main__':main()

