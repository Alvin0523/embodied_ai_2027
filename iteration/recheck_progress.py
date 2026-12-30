"""Report evidence separately by stage, independent of the controllers and the evaluation scorer."""
from mv_frontier import *
R=Path('out/recheck')
W=Path('out/wipe')
def update():
    txt=['# GalBot · validation after the two-seed screen','',stamp()+' · [Full system](GalBot-final-plan.md) · [Opening and pickup pairs](GalBot-recheck.md) · [Videos](GalBot-current.md) · [Decision log](../log.md)','',
         '## SuperSONIC-inspired hand forecasting','','The aligned model had 0/2 then 0/2 stable lids. Adding hand forecasts gave 1/2 then 0/2. Neither condition had a pickup permission across the four starts. This small result does not support changing the default. [Matched 8-second clip](GalBot-C49-hand-3459.mp4) shows the only stable opening and why correct left-hand contact still needs a separate check.','',
         '## Three-camera pickup after a recorded opening','','We selected the two earliest non-premature pickup permissions from C38–41. One came from each opener. The same recorded commands lead up to each handoff, then the tested policy controls the robot for 1,080 ticks. Exclude any handoff with a wrist error over 30 mm, a closed gripper, a missing stable opening or an early pickup permission. A lift event alone is insufficient.','',
         '| Start | Method | Handoff | Drift mm | Gripper closed | Lift credit | Retained grip |','|---:|---|---|---:|---|---|---|']
    verified={}
    for k,s in enumerate(read(R/'conditions.json')):
        q=next((R/'pickup').glob(f'{k:02}-*/verified.json'),None)
        if q:
            a=read(q)
            assert all(a[j]==s[j] for j in s)
            verified[k]=a
            vals=[s['seed'],s['mode'],'Valid' if a['valid'] else 'Rejected',a['drift_mm'],a['first_close'] is not None,a['rise'],a['retained']]
        else:vals=[s['seed'],s['mode'],'Pending','—','—','—','—']
        txt.append('| '+' | '.join(map(str,vals))+' |')
    pairs=[k for k in (0,2) if all(verified.get(j,{}).get('valid') for j in (k,k+1))]
    totals={m:sum(int(verified[j]['retained']) for k in pairs for j in (k,k+1) if verified[j]['mode']==m) for m in ('direct','paired')}
    if pairs:
        txt+=['',f"Valid paired starts {len(pairs)}/2. Direct retained {totals['direct']}/{len(pairs)}. Paired retained {totals['paired']}/{len(pairs)}. Earlier seven-start results are separate in the [multiview study](GalBot-multiview.md)."]
    if len(pairs)==2:
        note('extra-pickup-ready',f"Two complete assisted pairs. Direct retained {totals['direct']}/2 and paired retained {totals['paired']}/2. No claim of full-episode success. [See results]({O}/GalBot-next.md)")
    txt+=['','## Wrist targets with full arm, base and gripper prediction','','Both models use 12-tick motion and landmark history, a camera encoder and frozen GR00T features. Only the wrist position target changes. These are development errors in the later opening window from the full action model. The smaller probes in the comparison table use a different head and a wider time window.','','| Training seed | XYZ | Left mm | Right mm | Base XY error | Phase error |','|---|---|---:|---:|---:|---:|']
    models=[]
    for k in [0,8,1,9]:
        z=read(Path('out/landing/models')/f'land-motion-{k}.json')
        txt.append(f"| {z['config']['seed']} | {'Relative' if z['config']['relative'] else 'Absolute'} | {1000*z['dev_left_m']:.2f} | {1000*z['dev_right_m']:.2f} | {z['speed']:.4f} | {z['phase_error']:.1%} |")
        models.append(z)
    rows=done(st(50));plan=read(S/(st(50)+'.json'))
    txt+=['',f'{len(rows)}/16 C50 trials completed from reset. Count a pair only after both matched starts finish. Keep the existing spatial controller for independent comparison.','','| Test group | XYZ | Pairs completed | Stable lids | Carries | Packed | Early |','|---|---|---:|---:|---:|---:|---:|']
    for group in (1,2):
        ids=[i for i in range(8) if plan[i]['recheck']==group and i in rows and i+8 in rows]
        for shift,mode in [(0,'Absolute'),(8,'Relative')]:
            q=tally([rows[i+shift] for i in ids])
            txt.append(f'| {group} | {mode} | {q[0]}/4 | {q[1]} | {q[4]} | {q[7]} | {q[8]} |')
    txt+=['','## Sponge return and corrective supervision','','[First W5 attempt](GalBot-w5-0.mp4) lost load at the rim. Its estimated tip stayed near 1.225 m in transit. The median of the high transfer positions in 712 training episodes was 1.390 m. W6 adds feedback that waits for measured clearance. Two new fits aggregated 51 pre-slip observations from the deployed W5 base adapters. No human expert participated.','','| Seed | Base error before relabeling | After relabeling |','|---|---:|---:|']
    for k in [0,1]:
        r=read(R/'results'/f'onpolicy-{k}.json')
        txt.append(f"| {r['seed']} | {r['before']:.5f} | {r['after']:.5f} |")
    txt+=['','Errors measure agreement with a fitted feedback controller on the earlier W2 trajectories. All prefixes come from one scene. W6 compares two training seeds using the stronger of two grips. This can show whether clearance helps locally. It cannot establish generalization.','','| Trial | Base training | Seed | Handoff | Grip at end | Credited faces | Clip |','|---|---|---:|---|---|---:|---|']
    wipes=[]
    for batch in ['w5','w6']:
        if not (W/(batch+'.json')).exists():
            txt.append('| '+batch+' | Waiting for prior tests | — | — | — | — | — |');continue
        for k,s in enumerate(read(W/(batch+'.json'))):
            p=next((W/'assisted').glob(f'{batch}-{k}-*/summary.json'),None)
            clip=O/f'GalBot-{batch}-{k}.mp4'
            vals=[f'{batch}-{k}',s['anchor'],s['seed']+1911]
            if p:
                a=read(p);wipes.append(a)
                vals+=['Valid' if a['valid'] else 'Rejected','Held' if a['valid'] and a['lost'] is None else 'Lost',len(a['credited']),f'[Video]({clip.name})' if clip.exists() else '—']
            else:vals+=['Pending','—','—','—']
            txt.append('| '+' | '.join(map(str,vals))+' |')
    txt+=['','## Late lid appearance','','The two camera classifiers train on early versus final frames of weakly selected closing segments. They have no access to timestamps. The reset and open-lid checks use 12 previously completed autonomous recordings, separate from the demonstrations. Counts use a fixed 90% threshold. An image cannot prove the hinge is fully closed and still for one second.','','| Seed | Early frames called closed /44 | Final frames called closed /44 | Resets called closed /12 | Open lids called closed /12 |','|---|---:|---:|---:|---:|']
    close=[]
    for k in (0,1):
        p=R/'results'/f'closure-{k}.json'
        if not p.is_file():txt.append(f'| {4227+k} | Pending | — | — | — |');continue
        q=read(p);close.append(q)
        txt.append(f"| {q['seed']} | {q['demo_closed_counts'][0]} | {q['demo_closed_counts'][-1]} | {q['live_reset']} | {q['live_open_called_closed']} |")
    if len(close)==2:
        note('lid-endpoint',f"Closure diagnostics on 44 development episodes and 12 pairs of autonomous frames. Final demo frames called closed {[r['demo_closed_counts'][-1] for r in close]} of 44. Open frames called closed {[r['live_open_called_closed'] for r in close]} of 12. Weak labels only. Require a separate stability check and simulator confirmation.")
    txt+=['','[Six development sequences](late-development.jpg) show the change in appearance over the last 390 demonstration frames. The comparison uses the first and last columns.','']
    atomic(O/'GalBot-next.md','\n'.join(txt))
    atomic(O/'GalBot-next.json',json.dumps(dict(time=stamp(),assisted=verified,opening=rows,models=models,wipe=wipes,closure=close),indent=2))
if __name__=='__main__':
    lock=open(R/'progress.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while pending():
        try:update()
        except Exception:traceback.print_exc()
        if '--loop' not in sys.argv:break
        time.sleep(33)
