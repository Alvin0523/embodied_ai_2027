"""Post-run paired decisions. Counts complete pairs, never gives a win to a missing job."""
from mv_frontier import *
from collections import Counter
from statistics import mean
import json,hashlib
R=Path('out/recheck')
W=Path('out/wipe')
labels=dict(control='Control · absolute',hand='Future hands',keypoints='Current landmarks',history='Landmarks + state history',ground='Predict landmarks',motion='Wrist history',combined='Landmark history + hands + grounding',loss='Error-weighted sampling',curriculum='Intermediate difficulty',relative='Relative',predict='Feature delta only',track='Carry missing landmarks forward',rel_motion='Relative + wrist history',rel_history='Relative + landmark history',rel_hands='Relative + landmark history + hands',rel_full='Relative + landmark history + hands + grounding',rel_ground='Relative + landmark history + grounding')
def report():
    results={p.stem:read(p) for p in (R/'results').glob('*.json')}
    def head(a,i):return results[f'head-{a}-{i}']
    def mm(m):return f"{m['left_mm']:.2f} / {m['right_mm']:.2f}"
    c=done(st(49));spec=read(S/(st(49)+'.json'))
    pairs=[];count=len(c)
    lines=['# GalBot · paired comparisons','',f'{stamp()} · {count}/16 short autonomous C49 trials finished. Only complete pairs enter the comparison. [System and task decisions](GalBot-final-plan.md) · [Hand forecast repeat results](GalBot-hands-final.md) · [Videos and live trials](GalBot-current.md) · [Raw measurements](GalBot-recheck.json)','',
    '## Live tests from reset','',
    'Each cell reports stable lid / permission / close / carry / valid placement. The two groups use the same four starts. Closure of the fingers is a command. Early permission is checked against simulator events only after rollout. The endpoint is 2,260 control ticks. These are partial trials.','',
    '| Change | Round | Start | Control | Candidate | Early permissions |','|---|---:|---:|---|---|---:|']
    def values(v):
        a=tally([v]);return ' / '.join(str(a[i]) for i in [1,2,3,4,7])
    for k in range(8):
        a,b=spec[k],spec[k+8]
        name='Hand forecast' if k<4 else 'Paired pickup'
        assert a['scene_seed']==b['scene_seed'] and a['recheck']==b['recheck']
        assert {q for q in a.keys()|b.keys() if a.get(q)!=b.get(q)}==({'approach'} if k<4 else {'aim'})
        v,w=c.get(k),c.get(k+8)
        if v and w:
            assert v['scene_seed']==w['scene_seed']==a['scene_seed']
            pairs.append(dict(k=k,change=name,seed=a['scene_seed'],round=a['recheck'],control=tally([v]),candidate=tally([w])))
        lines.append(f"| {name} | {a['recheck']} | {a['scene_seed']} | {values(v) if v else 'Pending'} | {values(w) if w else 'Pending'} | {int(v['premature'])+int(w['premature']) if v and w else '—'} |")
    for name in ['Hand forecast','Paired pickup']:
        p=[a for a in pairs if a['change']==name]
        if not p:continue
        both=sum(a['control'][2] and a['candidate'][2] for a in p)
        msg=f"{name} on {len(p)} matched starts. "
        for key in ('control','candidate'):
            n=[sum(r[key][i] for r in p) for i in range(9)]
            msg+=f"{key.capitalize()} had {n[1]} stable openings, {n[4]} carries and {n[7]} placements. "
        if name=='Paired pickup':msg+=f'Both pickup policies received permission on {both} matched starts. A blocked pickup cannot tell us which pickup policy is better.'
        lines+=['',msg]
    if count==16:
        note('C49-finished',' '.join(f"{a['change']} at {a['seed']} control {a['control']} vs candidate {a['candidate']}." for a in pairs)+' Order is trials, stable lid, permission, close, carry, slip, release, placement, early. [Read pair results]('+str(O/'GalBot-recheck.md')+')')
    lines+=['','Hand forecast compares the aligned opener with a separately trained opener that predicts both hands 12, 24 and 36 ticks ahead. Paired pickup keeps the spatial opener fixed and changes pickup training. It compares direct action training with shared decoding of observed and predicted feature changes. Both architectures predict a latent change at inference.','',
    '## Two training seeds on opening windows','','First predicted four-tick block, mean 3D left / right wrist error in mm. Lower is better. Each small head used 802 training episodes and the same 1,436 windows from 49 development episodes. No final test episodes. Both rows in a paired comparison use identical sampling within seed except for the two deliberately resampled variants. Neither the hands nor feature-delta probes reproduce a full published system.','',
    '| Small policy variant | Seed 1701 | Seed 1702 | Base error 1701 / 1702 |','|---|---:|---:|---:|']
    for k,label in labels.items():
        for seed in [1701,1702]:
            assert head(k,seed)['dev']==1436 and (head(k,seed)['draw']==head('control',seed)['draw'])==(k not in ('loss','curriculum'))
        x,y=[head(k,i)['metrics']['all'] for i in (1701,1702)]
        lines.append(f"| {label} | {mm(x)} | {mm(y)} | {x['base']:.4f} / {y['base']:.4f} |")
    lines+=['','Base error is the norm over the two linear commands and the turn command. Relative + wrist history wins both wrist comparisons in both seeds. Keep the spatial opener until a complete replacement policy beats it in live tests.','','| Same overlap windows | Seed 1701 | Seed 1702 |','|---|---:|---:|']
    for label,k in [('Current only','overlap'),('ACT-style blend','ACT')]:
        lines.append(f"| {label} | "+' | '.join(mm(head('control',i)['metrics'][k]) for i in (1701,1702))+' |')
    lines+=['','## Paired three-camera pickup','','| Training seed | Shared future decoder training | Contact mm | Full chunk mm | False close | Close onset recall |','|---|---|---:|---:|---:|---:|']
    fits=[read(D/'models'/f'{i}.json') for i in range(4)]
    for i in (0,2,1,3):
        a=fits[i];assert a['draw']==fits[(i+2)%4]['draw']
        lines.append(f"| {a['seed']} | {a['paired']} | {a['near']:.2f} | {a['mean16']:.2f} | {a['false_close']:.2%} | {a['onset_recall']:.2%} |")
    lines+=['','Fewer false closes and slightly better contact errors in both fits. Full-chunk error got worse. [Seven matched assisted starts](GalBot-multiview.md) gave 4 retained grips with paired training, 3 with direct training and 1 with the old wrist model.','',
    '## Additional comparisons','','| Test | First | Second | Interpretation |','|---|---|---|---|']
    for prefix,tag in [('cotracker','CoTracker3 sparse'),('dense','CoTracker3 consecutive RGB')]:
        row=[]
        for i in (0,1):
            q=results[f'{prefix}-{i}']
            row.append(f"{q['tracker_median_px']:.1f} vs {q['fixed_median_px']:.1f} px, visible {q['visible']}/{q['detected_after_seed']}")
        lines.append('| '+tag+' | '+' | '.join(row)+' | Two development clips, tracker versus fixed point. Detector agreement only. |')
    a=read(O/'GalBot-paper-sampling.json')['rows'];assert len(a)==96
    row=[' vs '.join(f"{mean(q['close'][key] for q in group):.2%}" for key in ('weighted','uniform')) for group in [a[:48],a[48:]]]
    lines.append('| GR00T 2 sampling proxy | '+' | '.join(row)+' | Two 48-demo blocks from one audit, weighted versus uniform probability near close. |')
    lines+=['| Whole-task vs lid prompt | 1/2 vs 1/2 | 1/2 vs 1/2 | Two halves of [eight earlier trials](GalBot-prompt-rollouts.md). |','| Dense resets | 2/2 from tick 800 | 7/7 from 948 | Lift held for six sampled frames on one trajectory. [Carry drift of 24.38 mm](GalBot-methods.md) excludes loaded resets. |','| Sponge wrist correction | 1/4 retained without | 1/4 retained with | A7 uses four recorded releases. Both successes came from the same release. |','| Rotated tray and smoothed sponge axis | 0/2 retained | 0/4 retained | A8 detected seating twice. No retained grip in either batch. |']
    for i,j in [(33,34),(36,37),(38,39),(40,41)]:
        q=[]
        for b in [i,j]:
            vals=list(done(st(b)).values());assert len(vals)==16
            sides=[]
            for name in sorted({r['approach'] for r in vals},reverse=True):
                v=tally([r for r in vals if r['approach']==name]);sides.append(f'{names[name]} {v[1]}/{v[0]}, {v[7]} placed')
            q.append(' vs '.join(sides))
        lines.append(f"| C{i} and C{j} openings | "+' | '.join(q)+' | Stable openings and valid placements from reset. |')
    lines+=['','C35 used eight practice draws including repeated starts from a [success-weighted curriculum](GalBot-curriculum.json). One sampling batch cannot establish a benefit over uniform sampling. The separate intermediate-difficulty test above fits two policies on demonstrations. After 190 uniform steps, each training episode receives a weight based on its fraction p of windows below the training median wrist error. Each batch draws 144 windows with weights 0.2 + 3.2p(1 − p) and 48 uniformly. The original policy draws all 192 uniformly. All 802 training episodes were seen in both fits. The left wrist improved by 0.12 and 0.27 mm. The right changed by −0.29 and +0.26 mm. Keep uniform sampling. This offline proxy cannot establish an improvement in robot success or reinforcement learning.','','## Automatic labels for base control','','Velocity error against a fitted feedback teacher on 474 W2 states, lower is better. The automatic teacher uses demonstration-derived gains and displacement to the remembered inside grip. Its correctness is unverified. A single scene supplied both W1 training and W2 validation trajectories.','','| Seed | Demonstration states only | Add 368 visited W1 states | Add 184 high-disagreement states |','|---:|---:|---:|---:|']
    for k in [0,1]:
        res=results[f'dagger-{k}']
        lines.append(f"| {1911+k} | "+' | '.join(f"{v['W2_velocity_error']:.5f}" for v in res)+' |')
    lines+=['','This is a one-round DAgger-inspired adapter. The first adapter had no rollouts in its own training set. A later adapter adds 51 states from the deployed variants. See [W5 and W6](GalBot-next.md) for the controlled comparisons. Later wipe batches use the same adapter with changes in wrist control. Their success cannot be attributed to relabeling alone. Exclude W7 because of a coordinate-frame error. No verified human interventions or twin teacher were available.','','| Assisted wipe batch | Done | Handoff valid | Load retained | At least one credited face |','|---|---:|---:|---:|---:|']
    wipe={}
    for f in sorted(W.glob('w[0-9]*.json')):
        label=f.stem;rows=[read(p) for p in sorted((W/'assisted').glob(label+'-*/summary.json'))];wipe[label]=rows
        for key in dict.fromkeys(z.get('anchor',z.get('variant','')) for z in read(f)):
            keep=lambda z:z.get('anchor',z.get('variant',''))==key
            q=list(filter(keep,rows));n=sum(map(keep,read(f)))
            lines.append(f"| {label} {key} | {len(q)}/{n} | {sum(z['valid'] for z in q)} | {sum(z['valid'] and z['lost'] is None for z in q)} | {sum(bool(z['credited']) for z in q)} |")
    lines+=['','## Replacement and post-release motion','','686 training and 44 development episodes had a likely late grasp, lift and release followed by left-wrist movement. Boundaries are inferred from commands. The final segment can include withdrawal, repositioning and closure. A held-out wrist error cannot verify object identity, placement or a closed lid. Both variants include movement history.','','| Seed | Targets | Right reach mm | Right carry mm | Post-release left / right mm | Gripper change recall |','|---:|---|---:|---:|---:|---:|']
    for k in [0,2,1,3]:
        z=results[f'late-{k}'];assert z['draw']==results[f'late-{(k+2)%4}']['draw']
        a=z['metrics']
        def metric(j,i):return a[j]['wrist_mm'][i]
        lines.append(f"| {z['seed']} | {'Relative' if z['relative'] else 'Absolute'} | {metric('reach',1):.2f} | {metric('carry',1):.2f} | {metric('postrelease',0):.2f} / {metric('postrelease',1):.2f} | {z['toggle_recall']:.1%} |")
    lines+=['','The stationary previous command averages 30.24 mm on right carry and 10.77 mm on the left after release. The small improvement over holding the left wrist still makes closure especially uncertain.','']
    atomic(O/'GalBot-recheck.json',json.dumps(dict(timestamp=stamp(),results=results,live=pairs,finished=count,pickup=fits,wipe=wipe),indent=2))
    atomic(O/'GalBot-recheck.md','\n'.join(lines))
if __name__=='__main__':
    import sys
    while True:
        try:report()
        except Exception:
            traceback.print_exc()
            if '--loop' not in sys.argv:raise
        if '--loop' not in sys.argv or not pending():break
        time.sleep(45)
