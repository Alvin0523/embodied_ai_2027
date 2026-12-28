"""CPU summaries from independently audited whole-task, single-policy previews only."""
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from generalist_audit import BASE,D,LID,read,write,require,digest
from generalist_audit_motion import achieved,positions
from generalist_audit_resetcases import PLAN_FILE
from generalist_audit_drift import matched,TICKS,measure
from generalist_audit_angular import training as reference_ang,live as live_ang
from generalist_audit_v2 import npz
from geometry import fk
from ground_data import velocity,load

LIFT='1a_lid_lifted_1cm'
STAGES=[('V1','live'),('V2','trial'),('V3','v3'),('V4','v4'),('V5','v5'),('V6','v6'),('V7','v7'),('V8','v8')]

def kinematics(q):
    # Measured base-frame wrist pose at 80-ms spacing. Window 2 ends at 348.
    x=fk(torch.from_numpy(q))[:,0].numpy().astype(float)
    p=x[...,:3,3]
    r=x[...,:3,:3]
    angle=np.rad2deg(np.arccos(np.clip(((r[1:]*r[:-1]).sum((-2,-1))-1)/2,-1,1)))
    return np.dstack((np.linalg.norm(np.diff(p,axis=0),axis=2)*1000,angle))

def train_poses():
    path=D/'stages-zero.npz'
    if path.is_file():
        with np.load(path) as f:return f['motion']
    values=[]
    for row in read(BASE/'night-generalist-approach/train/index.json')['episodes']:
        require(row['split']=='train','train reset reference')
        _,a,q=load(int(row['episode']))
        require(not q[0].any() and digest(a)==row['action_hash'],'changed train episode')
        values.append(kinematics(q[np.r_[0,TICKS]]))
    motion=np.stack(values)
    assert motion.shape==(131,87,2,2)
    np.savez(path,motion=motion)
    return motion

def shape(metrics,angular,motion,ref):
    out={}
    for k,mask in [('approach',TICKS<=160),('near',TICKS>160)]:
        z=metrics[:,mask]
        angle=angular[:,mask]
        wave=motion[:,mask]
        diff=(z-ref[None,mask]).mean((0,1))
        fields=dict(z_bias_mm=diff[[79,82]]*1000,
                 prior_lag_deg=np.median(angle[...,0],axis=(0,1)),
                 prior_lag_mm=np.median(angle[...,3],axis=(0,1)),
                 command_change_deg=np.median(angle[...,1],axis=(0,1)),
                 command_change_mm=np.median(angle[...,4],axis=(0,1)),
                 motion_mm=np.median(wave[...,0],axis=(0,1)),
                 motion_deg=np.median(wave[...,1],axis=(0,1)))
        out[k]={a:v.round(4).tolist() for a,v in fields.items()}
    return out

def stamp(row,ref):
    f=Path(row['folder'])
    require(row['source_reviewed'] and row['rate']==50 and row['steps']>=350,'missing evidence')
    z=npz(f,'robot')
    a=npz(f,'trace')['cmd']
    idx=np.searchsorted(z['tick'],TICKS)
    assert np.array_equal(z['tick'][idx],TICKS) and not z['q'][0].any()
    measured=achieved(z)
    q=z['q'][idx]
    drift=measure(q,a[:350])
    angular=live_ang(f)
    motion=kinematics(z['q'][np.r_[0,idx]])
    v=velocity(a[:160])
    l=row['ledger']
    attempts=row['outcome']['grip_attempts']
    result=dict(variant=row['variant'],scene=row['scene'],index=row['index'],n=row['steps'],prefix=row['prefix'],
        queries=l['queries'],applied_max=l['maximum_applied_error'],decode_max=l['maximum_decode_error'],
        previous_max=l['maximum_previous_error'],initial_state=l['reset_robot_sha256'],rgb=l['first_rgb'],
        repeated=l['repeated_updates'],events=row['events'],complete=row['complete'],
        lifted=row['events'].get(LIFT),stable=row['events'].get(LID),
        left=next((int(i) for i in np.flatnonzero(a[:,14]<0)),None),
        right=row['outcome']['first_close'],premature=row['outcome']['premature'],
        loaded_proxy=any(t['three_loaded_observations'] for t in attempts),
        base=measured,command_speed=round(float(np.linalg.norm(v[:,:2],axis=1).mean()),4))
    pose=positions(z['q'])
    # Use the same base-frame FK for all measured train and preview heights.
    # The event window below reports the world-frame wrist height separately.
    rises=[]
    for hand in (0,1):
        points=np.flatnonzero(pose[:,hand,2]-pose[0,hand,2]>.10)
        rises.append(int(z['tick'][points[0]]) if len(points) else None)
    result['rise_ticks']=rises
    result['max_z_gain_mm']=(1000*(pose[z['tick']<650,:,2].max(0)-pose[0,:,2])).astype(float).round(2).tolist()
    lift=result['lifted']
    if lift is not None:
        ticks=z['tick']
        i=int(np.argmin(np.abs(ticks-50*lift)))
        j=int(np.searchsorted(ticks,ticks[i]-12))
        k=min(len(ticks)-1,int(np.searchsorted(ticks,ticks[i]+12)))
        result['lift_observations']=dict(ticks=[int(ticks[q]) for q in (j,i,k)],
            z_m=z['p'][i,:,2].astype(float).round(4).tolist(),
            dz_mm=((z['p'][k,:,2]-z['p'][j,:,2]).astype(float)*1000).round(3).tolist(),
            jaw_rad=z['g'][i].astype(float).round(4).tolist(),
            grip=a[int(ticks[i]),14:16].astype(float).round(4).tolist())
    result.update(shape(drift[None],angular[None],motion[None],ref))
    return result

def summarize():
    training=matched()
    ref=training.mean(0)
    demo=shape(training,reference_ang(),train_poses(),ref)
    baseline=read(D/'motion-zero.json')
    demo['speed']=baseline['0_160_speed']['p10_50_90']
    demo['rise_ticks']=[baseline[k+'_rise']['p10_50_90'] for k in ('left','right')]
    demo['right_close_ticks']=baseline['right_close']['p10_50_90']
    resets=defaultdict(set)
    images=defaultdict(set)
    data={}
    registration=read(PLAN_FILE)
    classes={seed:k for k,seeds in registration['diagnostics'].items() for seed in seeds}
    diagnostic=[]
    for version,name in STAGES:
        rows=[]
        state={}
        pairs={}
        for archive in sorted(D.glob(f'night-generalist-{name}-*.json')):
            panel=read(archive)
            if not panel['lane'].startswith('night-generalist-'+name+'-'):continue
            job=panel['job']
            plan=read(BASE/panel['lane']/'plan.json')
            planned={spec['scene'] for row in plan for spec in row.get('cases',[row])}
            if planned.intersection(registration['confirmation']):
                require(planned<=set(registration['confirmation']),'mixed confirmation and development cases')
                continue
            if planned.intersection(classes):
                require(planned<=set(classes),'mixed preregistered and reused cases')
                d=dict(version=version,run=job,planned=sorted(planned),pending=panel['pending'],failed=panel['failed'],
                   pairs=panel.get('pair_rates',{}),rows=[])
                for row in panel['rows']:
                    item=stamp(row,ref)
                    item.update(run=job,stratum=classes[item['scene']])
                    d['rows'].append(item)
                diagnostic.append(d)
                continue
            if 'pair_rates' in panel:pairs[job]=panel['pair_rates']
            state[job]=dict(pending=panel['pending'],failed=panel['failed'])
            for row in panel['rows']:
                item=stamp(row,ref)
                item['run']=job
                resets[item['scene']].add(item['initial_state'])
                images[item['scene']].add(tuple(item['rgb']))
                rows.append(item)
        if not state:continue
        summary=dict(n=len(rows),pending=sum(len(z['pending']) for z in state.values()),
            excluded=sum(len(z['failed']) for z in state.values()),
            commands=sum(r['n'] for r in rows),queries=sum(r['queries'] for r in rows),
            lift=sum(r['lifted'] is not None for r in rows),stable=sum(r['stable'] is not None for r in rows),
            premature=sum(r['premature'] for r in rows),full=sum(r['complete'] for r in rows),
            right=sum(r['right'] is not None for r in rows),left=sum(r['left'] is not None for r in rows))
        for metric in ('decode_max','applied_max','previous_max'):
            summary[metric]=max((r[metric] for r in rows),default=None)
        data[version]=dict(summary=summary,runs=state,rows=rows,pairs=pairs)
        print(version,summary)
    return dict(reference=demo,diagnostic=diagnostic,offline=offline(),throughput={f.stem:read(f)for f in D.glob('throughput-*.json')},resets={k:len(v) for k,v in resets.items()},
                distinct_rgb={k:len(v) for k,v in images.items()},stages=data)


def offline():
    rows=[dict(name='Previous command',family='Control',proof=None,dev=read(D/'prior-reference.json'))]
    sets=[('V2','night-generalist-motion','motion-trained-94699.json'),
          ('V3','night-generalist-path-b','trajectory-training-94795.json'),
          ('V4','night-generalist-pose-b','pose-training-94913.json')]
    root=BASE/'night-generalist-balance'
    if (root/'job.id').is_file():
        f='balance-training-'+(root/'job.id').read_text().strip()+'.json'
        if (D/f).is_file():sets.append(('V5',root.name,f))
    root=BASE/'night-generalist-spatial'
    if (root/'job.id').is_file():
        f='spatial-training-'+(root/'job.id').read_text().strip()+'.json'
        if (D/f).is_file():sets.append(('V6',root.name,f))
    root=BASE/'night-generalist-transport'
    if (root/'job.id').is_file():
        f='transport-training-'+(root/'job.id').read_text().strip()+'.json'
        if (D/f).is_file():sets.append(('V7',root.name,f))
    root=BASE/'night-generalist-open'
    if (root/'job.id').is_file():
        f='open-training-'+(root/'job.id').read_text().strip()+'.json'
        if (D/f).is_file():sets.append(('V8',root.name,f))
    for family,folder,f in sets:
        record=read(D/f)
        for card,progress in record.get('cards',record.get('rows')).items():
            proof=progress['checkpoints'].get('12')
            if not proof:continue
            fit=BASE/folder/record['job']/card/'epoch-1-shard-12.json'
            metadata=read(fit)
            dev=metadata['dev']
            assert metadata['name']==proof['name'] and metadata['step']==proof['step'] and proof['episodes']==802
            a,b=dev['all'],dev['start']
            assert a['n']==1003 and b['n']==49 and dev['transition']['n']==326
            dev['past_start']={k:(1003*a[k]-49*b[k])/954 for k in
                   ('left_mm','right_mm','rotation_err','grip_error','mean_body_err')}
            rows.append(dict(name=metadata['name'],family=family,proof=proof['sha256'],dev=dev))
    return rows

def controls(result):
    lines=['## Matched offline controls','',
        'The same 1,003 windows cover 49 development demonstrations. Errors use the four issued predictions per query. The previous-command reference measures the change in the recorded targets using measured wrists at reset. The 954 non-start rows have a real previous command. They reveal how much accuracy comes from persistence. Rotation is mean absolute error in six coordinates. The base metric combines linear and yaw velocity error. Lower is better.','',
        '| Model | Wrist mm | Non-start mm | Rotation | Base | Grip error | Near grip changes |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: |']
    for r in result['offline']:
        z=r['dev']
        p=z['all']
        pair=lambda field:fmt([z[field]['left_mm'],z[field]['right_mm']],2)
        lines.append(' | '.join(['| '+r['family']+' '+r['name'],pair('all'),pair('past_start'),
            f"{p['rotation_err']:.5f}",f"{p['mean_body_err']:.4f}",f"{100*p['grip_error']:.2f}%",
            f"{100*z['transition']['grip_error']:.2f}% |"]))
    lines+=['','Only 14 of the 326 windows near a grip change contain a right command change in the first four predictions. A low error is compatible with failing to change grip. The reference is a descriptive calculation, never a deployed controller.','',
            '## Execution controls','']
    first=next((r for r in result['offline'] if r['family']=='V4' and r['name']=='prior-2519'),None)
    prior=result['offline'][0]['dev']
    if first and 'horizon_mm' in prior:
        d=first['dev']
        lines+=['In the first prior-anchored V4 fit, right-wrist error at predictions 1, 4 and 16 was '+
            fmt([d['horizon_mm'][str(i)][1] for i in (1,4,16)])+' mm versus '+
            fmt([prior['horizon_mm'][str(i)][1] for i in (1,4,16)])+' mm for persistence. On moving base targets, the model had '+
            f"{d['moving']['planar_mps']:.3f} m/s error vs {prior['moving']['planar_mps']:.3f} m/s for persistence. "+
            f"On stationary targets the model had {d['stationary']['planar_mps']:.3f} m/s vs <0.001 m/s. These are recorded observation checks.",'']
    for v,d in result['stages'].items():
        s=d['summary']
        if not s['n']:continue
        counts=sum(sum(row['repeated']) for row in d['rows'])
        lines.append(f"- {v} covers {s['queries']:,} queries, {counts} adjacent same-camera repeats, maximum decoding error {s['decode_max']:.2g}, applied error {s['applied_max']:.2g} after quaternion normalization, and prior error {s['previous_max']:.2g}.")
        for job,pairs in d['pairs'].items():
            for card,e in pairs.items():
                lines.append(f"  - {job}/{card} verified two distinct workers, ports and recordings. Overlap was {e['overlap']:.1f} s ({100*e['overlap_ratio']:.1f}% of worker span). Combined worker throughput was {e['steps_per_s']:.2f} steps/s.")
    for name,tests in result['throughput'].items():
        for card,e in tests.items():
            host='same' if e['same_host'] else 'different'
            model='same' if e['same_model'] else 'different'
            resources='same' if e['same_resources'] else 'different'
            lines+=['',f"{name}/{card} covers matching scenes and reset states. Including startup and teardown, throughput changed from {e['single_rate']:.2f} to {e['paired_rate']:.2f} steps per allocated GPU-second ({e['observed_ratio']:.2f}×). These runs used {host} hosts, {resources} allocated resources and {model} checkpoints. Treat this as an operational comparison."]
    if (D/'grip-bursts.json').is_file():
        trace=read(D/'grip-bursts.json')
        baseline=trace['training']['prefix_zero']
        extreme=max(trace['models'].items(),key=lambda x:x[1]['max320'])
        name,e=extreme
        if e['max320']>baseline['p50_p90_p99_max'][-1]:
            lines+=['','## Right gripper timing','',
                f"{name} issued {e['max320']} closes in a 320-tick interval. The largest count in 131 matched training previews was {int(baseline['p50_p90_p99_max'][-1])}. "+
                f"In the full preview, {e['short']}/{e['n']} closes reopened before tick 20 after onset, compared with {baseline['short']}/{baseline['commands']} in the matched training windows. "+
                f"{e['conflicting_refresh']} of {len(e['transitions'])} issued transitions contradicted the preceding query’s prediction for that exact tick. "+
                '[Temporal overlap checks](grip-bursts.json) distinguish actual commands from unused predictions.']
    lines+=['','## Evidence around first lift','',
        'These are the nearest recorded wrist and jaw samples to the official 1 cm event. Vertical change uses ±12 ticks around that sample. A rising wrist alone cannot establish which surface made contact.','',
        '| Trial | Scene | Tick | Wrist height L/R, m | Vertical change L/R, mm | Jaw L/R, rad |',
        '| --- | ---: | ---: | --- | --- | --- |']
    for family,stage in result['stages'].items():
        for r in stage['rows']:
            if 'lift_observations' not in r:continue
            marker=r['lift_observations']
            lines.append(' | '.join(['| '+r['run']+'/'+str(r['index']),str(r['scene']),str(marker['ticks'][1]),
                 fmt(marker['z_m'],2),fmt(marker['dz_mm']),fmt(marker['jaw_rad'],2)+' |']))
    return lines+['']

def diagnostic_rows(result):
    lines=['## Preregistered simulation starts','',
         'The [frozen reset plan](reset-preregistration.json) defines nominal, X, Y and yaw comparisons on fresh starts. These rows are separate from the two reused development scenes above. Eight uniform confirmation seeds remain a separate evaluation.','',
         '| Trial | Group | Seed | Model | Base XY, m | Yaw ° | 1 cm | Stable | First right close |',
         '| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |']
    for d in result['diagnostic']:
        for r in d['rows']:
            p=r['base']['160']
            right='—' if r['right'] is None else str(round(r['right']/50,2))
            lines.append(' | '.join(['| '+r['run']+'/'+str(r['index']),r['stratum'],str(r['scene']),
               r['variant'],fmt(p[:2],2),f'{p[2]:.1f}',val(r['lifted']),val(r['stable']),right+' |']))
    for d in result['diagnostic']:
        if d['pending'] or d['failed']:lines+=['',f"{d['run']} has {len(d['pending'])} pending and {len(d['failed'])} excluded."]
        for card,e in d['pairs'].items():
            lines+=['',f"{d['run']}/{card} verified independent workers, ports and recordings, overlap {100*e['overlap_ratio']:.1f}%, combined {e['steps_per_s']:.2f} ticks/s."]
    return lines+['']


def fmt(pair,n=1):
    return '/'.join(f'{x:.{n}f}' for x in pair)
def val(number):
    return '—' if number is None else str(number)

def render(result):
    stages=result['stages']
    demo=result['reference']
    lines=['# Independent GR00T preview checks','',
        'All rows start from reset. Counts cover completed, audited previews only. A 1 cm rise is the first official event. It does not identify the hand or prove a grasp. Early refers to a right close before a stable opening, including when the lid never opens.','',
        '| Model | Audited | Pending | Excluded | Commands | Queries | 1 cm | Stable | Early | Full episodes |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for version,stage in stages.items():
        s=stage['summary']
        lines.append('| '+version+' | '+' | '.join(str(s[k]) for k in ('n','pending','excluded','commands','queries','lift','stable','premature','full'))+' |')
    lines+=['','The command and observation ledgers are checked separately for each model family. Each row covers the first 160 ticks (3.2 s) for motion and the entire preview for events. XY and yaw are measured robot displacements from both wrist frames at tick 160. Speed is the mean commanded base speed. Wrist changes show median measured translation and rotation per 80 ms. Refresh shows the median commanded orientation jump versus the preceding tick, sampled every four ticks. Pairs are left/right. Rise is time to gain 10 cm in wrist height. Times are seconds.','',
        'Matched all-zero train starts (131 episodes) give median speed '+str(round(demo['speed'][1],3))+' m/s, wrist motion '+fmt(demo['approach']['motion_mm'])+' mm and '+fmt(demo['approach']['motion_deg'],2)+'°, and refresh '+fmt(demo['approach']['command_change_deg'],2)+'°. Both wrists cleared 10 cm by 1.04 s at the median. The first right close had a median of 13.06 s. Camera images vary even on repeated live scenes.','']
    for version,stage in stages.items():
        if not stage['rows']:continue
        lines+=['## '+version,'',
            '| Trial | Scene | Model | m/s | Base XY, m | Yaw ° | Wrist mm | Wrist ° | Refresh ° | Rise L/R | 1 cm | Stable | First right close |',
            '| --- | --- | --- | ---: | --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: |']
        for r in stage['rows']:
            p=r['base']['160']
            a=r['approach']
            right='—' if r['right'] is None else str(round(r['right']/50,2))
            lines.append(' | '.join(['| '+str(r['run'])+'/'+str(r['index']),str(r['scene']),r['variant'],
                f"{r['command_speed']:.3f}",fmt(p[:2],2),f'{p[2]:.1f}',fmt(a['motion_mm']),
                fmt(a['motion_deg'],2),fmt(a['command_change_deg'],2),
                '/'.join('—' if t is None else f'{t/50:.2f}' for t in r['rise_ticks']),
                val(r['lifted']),val(r['stable']),right+' |']))
        lines+=['']
    if result['diagnostic']:lines+=diagnostic_rows(result)
    lines+=controls(result)
    lines+=['[Full evidence](stages.json) includes the second window at ticks 164–348, command tracking, late movement, jaw proxies, image hashes, and error maxima. Jaw displacement alone cannot establish contact.']
    tmp=D/'stages.md.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(D/'stages.md')

if __name__=='__main__':
    torch.set_num_threads(1)
    report=summarize()
    write('stages.json',report)
    render(report)

