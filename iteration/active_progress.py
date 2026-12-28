"""Post-run dashboard. Only completed trials are counted. No controller imports this module."""
from mv_matched import *
from collections import Counter
from sponge_audit import evidence
import json,sys,time,traceback
names=dict(aligned='Aligned',intent='Hand forecast',motion4='Relative + history',motion5='Relative + history + tracking',blend2='Four-head mean',fusion2='Spatial',left2='Left-led',motion0='History',motion1='History + tracking',motion2='History + contact',motion3='History + tracking + contact')
def placed(v):
    return (not v.get('premature') and not v.get('grip_lost') and v['release_tick'] is not None
            and v['scores'].get('3_part_in_box_stable',-1)>=v['release_tick']/50)
def tally(rows):
    return [len(rows),sum('1b_lid_stable_open' in v['scores'] for v in rows),sum(v['permit'] is not None for v in rows),
            sum(v['first_close'] is not None for v in rows),sum(v['carry_tick'] is not None for v in rows),
            sum(bool(v.get('grip_lost')) for v in rows),sum(v['release_tick'] is not None for v in rows),
            sum(placed(v) for v in rows),sum(v['premature'] for v in rows)]
def st(i):return f'guardedC{i:02}'
def stats():
    active=queue()
    used=sum(v[-1] for v in active if v[2]=='RUNNING')
    live=Counter(v[1] for v in active if v[1].startswith(('ct-check-guardedC','ct-shared-start','wipe-','tray-')) and v[2]=='RUNNING')
    a={i:list(done(st(i)).values()) for i in range(29,100) if (S/(st(i)+'.json')).exists()}
    out=['# GalBot training and simulation','',stamp()+f' · {sum(live.values())} GalBot GPUs running · {used} account GPUs in use','']
    if live:out+=[' · '.join(f'{key.removeprefix("ct-check-guarded")} on {n}' for key,n in sorted(live.items())),'']
    out+=['[Pickup comparison](GalBot-intent-reset.md) · [Matched assisted starts](GalBot-shared-start.md) · [Side by side](GalBot-pickup-6841.mp4) · [Floor withdrawal](GalBot-w12-0.mp4)','']
    from wipe_status import wipe_status
    section,trial_rows=wipe_status()
    out+=section
    out+=['## Autonomous runs from reset' ,'',
          'All three cameras are live. Scoring checks happen after each trial. A placement requires the simulator’s stable box event after release, no early permission and no detected slip. C42 continues to sponge pickup on four known starts, twice each. Its repeats are reported separately from fresh starts.','',
          '| Batch | Opening and pickup | Finished | Lid stable | Allowed | Close | Carry | Lost | Release | Placed | Early |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    result={};clips=[]
    for i,items in a.items():
        spec=read(S/(st(i)+'.json'))
        methods=list(dict.fromkeys((r['approach'],r['aim']) for r in spec))
        for m,aim in methods:
            rows=[r for r in items if r['approach']==m and r['aim']==aim]
            n=sum(r['approach']==m and r['aim']==aim for r in spec)
            label=names.get(m,m)+' / '+{'mv-paired':'predicted future','mv-direct':'direct','veto':'wrist'}.get(aim,aim)
            z=tally(rows);result[str(i)+' '+label]=z
            out.append('| C'+str(i)+' | '+label+' | '+str(z[0])+'/'+str(n)+' | '+' | '.join(map(str,z[1:]))+' |')
            for v in rows:
                if not placed(v):continue
                k=v['k'];seed=v['scene_seed']
                video=next((p for p in (O/f'GalBot-autonomous-C{i}-{k}-{seed}.mp4',O/f'GalBot-autonomous-{seed}.mp4' if i==29 else O/'absent',O/f'GalBot-release-C{i}-{k}.mp4',O/f'GalBot-guardedC{i}-{k}.mp4') if p.exists()),None)
                clips.append((i,k,seed,v['release_tick']/50,v['scores']['3_part_in_box_stable'],video))
    out+=['','C31 and C33 use the same eight starts. C32 and C34 share eight new starts. Each controller must open the lid independently, so the number of permitted pickups can differ. C35 and later batches are identified in the decision log.','',
          '## Stable placements','', '| Trial | Start | Released | Stable | Footage |','|---|---:|---:|---:|---|']
    for i,k,seed,t,b,path in sorted(clips,reverse=True):
        link=f'[Watch]({path})' if path else 'Rendering'
        out.append(f'| C{i}-{k} | {seed} | {t:.2f} s | {b:.2f} s | {link} |')
    full=[]
    if 42 in a:
        out+=['','## Sponge pickup from reset','',
              '| Trial | Start | Placed | Permission | Close | Early sponge | Hold check |','|---|---|---|---|---|---|---|']
        for v in a[42]:
            folder=next((p.parent for p in (S/st(42)).glob(str(v['k'])+'-*/summary.json') if read(p)==v),None)
            row=['C42-'+str(v['k']),v['scene_seed'],placed(v),v.get('sponge_permit') is not None,v.get('sponge_close') is not None,v.get('premature_sponge'),evidence(v,folder)]
            full.append(row)
            out.append('| '+' | '.join(map(str,row))+' |')
        if not full:out.append('| C42 | Pending | — | — | — | — | — |')
    out+=['','## Sponge pickup after assisted placement','',
          'Recorded actions reach the release phase. Subsequent control uses live observations. Reject attempts that fail to recreate placement. A 1 cm event alone can be a bump. Review raised, loaded gripper candidates on video.','',
          '| Trial | Source | Method | Stable box | Permission | Close | Hold check |','|---|---|---|---|---|---|---|']
    checks=[]
    for f in sorted((D.parent/'assisted').glob('a[789]-*/summary.json')):
        r=read(f);z=evidence(r,f.parent)
        checks.append([r['ep'],r.get('sponge_method'),r['plausible_start'],r.get('early'),z])
        out.append('| '+' | '.join(map(str,[f.parent.name.rsplit('-',1)[0],r['ep'],r.get('sponge_method'),r['plausible_start'],r['permit'] is not None,r['next_grip'] is not None,z]))+' |')
    if not checks:out.append('| A7 | Four placement trajectories | Two methods | Pending | — | — | — |')
    out+=['',f'[A7-0 original grasp]({O}/GalBot-sponge-a7-0.mp4) · [A7-4 wrist correction]({O}/GalBot-sponge-a7-4.mp4) · [Rotation audit]({O}/GalBot-seat-rotation.json)']
    for label in ['a7','a8','C42']:
        links=[f'[{p.stem.removeprefix("GalBot-release-")}]({p})' for p in sorted(O.glob(f'GalBot-release-{label}-*.mp4'))]
        if links:out+=['', ' · '.join(links)]
    out+=['',f'[Methods and reset results]({O}/GalBot-methods.md) · [Original reference list]({O}/GalBot-research-review.html) · [Decision log]({O.parent}/log.md) · [All trials]({O}/GalBot-tray.html)']
    atomic(O/'GalBot-current.md','\n'.join(out)+'\n')
    atomic(O/'GalBot-current.json',json.dumps(dict(updated=stamp(),live=live,account=used,results=result,checks=checks,from_reset=full,wiping=trial_rows),indent=2))
    print(stamp(),dict(live),len(clips),'placements',len(checks),'sponge checks',flush=True)
if __name__=='__main__':
    lock=open(D/'progress.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while pending():
        try:stats()
        except Exception:traceback.print_exc()
        if '--once' in sys.argv:break
        time.sleep(25)
