"""From-reset pickup comparison on the first eight previously authorized scenes."""
from wipe_next import *
from sponge_audit import evidence
stage=st(53)
def protocol():
    starts=[]
    for i in range(29,33):
        for k,v in sorted(done(st(i)).items()):
            if (v['approach']=='fusion2' and v['aim']=='mv-paired' and
                v['permit'] is not None and not v['premature'] and v['scene_seed'] not in starts):
                starts.append(v['scene_seed'])
    starts=starts[:8]
    assert len(starts)==8 and max(starts)<7600
    old=read(S/(st(51)+'.json'))[0]
    assert old['approach']=='fusion2' and old['aim']=='mv-paired' and old['limit']==2900
    assert all(old[k] for k in ('settled','drop_guard','extra_lid','enable_next','sponge_validated'))
    plan=[dict(old,scene_seed=n,aim=a) for a in ('mv-direct','mv-paired') for n in starts]
    assert all(dict(d,aim='mv-paired')==p for d,p in zip(plan[:8],plan[8:]))
    return plan

def report(plan,job):
    rows=done(stage)
    joint=[i for i in range(8) if all(j in rows and rows[j]['permit'] is not None and not rows[j]['premature'] for j in (i,i+8))]
    txt=['# Testing the three-camera pickup from reset', '',stamp()+f' · {len(rows)}/16 trials · Job {job} · [Architecture](GalBot-final-plan.md) · [Initial screen](GalBot-recheck.md) · [Assisted comparisons](GalBot-next.md)','',
        'Two groups of four. Select the first eight distinct scene IDs with a previous correct pickup permission under the spatial opener in C29–32, in batch and trial order. This enriches for openings. These are development repeats. They do not estimate performance on unseen starts. No recorded prefix. The 58-second limit, camera and grip checks, packing and sponge approach match C51. Only pickup training differs. Rendered views may vary between resets of a scene.','','Only count pairs that reached pickup on both sides to compare pickup. Count all completed previews for overall progress. The sponge column shows evidence after a permission.','',
        '| Group | Scene | Training | Lid settled | Pickup allowed | Close | Carry | Packed | Sponge | Early |','|---|---|---|---|---|---|---|---|---|---|']
    for i in range(8):
        for j in (i,i+8):
            row=[1+i//4,plan[j]['scene_seed'],plan[j]['aim'][3:]]
            if j in rows:
                v=rows[j]
                assert not v.get('assisted') and all(v[k]==plan[j][k] for k in ('scene_seed','aim','approach','limit','enable_next'))
                a=tally([v])
                sponge='Blocked'
                if v['sponge_permit'] is not None:
                    sponge=evidence(v,next((S/stage).glob(str(j)+'-*/summary.json')).parent)
                early=not safe([v])
                if sponge=='hold candidate' or early:alert('c53-review-'+str(j),f'Check C53 trial {j}, sponge {sponge}, early {early} before any controller change.')
                row+=[a[1],a[2],a[3],a[4],a[7],sponge,early]
            else:row+=['Pending']+['—']*6
            txt.append('| '+' | '.join(map(str,row))+' |')
    txt+=['',f'Pairs authorized on both sides so far — {len(joint)} of 8.','']
    for offset,name in ((0,'Direct'),(8,'Paired')):
        x=tally([rows[k+offset] for k in joint])
        y=tally([r for k,r in rows.items() if offset<=k<offset+8])
        line=f'{name} across {y[0]} previews had {y[2]} permissions, {y[4]} carries and {y[7]} placements. On the {x[0]} mutually authorized starts it had {x[3]} closes, {x[4]} carries and {x[7]} placements.'
        txt+=[line,'']
        if len(rows)==16:note('c53-end-'+name,line+' Early permissions across all previews '+str(not safe(rows.values()))+'. [Details]('+str(O/'GalBot-intent-reset.md')+').')
    atomic(O/'GalBot-intent-reset.md','\n'.join(txt))
    return len(rows)

def run():
    plan=protocol()
    print(stamp(),[x['scene_seed'] for x in plan[:8]],flush=True)
    if '--check' in sys.argv:return
    if not ids(stage):
        assert all(len(done(st(i)))==16 and safe(done(st(i)).values()) for i in [49,51])
        report(plan,'waiting for resources')
        while alive() and lanes(queue())<2:time.sleep(8)
        if not alive():return
        job=launch(stage,plan,max_workers=4)
        note('c53-begin',f'C53 job {job}. In C49 no simultaneous permission was observed. Test paired and direct pickup in two groups of four previous permission scenes with the same spatial opening, sponge approach, and camera checks. Retain the full denominator plus the authorized pairs. No controller is automatically promoted. [Tracker]('+str(O/'GalBot-intent-reset.md')+').')
    assert read(S/(stage+'.json'))==plan
    job=ids(stage)[0]
    while pending():
        if report(plan,job)==16:return
        if not active(queue(),stage):
            time.sleep(10)
            if report(plan,job)<16:alert('c53-incomplete','Review partial C53 trials before any comparisons.')
            return
        time.sleep(18)
if __name__=='__main__':
    lock=open(D/'intent-reset.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run()
