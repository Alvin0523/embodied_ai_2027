"""From-reset test of the original seated-part check and sponge approach on two openers."""
from wipe_next import *
from sponge_audit import evidence
stage=st(51)
def protocol():
    original=read(S/'guardedC42.json')[0]
    assert original['enable_next'] and original['extra_lid'] and original['settled'] and original['drop_guard']
    assert original['aim']=='mv-paired' and original['sponge_method']=='aligned-central' and original['limit']==2900
    previous=[(50,4),(44,0),(29,6),(35,5)]
    examples=[done(st(i))[k] for i,k in previous]
    assert all(placed(v) and not v.get('assisted') for v in examples)
    repeat=[v['scene_seed'] for v in examples]
    assert repeat==[3190,9479,6361,6619]
    dest=S/(stage+'.json')
    if dest.exists():
        new=[read(dest)[i]['scene_seed'] for i in (2,3,6,7)]
    else:
        used=set()
        for f in S.glob('*.json'):
            data=read(f)
            if isinstance(data,list):used.update(r.get('scene_seed') for r in data if isinstance(r,dict))
        new=random.Random(5194).sample([s for s in range(1010,5900) if s not in used],4)
    starts=repeat[:2]+new[:2]+repeat[2:]+new[2:]
    assert len(set(starts))==8 and max(new)<7600
    return [dict(original,approach=name,scene_seed=u) for name in ('fusion2','motion0') for u in starts]
def report(plan,job):
    rows=done(stage)
    out=['# From reset through the sponge attempt','',stamp()+' · Job '+job+' · [Plan](GalBot-final-plan.md) · [Reports](GalBot-hourly.md)','',
         'Two groups of four starts. Each group includes two repeat positions with an earlier placement and two new positions. Both controllers use paired three-camera pickup and the original sponge alignment. The robot must confirm stable seating before approaching the sponge. There is no recorded prefix. Each preview ends at 58 seconds. A hold needs six elevated readings under load after the sponge point.','',
         '| Round | Start | Set | Opener | Stable lid | Placed | Sponge allowed | Closed | Grip evidence | Early |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for k in range(8):
        for j in (k,k+8):
            m=plan[j];a=rows.get(j)
            values=[1+k//4,m['scene_seed'],'Repeat' if k%4<2 else 'Fresh',names[m['approach']]]
            if a:
                assert a['scene_seed']==m['scene_seed'] and not a.get('assisted') and a['enable_next']
                folder=next((S/stage).glob(str(j)+'-*/summary.json')).parent
                outcome=evidence(a,folder)
                early=bool(a['premature'] or a['premature_sponge'])
                if a['sponge_permit'] is None:outcome='No opportunity'
                values += ['1b_lid_stable_open' in a['scores'],placed(a),a['sponge_permit'] is not None,a['sponge_close'] is not None,outcome,early]
                if outcome=='hold candidate' or early:alert('c51-check-'+str(j),'Check C51 trial '+str(j)+' from reset. Grip '+outcome+', early '+str(early)+'. Review before changing controllers.')
            else:values+=['Pending']+['—']*5
            out.append('| '+' | '.join(map(str,values))+' |')
    atomic(O/'GalBot-integrated.md','\n'.join(out)+'\n')
    return rows
def run():
    plan=protocol()
    print(stamp(),[r['scene_seed'] for r in plan[:8]],flush=True)
    if '--check' in sys.argv:return
    if not ids(stage):
        report(plan,'waiting for two slots')
        while alive():
            if lanes(queue())>=2 and len(collect('w9'))==4:break
            time.sleep(8)
        if not alive():return
        assert safe(done(st(44)).values()) and safe(done(st(50)).values())
        job=launch(stage,plan,max_workers=2)
        note('c51-start',f'C51 job {job} reconnects the original sponge approach after live seating verification. Compare spatial and absolute-history openers in two groups, each on two previously packed and two fresh starts. No recorded actions. Preserve the same 58 second limit and guards as C42. Exclude this practice set from the C43 to C48 comparison. [Tracker]('+str(O/'GalBot-integrated.md')+')')
    assert read(S/(stage+'.json'))==plan
    job=ids(stage)[0]
    while pending():
        rows=report(plan,job)
        if len(rows)==16:
            for name in ('fusion2','motion0'):
                for fresh in (True,False):
                    v=[r for i,r in rows.items() if (i%4>=2)==fresh and r['approach']==name]
                    note(f'c51-{name}-{fresh}',f'C51 {name}, fresh {fresh}. Four starts, stable lids {tally(v)[1]}, packed {tally(v)[7]}, sponge permissions {sum(r["sponge_permit"] is not None for r in v)}, closes {sum(r["sponge_close"] is not None for r in v)}, early {not safe(v)}. See [grip tests]('+str(O/'GalBot-integrated.md')+').')
            return
        if not active(queue(),stage):
            time.sleep(10)
            if len(done(stage))<16:
                alert('c51-incomplete','Review incomplete C51 records and logs.');return
        time.sleep(20)
if __name__=='__main__':
    if '--check' not in sys.argv:
        lock=open(D/'integrated.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run()
