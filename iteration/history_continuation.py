"""Compare direct and paired pickup after the motion-history opener on fresh positions."""
from wipe_next import *
from sponge_audit import evidence
import ast
def plans():
    old=set()
    for f in S.glob('*.json'):
        if f.stem in (st(55),st(56)):continue
        rs=read(f)
        if isinstance(rs,list):old.update(r.get('scene_seed') for r in rs if isinstance(r,dict))
    scenes=random.Random(552812).sample([k for k in range(1050,7000) if k not in old],16)
    ref=read(S/(st(54)+'.json'))[10]
    assert ref['approach']=='motion0' and ref['enable_next'] and ref['sponge_validated'] and ref['extra_lid'] and ref['settled']
    result={}
    for i in [55,56]:
        stage=st(i);f=S/(stage+'.json')
        seeds=[v['scene_seed'] for v in read(f)[:8]] if f.exists() else scenes[(i-55)*8:(i-54)*8]
        plan=[dict(ref,scene_seed=u,aim=m) for m in ['mv-direct','mv-paired'] for u in seeds]
        src=ast.parse(Path('iteration/approach_confirm.py').read_text())
        chk=next(n for n in ast.walk(src) if isinstance(n,ast.If) and ast.unparse(n.test)=="spec.get('enable_next')" and 'guardedC55' in ast.unparse(n))
        fn=compile(ast.Module(body=[chk],type_ignores=[]),'<configuration>','exec')
        for k,r in enumerate(plan):exec(fn,dict(stage=stage,k=k,spec=r,specs=plan))
        result[stage]=plan
    assert len({r['scene_seed'] for v in result.values() for r in v})==16
    return result
def display(groups):
    msg=['# Fresh starts with the history opener', '',stamp()+' · [C54 results](GalBot-fresh-direct.md) · [Placement clip](GalBot-release-C54-10.mp4) · [Log](../log.md)','',
         'Both methods use the same motion-history opener and require the original seating check before sponge pickup. Each group pairs eight new positions. Each autonomous preview lasts up to 58 seconds. Compare pickup only on positions where both received permission.','',
         '| Group | Job | Pickup | Finished | Lid stable | Allowed | Carry | Released | Packed | Sponge allowed | Early |','|---|---|---|---|---|---|---|---|---|---|---|']
    for stage,plan in groups.items():
        d=done(stage)
        for method in ('mv-direct','mv-paired'):
            xs=[v for v in d.values() if v['aim']==method];t=tally(xs)
            job=','.join(ids(stage)) or 'Waiting'
            msg.append('| '+' | '.join(map(str,[stage[-3:],job,method[3:],str(t[0])+'/8',t[1],t[2],t[4],t[6],t[7],sum(r['sponge_permit'] is not None for r in xs),sum(not safe([r]) for r in xs)]))+' |')
        if len(d)==16:
            mutual=sum(all(d[i]['permit'] is not None for i in [k,k+8]) for k in range(8))
            note('history-results-'+stage,' '.join(msg[-2:])+f' Mutually authorized pairs {mutual}/8. [Results]('+str(O/'GalBot-history-continuation.md')+').')
    atomic(O/'GalBot-history-continuation.md','\n'.join(msg)+'\n')
def run():
    groups=plans()
    if '--check' in sys.argv:print([v['scene_seed'] for g in groups.values() for v in g[:8]]);return
    assert len(done(st(54)))==16 and safe(done(st(54)).values()) and placed(done(st(54))[10])
    for stage,plan in groups.items():
        spec(stage,plan);assert read(S/(stage+'.json'))==plan
    for stage,plan in groups.items():
        if not ids(stage):
            while alive() and lanes(queue())<1:time.sleep(15)
            if not alive():return
            job=launch(stage,plan,max_workers=4 if stage==st(55) else 8)
            note('history-new-'+stage,f'Job {job} tests both pickup variants with the history opener on eight fresh scenes. In C54 it had the only verified placement. Keep the same closure, grip, release and seating checks. Stop this series on early permission, an incomplete group, or after C56. [Tracker]('+str(O/'GalBot-history-continuation.md')+').')
        while alive():
            display(groups)
            rows=done(stage)
            if not safe(rows.values()):
                alert(stage+'-review','Inspect premature movement before further trials.');return
            if len(rows)==16:break
            if not active(queue(),stage):
                time.sleep(12)
                if len(done(stage))<16:alert(stage+'-partial','Check incomplete trials before further comparisons.');return
            time.sleep(20)
        if not alive():return
    display(groups)
if __name__=='__main__':
    lock=open(D/'history-continuation.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run()
