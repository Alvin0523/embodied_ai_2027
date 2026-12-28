"""Bounded, restartable Slurm follow-up for the wrist feedback experiment."""
import datetime as dt,os,time,subprocess,json,fcntl,traceback,html,re
from pathlib import Path
from progress_watch import atomic,read,O
S=Path('out/approach-study/confirm')
deadline=float(Path('out/galbot-live/deadline').read_text())
def stamp():return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%d %b %H:%M SGT')
def alert(tag,message):
    p=S/'issues.json'
    issues=read(p) if p.is_file() else {}
    if tag not in issues:
        issues[tag]=stamp()+' · '+message
        print(issues[tag],flush=True)
        atomic(p,json.dumps(issues,indent=2))
        atomic(O/'GalBot-alerts.txt','\n'.join(issues.values())+'\n')
def stopped():
    return any((p/'STOP').exists() for p in (S,S.parent,Path('out/joint-pilot'),Path('out/joint-drive'),Path('out/transfer'))) or time.time()>=deadline
def shell(*args):
    return subprocess.check_output(args,text=True,timeout=25).strip()
def queue():
    jobs=[]
    for row in shell('squeue','-h','-r','-u',os.environ['USER'],'-o','%i|%j|%T|%b|%M|%R').splitlines():
        j,name,state,gres,age,reason=row.split('|',5)
        if 'gpu' in gres:jobs.append((j,name,state,age,reason,sum(int(g.split(':')[-1]) for g in gres.split(',') if 'gpu' in g and g.split(':')[-1].isdigit())))
    return jobs
def done(stage):
    d={}
    for p in sorted((S/stage).glob('*/'+('ready.json' if stage in ('fit','hfit') else 'summary.json'))):
        r=read(p)
        if stage in ('fit','hfit'):
            assert r['episodes']==802
            r['fit']=str(p.parent)
        else:assert r['steps']==r['limit'] or r['complete']
        d[r['k']]=r
    return d
def ids(stage):
    return [p.read_text().strip().split(';')[0] for p in [S/(stage+'.id'),S/(stage+'.retry.id')] if p.exists()]
def active(jobs,stage):
    return [j for j in jobs if j[0].split('_')[0] in ids(stage)]
def submit(stage,indices,capacity,retry=False):
    out=S/(stage+('.retry' if retry else '')+'.id')
    if out.exists() or not indices or capacity<1 or stopped():return False
    minutes=180 if stage.startswith('full') else 40 if stage in ('fit','hfit') else 25
    if time.time()+60*minutes>deadline:
        alert('deadline','Insufficient time for another bounded job before the local deadline.')
        return False
    (S/stage).mkdir(exist_ok=True)
    name='ct-check-'+stage
    if any(j[1]==name for j in queue()):return False
    array=','.join(map(str,indices))+'%'+str(min(capacity,len(indices)))
    job=shell('sbatch','--parsable','-p','raus','-c','8','--mem=82G','--time='+str(minutes),'--gres=gpu:1','--array='+array,'-J',name,'-o',str(S/(stage+'-%A-%a.log')),'pilot/approach-confirm.sh',stage).split(';')[0]
    assert job.isdigit()
    atomic(out,job)
    print(stamp(),stage,job,indices,flush=True)
    return True
def closed(stage,jobs,n):
    if not ids(stage) or active(jobs,stage):return False
    have=done(stage)
    return len(have)==n or (S/(stage+'.retry.id')).exists()
def stable(r):return '1b_lid_stable_open' in r.get('scores',{})
def lift(r):return '2_part_lifted_1cm' in r.get('scores',{})
def key(r):return (lift(r),stable(r),'1a_lid_lifted_1cm' in r['scores'],-r['early_closed'],-r['k'])
def spec(stage,rows):
    f=S/(stage+'.json')
    if rows and not f.is_file():atomic(f,json.dumps(rows,indent=2))
def candidate(r,limit=1700):
    return {**{k:r[k] for k in ('model','hide','stride','fit') if k in r},'limit':limit}
def reviewed(rows):
    # A lid score alone cannot verify the alignment or which hand touched the handle.
    for r in rows:
        if not lift(r) or not stable(r):continue
        for path in (S/r['stage']).glob(str(r['k'])+'-*/review.json'):
            if read(path.parent/'summary.json')!=r:continue
            proof=read(path)
            if all(proof.get(k) is True for k in ('square_to_chamber','left_on_left_handle','right_on_right_side','right_grasp_inside')):return True
    return False
def plan(jobs):
    a=list(done('repeat').values())
    ref=[r for r in a if r['hide']]
    if closed('repeat',jobs,8):
        hits=sum(map(stable,ref))
        if hits>=2:spec('fullbase',[dict(model=1,hide=True,limit=45000)])
        else:alert('early','The selected original model did not repeat stable opening twice. Skipping its full benchmark.')
        if not any(map(lift,ref)):alert('pickup',f'Original model with tracking error hidden received the lid milestone in {hits}/{len(ref)} repeats. No part lift. Check grasp alignment before expanding pickup training.')
    if closed('fit',jobs,4):
        fits=done('fit')
        spec('screen',[dict(model=k,fit=v['fit'],hide=True,limit=1700) for _ in range(2) for k,v in sorted(fits.items())])
        if not fits:alert('no-fit','All fits failed after retries. No model will be advanced.')
    if (S/'screen.json').exists() and closed('screen',jobs,len(read(S/'screen.json'))) and closed('stride',jobs,4):
        rows=list(done('screen').values())+list(done('stride').values())
        winners={}
        for r in sorted(rows,key=key,reverse=True):
            if stable(r):winners.setdefault((r.get('fit'),r.get('stride',4)),candidate(r))
        top=list(winners.values())[:2]
        if top:spec('verify',top*5)
        else:alert('screen','No stable opening across the newly trained and timing variants. Do not promote any. Review the recorded approaches.')
    if (S/'verify.json').exists() and closed('verify',jobs,len(read(S/'verify.json'))):
        groups={}
        for r in done('verify').values():groups.setdefault((r.get('fit'),r.get('stride',4)),[]).append(r)
        winners=[rr for rr in groups.values() if len(rr)==5 and sum(map(stable,rr))>=2]
        if winners:
            best=max(winners,key=lambda x:(sum(map(lift,x)),sum(map(stable,x)),-sum(r['early_closed'] for r in x)))
            if reviewed(best):spec('fullnew',[candidate(best[0],45000)])
            elif any(map(lift,best)):alert('review-contact','Check approach and both hand assignments against video before another full run.')
            if not any(map(lift,best)):alert('verify-pickup','Opening repeated, but no part lift in the selected follow-up. Inspect the wrist video. No more blind fitting.')
        else:alert('verify','None of the confirmed alternatives opened stably in two of five fresh resets. No further sweep.')
    if closed('hfit',jobs,2) and closed('fit',jobs,4):
        controls=done('fit');hist=done('hfit')
        test=[]
        for k in (0,1):
            if k not in hist or k*2 not in controls:
                alert('hfit-missing-'+str(k),'No matched history pair for seed '+str([81,109][k]))
                continue
            pair=[controls[k*2],hist[k]]
            if not all(pair[0][name]==pair[1][name] for name in ('draw_hash','step','episodes','continuation_seed','training_mask_probability')):
                alert('hfit-unmatched-'+str(k),'History control mismatch. Pair excluded from simulator comparison.')
                continue
            test.extend(dict(model=k*2,fit=r['fit'],hide=True,limit=1700) for r in pair)
        spec('hcheck',test*5)
    if (S/'hcheck.json').exists() and closed('hcheck',jobs,len(read(S/'hcheck.json'))):
        rows=list(done('hcheck').values())
        eligible=[]
        for k in (0,2):
            rr=[r for r in rows if r['model']==k]
            a=[v for v in rr if Path(v['fit']).parent==S/'fit']
            b=[v for v in rr if Path(v['fit']).parent==S/'hfit']
            if len(a)==len(b)==5 and sum(map(stable,b))>=2 and sum(map(lift,b))>sum(map(lift,a)):
                eligible.append(b)
        if eligible:
            best=max(eligible,key=lambda x:(sum(map(lift,x)),sum(map(stable,x))))
            if reviewed(best):spec('fullhistory',[candidate(best[0],45000)])
            else:alert('review-history','Check hand assignments and the inside grasp in the history trial before another full run.')
        else:alert('hcheck','No matched history variant improved part lifts with repeated stable lid scores. Stop this branch and inspect the handoff.')
    phase=S.parent/'phase'
    if (phase/'short.json').exists():
        a,b=[read(phase/(k+'.json')) for k in ('opening','short')]
        assert all(a[key]==b[key] for key in ('episodes','dev_episodes','windows','validation_windows','epoch','seed','training_right_close'))
        assert a['episodes']==802 and a['training_right_close']==0
        ref=read(S/'verify.json')[0]
        spec('lidonly',[dict(**{**ref, 'limit':680},approach=mode) for mode in ('opening','short')]*4)
        if closed('lidonly',jobs,8):
            rr=list(done('lidonly').values())
            counts=[]
            for mode,title in [('opening','Whole task'),('short','Lid prompt')]:
                rows=[r for r in rr if r['approach']==mode]
                counts.append(f"{title} · {sum(map(stable,rows))}/{len(rows)} stable openings, {sum(r['transfer'] is not None for r in rows)} switched to lid control.")
            alert('lidonly-review',' '.join(counts)+' Review handle contact. The pickup controller was disabled during these tests.')
    elif (phase/'short-fit.id').exists():
        job=(phase/'short-fit.id').read_text().strip()
        if not shell('squeue','-h','-u',os.environ['USER'],'-o','%A').splitlines().count(job) and time.time()-(phase/'short-fit.id').stat().st_mtime>45:
            alert('short-fit-failed','The phase prompt fit did not produce its checkpoint. Check Slurm and the cache logs before rollout.')
    if (S/'lidhold.json').exists() and closed('lidhold',jobs,7):
        rows=list(done('lidhold').values())
        alert('lidhold-review',f"Long opening trials · {sum(map(stable,rows))}/{len(rows)} stable milestones. Review the last frames and right hand before enabling the pickup model.")
    if (S/'lidmean.json').exists() and closed('lidmean',jobs,6):
        rows=list(done('lidmean').values())
        alert('lidmean-review',f"Smoothed transition tests · {sum(map(stable,rows))}/{len(rows)} stable openings. Check the wrist recordings before enabling pickup.")
    if (S/'handoff.json').exists() and closed('handoff',jobs,len(read(S/'handoff.json'))):
        matches=list(done('handoff').values())
        counts=[]
        for method in ('coordinated','earlier'):
            rr=[r for r in matches if r['approach']==method]
            counts.append(f"{method} · {sum(map(stable,rr))}/{len(rr)} stable openings and {sum(map(lift,rr))}/{len(rr)} part lifts")
        alert('handoff-review','Longer contact tests finished. '+'. '.join(counts)+'. Check the left handle before further training.')
    if (S/'inside.json').exists() and closed('inside',jobs,len(read(S/'inside.json'))):
        rr=list(done('inside').values())
        message=f"First-part tests complete. {sum(map(stable,rr))}/{len(rr)} reached stable opening and {sum(map(lift,rr))}/{len(rr)} lifted the old part."
        alert('inside-review', message+' Check the two handle views and the right grasp before promotion.')
    if (S/'front.json').exists():
        rows=list(done('front').values())
        if any(abs(r['heading']['steps']['160'][2])>15 for r in rows):
            alert('front-heading','An approach trial turned over 15 degrees by 3.2 seconds. Inspect the approach before any contact evaluation.')
        if closed('front',jobs,len(read(S/'front.json'))):
            alert('front-review','Approach tests finished. Verify chamber centering, left handle and right support in the recordings before evaluating extraction.')
    for stage in ('fullbase','fullnew','fullhistory'):
        for r in done(stage).values():
            if not lift(r):alert(stage,f"{stage} finished with {r['score']}/13 and no part lift. Review approach and first contact.")
def inspect(jobs):
    for j,name,state,age,reason,n in jobs:
        if not name.startswith('ct-check-'):continue
        reason=reason.strip('()')
        if state=='PENDING' and reason not in ('Dependency','Resources','Priority','JobArrayTaskLimit','None') and not reason.startswith('ReqNodeNotAvail'):
            alert('pending'+j,'Slurm waiting for '+j+' · '+reason)
        if state!='RUNNING':continue
        log=S/(name[9:]+'-'+j.replace('_','-')+'.log')
        if log.exists() and time.time()-log.stat().st_mtime>360:
            alert('slow'+j,'No log progress for over six minutes on '+j+'. Inspect '+log.name+'. The Slurm time limit bounds this job.')
def tick():
    jobs=queue()
    inspect(jobs)
    plan(jobs)
    stages=['repeat','fit','hfit','stride','fullbase','screen','verify','fullnew','hcheck','fullhistory','front','inside','handoff','lidonly','lidmean','lidhold','guarded','guarded2','guarded3','guarded4','guarded5','guarded6','guarded7','guarded8','guarded9','guarded10','guarded11']
    used=sum(j[-1] for j in jobs if j[2] in ('RUNNING','CONFIGURING','COMPLETING'))
    # Reserve capacity for already queued GalBot tasks. Do not alter any unrelated jobs.
    reserved=sum(j[-1] for j in jobs if j[1].startswith('ct-check-') and j[2]=='PENDING')
    free=max(0,8-used-reserved)
    wait=(S.parent/'phase/short-fit.id').exists() and not (S.parent/'phase/short.json').exists() and 'short-fit-failed' not in read(S/'issues.json')
    results={}
    for stage in stages:
        f=S/(stage+'.json')
        if stage not in ('fit','hfit') and not f.exists():continue
        n={'fit':4,'hfit':2}[stage] if stage in ('fit','hfit') else len(read(f))
        have=done(stage)
        results[stage]=list(have.values())
        if stage.startswith('guarded') and any(r['premature'] for r in have.values()):
            alert(stage+'-early','Camera enabled pickup before stable opening. Inspect '+stage+' before promotion.')
        if active(jobs,stage):wait=True;continue
        missing=sorted(set(range(n))-set(have))
        if not missing:continue
        retry=bool(ids(stage))
        if retry:
            if len(ids(stage))>=2:
                alert(stage+'-quarantine',f'{stage} failed twice at indices {missing}. Continuing with the other jobs.')
                continue
            alert(stage+'-retry',f'{stage} did not finish at indices {missing}. One retry only.')
        wait=True
        if free>0 and submit(stage,missing,free,retry):free=0
    issues=list(read(S/'issues.json').values()) if (S/'issues.json').exists() else []
    live=[j for j in jobs if j[1].startswith('ct-check-')]
    status='Monitoring' if wait else 'Review results'
    data=dict(time=stamp(),status=status,jobs=live,results=results,issues=issues)
    if issues:atomic(O/'GalBot-alerts.txt','\n'.join(issues)+'\n')
    atomic(S/'status.json',json.dumps(data,indent=2))
    print(stamp(),status,[(k,len(v)) for k,v in results.items()],len(live),flush=True)
    return wait
if __name__=='__main__':
    lock=open(S/'watch.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    errors=0
    while not stopped():
        try:
            if not tick():break
            errors=0
        except Exception as e:
            traceback.print_exc();errors+=1
            alert('watch-'+type(e).__name__,'Supervisor error · '+str(e)[:180])
            if errors>=3:break
        time.sleep(15)
