"""Compare only matched valid trials. No scoring information reaches a policy."""
import json,statistics,traceback,subprocess,os,time,fcntl
from pathlib import Path
from confirm_watch import read,atomic,alert,queue,stamp,O
from mv_schedule import D,pending
labels={'wrist':'Existing wrist','direct':'Three cameras','paired':'Future prediction'}
def compare(group,name):
    if name.exists():return
    inputs=[];filters=[]
    font='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    def title(s,pos,sz,color='white',when='1'):
        return f"drawtext=fontfile={font}:text='{s}':fontsize={sz}:fontcolor={color}:x=(w-tw)/2:y={pos}:enable='{when}'"
    for n,(row,directory) in enumerate(group):
        start=row['cut']-24
        for k,cam in enumerate(('first_person','right_hand')):
            p=next(directory.rglob(cam+'_camera_rgb.mp4'))
            inputs+=['-threads','1','-i',str(p)]
            size='400:300' if k==0 else '300:300'
            filters.append(f'[{2*n+k}:v]trim=start_frame={start}:end_frame={row["steps"]-4},settb=1/50,setpts=N/2,fps=25,scale={size},setsar=1[s{n}{k}]')
        current=f'[s{n}0]pad=414:756:7:96:color=0x0d1c2b[v{n}]'
        filters.append(current)
        extra=[title(labels[row['mode']],57,21,'0x75E6CB'),title('Right wrist',410,15,'0xBED3EA')]
        if not row['valid']:extra.append(title('Invalid start or timing',16,18,'0xFFAB7E'))
        elif row['permit'] is None:extra.append(title('Lid gate remained closed',16,18,'0xFDD27D'))
        else:
            until=(row['first_close']-start)/100 if row['first_close'] is not None else 20
            extra.append(title('Right fingers open',16,18,'0xD0DDE8',f'lt(t,{until})'))
            if row['first_close'] is not None:
                extra.append(title('Close requested',16,18,'0xFFDB88',f'gte(t,{until})'))
        filters.append(f'[v{n}][s{n}1]overlay=57:439:shortest=1,'+','.join(extra)+f'[o{n}]')
    caption='Assisted pickup     /     start '+str(group[0][0]['seed'])+'     /     identical recorded approach     /     2x'
    filters.append('[o0][o1][o2]hstack=inputs=3:shortest=1,pad=1242:808:0:0:color=0x0d1c2b,'+title(caption,767,20,'0xFDD27D')+'[out]')
    tmp=name.with_suffix('.work.mp4')
    cmd=['ffmpeg','-nostdin','-loglevel','error','-y',*inputs,'-filter_complex_threads','2','-filter_complex',';'.join(filters),'-map','[out]','-an','-c:v','libx264','-pix_fmt','yuv420p','-threads','3','-preset','veryfast','-crf','18','-movflags','+faststart',str(tmp)]
    subprocess.run(cmd,check=True,timeout=120)
    duration=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(tmp)],text=True))
    assert 10.4<=duration<=11.2,duration
    tmp.replace(name)
def note(tag,body):
    marker=f'<!-- entry multiview-{tag} -->'
    if marker in Path('log.md').read_text():return
    with open('log.md','a') as stream:stream.write(f'\n{marker}\n### {stamp()} · Multiview pickup\n\n{body}\n')
def retained(v,path):
    if not v['hold_candidate']:return False
    import numpy as np
    with np.load(path/'robot.npz') as r,np.load(path/'trace.npz') as z:
        cmd=z['cmd'][:,15].reshape(-1,4)
        start=v['hold_tick']//4-7
        g=r['g'][start:,1]
        height=r['p'][start:,1,2]-r['p'][v['first_close']//4,1,2]
    loaded=(g>.85)&(g<1.665)
    # In a pickup test no release is requested. Exclude later losses.
    return bool((cmd[start:]<0).all() and (height[-8:]>.08).all() and loaded[-8:].all()
        and not ((~loaded[:-2])&(~loaded[1:-1])&(~loaded[2:])).any())

def recovered(v,path):
    """Record a later reacquisition separately from the original unbroken lift."""
    if v['retained'] or not v['valid'] or not v['rise']:return False
    import numpy as np
    with np.load(path/'robot.npz') as r,np.load(path/'trace.npz') as z:
        closed=z['cmd'][:,15]<0
        attempts=np.flatnonzero(closed&~np.r_[False,closed[:-1]])
        if len(attempts)<2 or attempts[-1]<=50*v['scores']['2_part_lifted_1cm']:return False
        s=int(attempts[-1]//4)
        g=r['g'][s:,1]
        dz=r['p'][s:,1,2]-r['p'][s,1,2]
        return bool(len(g)>=8 and closed[attempts[-1]:].all() and (g[-8:]>.85).all()
                    and (g[-8:]<1.665).all() and (dz[-8:]>.08).all())

def update():
    fits=[read(D/'models'/f'{k}.json') for k in range(4)]
    spec=read(D/'conditions.json')
    results={}
    for path in sorted((D/'replay').glob('*/summary.json')):
        row=read(path);i=row['trial']
        assert all(row[k]==v for k,v in spec[i].items()) and row['steps']==row['cut']+1080
        row['retained']=retained(row,path.parent)
        row['recovered']=recovered(row,path.parent)
        results.setdefault(i,(row,path.parent))
    total=len(results);pairs=[];clips=[];groups=[]
    for start in range(0,21,3):
        ids=list(range(start,start+3))
        if not all(i in results for i in ids):continue
        group=[results[i] for i in ids]
        groups.append(group)
        if all(x['valid'] for x,f in group):pairs+=ids
        seed=group[0][0]['seed']
        file=O/f'GalBot-pickup-{seed}.mp4'
        if file.exists():clips.append(file)
        elif not (D/f'clip-error-{seed}').exists():
            try:compare(group,file);clips.append(file)
            except Exception:
                traceback.print_exc();atomic(D/f'clip-error-{seed}',stamp());alert('mv-video-'+str(seed),'Review clip for start '+str(seed))
        text=[f"{labels[r['mode']]} had "+('an invalid start or order' if not r['valid'] else 'a hold through the end by sensor checks' if r['retained'] else 'a later regrasp candidate' if r['recovered'] else 'a short hold only' if r['hold_candidate'] else 'a close without sustained lift' if r['first_close'] is not None else 'no close') for r,p in group]
        note('seed-'+str(seed),f"Assisted start {seed}. "+'. '.join(text)+'. '+(f'[Head and wrist comparison]({file})' if file.exists() else ''))
    records=[dict(v,folder=str(p)) for i,(v,p) in sorted(results.items())]
    active=queue()
    jobs=[v for v in active if v[1] in ('aim-train-mv','tray-mv-replay','ct-check-guardedC28')]
    done=total==21
    early=sum(v['early'] for v in records)
    if early:alert('mv-early','An assisted case admitted pickup early. Reject the case and withhold promotion.')
    summary={};held={};regrasp={}
    lines=['# GalBot pickup · '+stamp(),'',f'Completed {total}/21 assisted tests across {len(groups)} complete triplets. {len(pairs)//3} triplets passed the start and timing checks.','',
        'All three methods use the same recorded approach and lid interlock. Control after the handoff uses live observations. Each trial gets 21.6 seconds of simulated time after the handoff.','',
        '| Matched valid starts only | Starts | Permitted | Requested close | Part rose 1 cm | Hold candidates | Original hold retained | Later regrasp |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for mode,label in labels.items():
        xs=[results[i][0] for i in pairs if results[i][0]['mode']==mode]
        counts=[len(xs),sum(v['permit'] is not None for v in xs),sum(v['first_close'] is not None for v in xs),sum(v['rise'] for v in xs),sum(v['hold_candidate'] for v in xs)]
        summary[mode]=counts;held[mode]=sum(v['retained'] for v in xs)
        regrasp[mode]=sum(v['recovered'] for v in xs)
        lines.append('| '+label+' | '+' | '.join(map(str,counts+[held[mode],regrasp[mode]]))+' |')
    lines+=['','A recorded height event alone can come from bumping the part. The hold proxy also requires an ordered close and eight consecutive observations of a raised, loaded hand. Retention of the original hold requires sustained load without a later release and eight final raised readings. Later regrasp is a separate retrospective check. It requires a new close after the first height event, a raised loaded hand through the last eight readings and a video check before acceptance. The original hold counts remain unchanged.','',
        '| Model | Approach error | Contact error | Whole chunk | False close | Onset recall |','|---|---:|---:|---:|---:|---:|']
    for mode,z in [('direct',fits[:2]),('paired',fits[2:])]:
        mean=lambda k:statistics.mean(r[k] for r in z)
        lines.append(f"| {labels[mode]} | {mean('approach'):.2f} mm | {mean('near'):.2f} mm | {mean('mean16'):.2f} mm | {mean('false_close'):.2%} | {mean('onset_recall'):.2%} |")
    lines+=['','The development table averages two fits per model over the same 49 episodes, separate from 802 training episodes. Approach and contact use the first four predicted frames. Whole chunk uses all 16.','']
    if (O/'GalBot-live-pickup-2963.mp4').exists():lines.append(f'[Full opening and live pickup on start 2963]({O}/GalBot-live-pickup-2963.mp4)\n')
    for f in clips:lines.append(f'[Watch assisted start {f.stem.split("-")[-1]}]({f})\n')
    lines+=['| Start | Model | Valid | Wrist drift at handoff | First close tick | Hold candidate | Retained | Regrasp |','|---|---|---|---:|---:|---|---|---|']
    for v in records:
        lines.append(f"| {v['seed']} | {labels[v['mode']]} | {v['valid']} | {v['drift_mm']:.1f} mm | {v['first_close'] or '—'} | {v['hold_candidate']} | {v['retained']} | {v['recovered']} |")
    atomic(O/'GalBot-multiview.json',json.dumps(dict(updated=stamp(),fits=fits,records=records,matched=summary,retained=held,regrasp=regrasp,early=early),indent=2))
    atomic(O/'GalBot-multiview.md','\n'.join(lines)+'\n')
    if done:
        note('comparison',f"All 21 assisted checks finished. Of {len(pairs)//3} fully matched positions, the wrist controller produced {summary['wrist'][-1]} hold candidates, direct prediction {summary['direct'][-1]} and paired prediction {summary['paired'][-1]}. {early} early permissions across all trials. Original holds retained through the end were {held}. The separate regrasp check found {regrasp}. No automatic promotion. [Matched outcomes]({O}/GalBot-multiview.md)")
    print(stamp(),total,summary,'early',early,flush=True)
    return done or not jobs
if __name__=='__main__':
    lock=open(D/'results.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while pending():
        try:
            if update():break
        except Exception:
            traceback.print_exc();alert('mv-reporter','Inspect out/finish/multiview/logs/report.log')
        time.sleep(25)

