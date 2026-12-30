"""Keep intent trials, including negative evidence, visible after disconnection."""
import time,fcntl,traceback,json
from pathlib import Path
from phase_tracks import job,status,tick
from packing_slots import D,alive,capacity,shell,note
from confirm_watch import stamp,queue,deadline,atomic,O,read
from shared_slots import throttle
R=Path('out/recheck')
KINDS=['goal','close','wipe','install','tip','contact','recenter','seat']
def folder(k):return R/('intent-'+k)
def scale():
    if not alive() or (R/'STOP').exists() or (D/'STOP').exists():return
    with (D/'match-submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        jobs=queue();slots=capacity(jobs)
        if not slots:return
        if any((R/f'intent-{k}.log').exists() and not job(folder(k)) for k in KINDS):return
        for kind,target in [('goal',3),('wipe',2),('contact',2),('close',2),('install',2),('tip',2),('goal',4)]:
            base=folder(kind);j=job(base)
            if not j.isdigit() or (base/'STOP').exists():continue
            group=[r for r in jobs if r[0].startswith(j+'_') and r[1]=='ecm-intent-'+kind]
            waiting=[r for r in group if r[2]=='PENDING' and 'JobHeld' not in r[4]]
            if not waiting or not all(r[-1]==1 for r in group):continue
            n=throttle(j,waiting[0][0])
            if not n or n>=min(target,len(group)):continue
            new=min(len(group),target,n+slots)
            check=queue()
            if {(r[0],r[2]) for r in check}!={(r[0],r[2]) for r in jobs} or capacity(check)<new-n:return
            shell('scontrol','update','JobId='+j,'ArrayTaskThrottle='+str(new))
            note('intent-scale-'+j+'-'+str(new),f'Increased {kind} job {j} concurrency from {n} to {new} after capacity became available.')
            return
def outcome(k,r):
    if k=='contact':
        return f"Replacement grasp on {r['scene']}, valid start {r['valid_prefix']}, measured hold {r['measured_hold']}, lift {r['physics']['new_lift_mm']} mm, duration {r['physics']['longest_lift_s']} s"
    if k in ('goal','tip','recenter'):
        return f"{r['mode']} on {r['scene']}, {r['score']}/13 at {r['steps']} ticks, stable lid {r['stable']} s, permission tick {r['permission']}, verified lift {r['verified_lift']}, early action {r['premature']}, carry tick {r['carry']}, support holds {r['holds']}, recenter steps {r.get('adjustments',0)}"
    if k=='close':
        return f"{r['method']} on {r['scene']}, valid start {r['valid']}, closed at end for {r['physics']['closed_final_s']} s, returned after left motion {r['returned_after_left_motion']}, matched prior control {r.get('matched_original','n/a')}"
    if k=='install':
        p=r.get('physics',{})
        return f"Expert tilt {r.get('expert_tilt')} on {r.get('scene')}, target distance {p.get('target_end_mm')} mm, settled {p.get('settled_after_lift')}"
    if k=='wipe':
        return f"Scene {r.get('scene')}, corrected {r.get('corrected')}, valid {r.get('valid')}, reason stopped {r.get('abort')}, credited {r.get('credited')}, retained {r.get('retained_candidate')}, loss tick {r.get('lost')}"
    return str(r.get('mode',''))+' · see result'
def update():
    jobs=queue()
    lines=['# GalBot demonstration learning', '', stamp()+' · [All earlier trials](GalBot-frontier.md) · [Log](../log.md)','',
           'Results from assisted trials cannot be added to scores from reset. The full local run earned 3/13. The earlier short preview reached 4/13.','',
           '## From demonstrations to commands','',
           'GR00T provides image features. The new heads infer approach, alignment, rise and support from three views, wrists and base history. One fit predicts the next key pose. The control forecasts 36 ticks ahead, capped at the peak. Both use predicted goals and phase probabilities to correct the next wrist command. Neither can authorize a pickup.','',
           '802 train and 49 development episodes. Wrist motion supplies approximate labels. The 1,578 quiet support windows exclude large left-hand travel and replace right reach with a hold. We use the last pose when the heads agree on support. Physical success is assessed in the simulator.','',
           '| Forecast | Seed | Phase accuracy | Support recall | Mean wrist error during alignment and rise |','|---|---|---|---|---|']
    for name in ('event','fixed'):
        for seed in (110,111):
            p=folder('goal')/f'{name}-{seed}.json'
            r=read(p)
            lines.append(f"| {name} | {seed} | {r['accuracy']:.1%} | {r['support']['phase_recall']:.1%} | {r['rise_align_mm']:.2f} mm |")
    lines+=['','The 4-tick errors are close. Use matched physical outcomes to choose. The existing fusion2 controller remains the reference.','',
        'We adapted subtask supervision from [π0.5](https://www.pi.website/download/pi05.pdf) and the separation of key poses and motion from [ChainedDiffuser](https://chained-diffuser.github.io/) and [HYDRA](https://proceedings.mlr.press/v229/belkhale23a.html). These are small local heads trained on cached features.','',
        '## On the cluster','', '| Test | Job | Status | Results received |','|---|---|---|---|']
    results=[]
    for k in KINDS:
        base=folder(k)
        if not base.is_dir():continue
        j=job(base)
        rec=sorted((base/j).glob('*/summary.json')) if j else []
        state=status(base,jobs) if j else 'waiting for capacity' if (R/f'intent-{k}.log').is_file() and time.time()+27*60<deadline else 'offline work'
        if state=='left Slurm queue':state='ended, check result count'
        lines.append(f"| {k} | {j or '—'} | {state} | {len(rec)} |")
        for p in rec:
            r=read(p)
            text=outcome(k,r)
            trial=j+'-'+p.parent.name
            typ='from reset' if k in ('goal','tip','recenter') else 'assisted'
            media=''
            if k in ('close','contact'):
                try:
                    from frontier_stage_video import make
                    media=make('close' if k=='close' else 'replace',p)
                except Exception:traceback.print_exc()
            results.append(f"| {k} ({typ}) | [{trial}]({p.resolve()}) | {text} | {media} |")
            note('intent-result-'+trial,f"{k} {typ} {trial} · {text}. [Result]({p.resolve()}).")
    lines+=['','| Test | Trial | Observation | Video |','|---|---|---|---|']+results
    lines+=['','The replacement camera model used 686 training episodes. On 44 development episodes, median endpoint error was 13.33 mm versus 14.14 mm with pose alone. The independent assisted trial below uses the existing braking correction. It lifted the replacement 149 mm and kept it raised for 14.26 s. Placement and wiping remain separate tests. [Watch the assisted lift](GalBot-replace-93207-0.mp4).']
    from intent_teacher import refresh
    r=refresh()
    tr,dev=r['train'],r['development']
    lines+=['','## Which corrections can teach the policy','',
            'The robot already used a demonstration-based base velocity teacher. We added 51 observations from two robot attempts. Both retrained runs and their two controls dropped the sponge before contact. [Comparison](GalBot-next.md). No human takeover was performed. [DAgger](https://proceedings.mlr.press/v15/ross11a.html) and [HG-DAgger](https://arxiv.org/abs/1810.02890) motivated the separation of automatic and human feedback.','',
            'For a new correction, compare identical incoming commands and measure the physical result after intervention. Save a recovery only when the original failed and the correction worked. Keep the evaluation scenes separate. [Evidence]('+str((R/'intent-teacher/evidence.json').resolve())+').','',
            f"One of the first {tr['pairs']} matched placement pairs turned a miss into a stable, credited placement. Across all pairs, physical stability at two seconds changed from {tr['original_physical']}/{tr['pairs']} to {tr['corrected_physical']}/{tr['pairs']}. Placement points after release remained {tr['corrected_points']}/{tr['pairs']}. [Original and corrected release](GalBot-correction-C37.mp4).",'',
            f"Subsequent completed pairs, physically stable after two seconds. Original {dev['original_physical']}/{dev['pairs']}, correction {dev['corrected_physical']}/{dev['pairs']}. Repeated starts occur in this development set. No automatic model change.",'',
            'The expert tray classifier got 31 of 33 examples correct in each fit. At a 50% threshold on autonomous releases, it passed only 3 of 19 confirmed releases and 5 of 19 without confirmation. We rejected it. [Results]('+str((R/'intent-seat/expert.json').resolve())+').','',
            'The tool-center correction brought mean lifting error to 47.21 mm from 50.37 mm over 49 development episodes. [Test details]('+str((R/'intent-tip/README.md').resolve())+').','',
            'Slurm workers use the shared budget. Local dispatch ends around 17:37 SGT on Dec 28 under the original trial window. This monitor covers jobs through 18:14 SGT.']
    lines+=['','## Recovering a rejected pickup','',
        'On scene 1217, pickup permission lasted 11.04 seconds with the new opener. The baseline never reached permission. Both scored 2/13 in the preview. An offline reconstruction with the saved cameras found 18 predicted close commands and zero passing the wrist veto. [Audit]('+str((R/"intent-goal/93270/1/pick-audit.json").resolve())+').','',
        'Test one brief adjustment while the lid is confirmed, gripper open and base stopped. Require three fresh wrist views that agree on the inside object and predicted approach. Retain the original grasp veto. The first offline intervention was 6.4 mm. Compare the from-reset outcomes on scenes 1217 and 7339 with the corresponding event runs.']
    atomic(O/'GalBot-intent.md','\n'.join(lines)+'\n')
    print(stamp(),len(results),'reports',flush=True)
if __name__=='__main__':
    with (R/'intent-watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while time.time()<deadline+600:
            for fn in [update,scale]:
                try:fn()
                except Exception:traceback.print_exc()
            time.sleep(23)
