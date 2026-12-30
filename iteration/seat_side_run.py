"""One A14 array and report, using the remaining account capacity."""
from wipe_next import D,alive,queue,shell,note,fcntl,atomic,O,stamp,read,time,alert
from seat_side import CASES,SIDE,measure,source,np
def reserve():
    SIDE.mkdir(exist_ok=True,parents=True)
    receipt=SIDE/'job.id'
    with open(D/'match-submit.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if receipt.exists():return receipt.read_text().strip()
        jobs=[j for j in queue() if 'JobHeldUser' not in j[4]]
        master='90382';follower='90402'
        groups={a:[j for j in jobs if j[0].split('_')[0]==a] for a in (master,follower)}
        assert all(j[-1]==1 for j in jobs)
        assert len(groups[follower])==6 and all(j[2]=='PENDING' and 'Dependency' in j[4] for j in groups[follower])
        for key in [master,follower]:
            data=[s for s in shell('scontrol','show','job','-o',key).splitlines() if 'JobState=PENDING' in s]
            assert data and all('ArrayTaskThrottle=4' in s.split() and 'ArrayJobId='+key in s.split() for s in data)
            if key==follower:
                assert all('afterok:'+master+'_*(unfulfilled)' in s.split('Dependency=')[1].split()[0].split(',') and '?' not in s.split('Dependency=')[1].split()[0] for s in data)
            assert sum(j[2]!='PENDING' for j in groups[key])<=4
        # Parent and all-success child cannot overlap. Count all unrelated jobs in full.
        cap=min(3,8-4-sum(j[-1] for j in jobs if j[0].split('_')[0] not in groups))
        assert 0<cap<=3
        assert alive() and set(j[0] for j in jobs)==set(j[0] for j in queue() if 'JobHeldUser' not in j[4])
        job=shell('sbatch','--parsable','-p','raus','-c','9','--mem=88G','--time=25','--gres=gpu:1',f'--array=0-3%{cap}','-J','tray-a14-side','-o',str(SIDE/'view-%A-%a.log'),'pilot/seat-side.sh').split(';')[0]
        assert job.isdigit()
        atomic(receipt,job)
        note('a14-side-start',f'A13 completed with two confirmed placements and two misses. Visual review found the part in the re-aimed wrist views on all four. The images still lack an obvious distinction between good and bad placement. A13 had no automatic successor. Job {job} starts A14 on the same four assisted release prefixes. Keep the first inspection. Translate and re-aim the open wrist to add parallax. Choose the largest projected angle between views within joint limits and predicted image margin. Dry checks matched all four A13 first movements and proposed 11.7–13.4 cm of lateral motion. No sponge actions, no autonomous credit. Max {cap} simultaneous GPUs after accounting for both serial arrays and the unrelated pending job. [A14 status]({O}/GalBot-side-views.md)')
        print('A14',job,cap,flush=True)
        return job
def report(job,jobs):
    count=0
    lines=['# Two camera angles after release','',stamp()+f' · Slurm {job} · {sum(j[2]=="RUNNING" for j in jobs)} running · {sum(j[2]=="PENDING" for j in jobs)} pending · [Previous videos](GalBot-inspection-clips.md)','',
        'Each assisted trial repeats the same recorded commands until two seconds after release. Live control aims the open wrist at the tray, then moves it sideways for a second view. The images show the original, first and second views. The baseline and angle are calculated from the observed joint positions and the estimated tray center. The score only labels the replay afterwards.','',
        '| Source | Replay placement | Open | Camera shift | Change in viewing angle | Frames |','|---|---|---|---|---|---|']
    for k in CASES:
        dest=next(SIDE.glob(k+'-*/result.json'),None)
        if dest is None:lines.append('| '+k+' | — | — | — | — | — |');continue
        v=read(dest);count+=1
        with np.load(dest.parent/'views.npz') as a:
            q=a['q'];cm,deg=measure(q[11],q[-1],source(k)[-1])
        line=f"| {k} | {v['actual']} | {v['open']} | {cm:.1f} cm | {deg:.1f}° | [Compare](GalBot-side-{k}.jpg) |"
        lines.append(line)
        note('a14-side-'+k,f"A14 assisted {k} placement {v['actual']}, open {v['open']}. Camera translation {cm:.1f} cm and predicted view change {deg:.1f} degrees. [View comparison]({O}/GalBot-side-{k}.jpg)")
    if count==4:lines.extend(['','Four camera tests finished. Visibility alone does not certify placement.'])
    atomic(O/'GalBot-side-views.md','\n'.join(lines)+'\n')
    return count
if __name__=='__main__':
    job=reserve()
    while alive():
        jobs=[j for j in queue() if j[0].split('_')[0]==job]
        if report(job,jobs)==4:break
        if not jobs:
            time.sleep(12)
            if report(job,[])!=4:alert('side-frame-pilot','Inspect incomplete A14 camera study in out/recheck/seat-side.')
            break
        time.sleep(18)
