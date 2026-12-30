"""One-off transfer from C56 to A13. Verify sequential Slurm arrays cannot overlap."""
from wipe_next import *
from seat_pilot import OUT
def submit():
    target=OUT/'job.id'
    with open(D/'match-submit.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if target.exists():return print('Already reserved',target.read_text())
        assert alive()
        jobs=[j for j in queue() if 'JobHeldUser' not in j[4]]
        parent,child,ours='90382','90402','90373'
        by={key:[j for j in jobs if j[0].split('_')[0]==key] for key in (parent,child,ours)}
        assert len(jobs)==sum(map(len,by.values())) and all(j[-1]==1 for j in jobs)
        assert len(by[child])==6 and all(j[2]=='PENDING' and 'Dependency' in j[4] for j in by[child])
        assert all(j[1]=='ct-check-guardedC56' for j in by[ours])
        for key in [parent,child]:
            data=[s for s in shell('scontrol','show','job','-o',key).splitlines() if 'JobState=PENDING' in s]
            assert data and all('ArrayTaskThrottle=4' in s.split() and 'ArrayJobId='+key in s.split() for s in data)
            if key==child:assert all('Dependency=afterok:'+parent+'_*(unfulfilled)' in s.split() for s in data)
            assert sum(j[2]!='PENDING' for j in by[key])<=4
        assert set(j[0] for j in jobs)==set(j[0] for j in queue() if 'JobHeldUser' not in j[4])
        # At most four from either of the serial arrays. Hand the remaining four
        # lanes to A13 only after every active C56 task has left the scheduler.
        dep=['--dependency=afterany:'+ours,'--kill-on-invalid-dep=yes'] if by[ours] else []
        assert alive() and not target.exists()
        job=shell('sbatch','--parsable','-p','raus','-c','9','--mem=88G','--time=25','--gres=gpu:1','--array=0-3%4',*dep,'-J','tray-a13-view','-o',str(OUT/'view-%A-%a.log'),'pilot/seat-pilot.sh').split(';')[0]
        assert job.isdigit()
        atomic(target,job)
        print(stamp(),job,dep,flush=True)
        note('camera-a13-start',f'A13 camera inspection job {job}, up to four GPUs after C56. Verified the other two throttled four-GPU arrays are mutually exclusive by whole-array afterok dependency. No changes to other jobs. Two placements and two misses replay to +2 seconds, then the robot points the open wrist toward its remembered tray location. No sponge commands. [Live report]({O}/GalBot-inspection.md)')
if __name__=='__main__':submit()
