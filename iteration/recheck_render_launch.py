"""Repeat C49 hand comparison twice without selecting on outcomes."""
from wipe_next import *
def run():
    stage=st(52)
    src=read(S/(st(49)+'.json'))
    plan=[src[k+off] for off in [0,8] for repeat in [1,2] for k in range(4)]
    assert len(plan)==16 and all(a['approach']=='aligned' and b['approach']=='intent' and dict(a,approach='intent')==b for a,b in zip(plan[:8],plan[8:]))
    assert safe(done(st(49)).values()) and safe(done(st(51)).values())
    if not ids(stage):
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            prior=ids(st(51))[0]
            jobs=queue()
            parents=[j for j in jobs if j[0].split('_')[0]==prior]
            assert {j[0] for j in parents}=={prior+'_'+str(k) for k in range(4,8)} and all(j[1]=='ct-check-guardedC51' and j[-1]==1 for j in parents)
            assert alive() and lanes([j for j in jobs if j not in parents])>=4
            spec(stage,plan)
            assert read(S/(stage+'.json'))==plan
            (S/stage).mkdir(exist_ok=True)
            job=shell('sbatch','--parsable','-p','raus','-c','14','--mem=110G','--time=28','--gres=gpu:1','--array=4-7%4','--dependency=aftercorr:'+prior,'--kill-on-invalid-dep=yes','-J','ct-check-'+stage,'-o',str(S/(stage+'-%A-%a.log')),'pilot/recheck-render.sh').split(';')[0]
            assert job.isdigit()
            atomic(S/(stage+'.id'),job)
            note('c52-launch',f'C52 job {job}. Scene IDs reproduce the initial robot state but not the camera background. Only one of four C49 hand pairs matched on the floor band. Repeat the aligned and hand-forecast policies twice more per position using the original settings. Use the same four slots after each corresponding C51 worker finishes. All outcomes included. Within a start and background use chronological pairing by repeat index, without selecting successes.')
            print(stamp(),job,flush=True)
    assert read(S/(stage+'.json'))==plan
    return ids(stage)[0]
if __name__=='__main__':run()
