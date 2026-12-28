"""Run two isolated, matched-seed controllers per one GPU Slurm task."""
from confirm_watch import read,done,queue,ids,active,spec,S,O,shell,atomic,stamp,alert
from mv_schedule import pending,D
from slot_chains import lanes
from mv_report import note
from pathlib import Path
import fcntl
def launch(stage,plan,dependency=None,*,max_workers=8):
    lock=open(D/'match-submit.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    assert pending() and not ids(stage) and not done(stage) and len(plan)==16
    assert all(plan[i]['scene_seed']==plan[i+8]['scene_seed'] for i in range(8))
    jobs=queue()
    if dependency:
        assert any(j[0].split('_')[0]==dependency for j in jobs)
        # A lane can have at most one live task across the dependency chain.
        ancestors={dependency}
        parent=dependency
        while (D/(parent+'.parent')).exists():
            parent=(D/(parent+'.parent')).read_text().strip()
            assert parent.isdigit() and parent not in ancestors
            ancestors.add(parent)
        linked=[j for j in jobs if j[0].split('_')[0] in ancestors]
        assert all(j[1].startswith('ct-check-guardedC') and j[-1]==1 and 0<=int(j[0].split('_')[1])<8 for j in linked)
        jobs=[j for j in jobs if j not in linked]
    cap=min(max_workers,lanes(jobs))
    assert 0<cap<=8 and pending()
    if dependency:assert cap==8
    spec(stage,plan)
    assert read(S/(stage+'.json'))==plan
    (S/stage).mkdir(exist_ok=True)
    dep=['--dependency=aftercorr:'+dependency,'--kill-on-invalid-dep=yes'] if dependency else []
    job=shell('sbatch','--parsable','-p','raus','-c','14','--mem=110G','--time=25','--gres=gpu:1',
              f'--array=0-7%{cap}',*dep,'-J','ct-check-'+stage,
              '-o',str(S/(stage+'-%A-%a.log')),'pilot/mv-matched.sh',stage).split(';')[0]
    assert job.isdigit()
    if dependency:atomic(D/(job+'.parent'),dependency)
    atomic(S/(stage+'.id'),job)
    print(stamp(),stage,job,cap,dep,flush=True)
    return job
if __name__=='__main__':
    row=read(S/'guardedC30.json')[0]
    assert row['aim']=='mv-paired' and not row['enable_next']
    starts=[6361,6547,6619,6689,6763,6841,6917,6427]
    plan=[dict(row,approach=m,scene_seed=i) for m in ('fusion2','left2') for i in starts]
    job=launch('guardedC31',plan)
    note('match31',f'The initial supervisor ended its fixed comparison at 13:44. C30 produced 3 stable lids and 0 placements across 8 attempts. Job {job} tests two learned openers on the same eight starting positions with the paired multiview pickup and identical safety interlocks. Left2 adds left-arm supervision. Fusion2 is the current approach. The held decoder job stays untouched.')
