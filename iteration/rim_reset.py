"""Bounded from-reset transfer checks. Never use pre-recorded actions as inputs."""
from aim_campaign import *
from shared_slots import available
def prepare(correction=False):
    s="guardedC27" if correction else "guardedC26"
    predecessor="a5" if correction else "a4"
    lock=open(F/'diag.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert pending() and not ids(s)
    assert 'interlock checks passed' in (F/'logs/preflight-rim.log').read_text()
    evidence=[read(p) for p in (F/'assisted').glob('a4-*/summary.json')]
    assert sum(v['plausible_start'] and placed(v) for v in evidence)>=2
    assert not any(v['early'] or v['next_grip'] is not None for v in evidence)
    activeid=(F/(predecessor+'.id')).read_text().strip()
    jobs=queue()
    current=[j for j in jobs if j[0].split('_')[0]==activeid]
    rest=[j for j in jobs if j not in current]
    assert current and all(j[1]=='tray-'+predecessor for j in current)
    assert not any(j[1].startswith(('ct-check-guardedC','tray-','aim-train','carry-fit')) for j in rest)
    cap=available(rest)
    assert cap>0 and activeid.isdigit()
    # Compare the same pickup and base settings on identical scene starts, including a new one.
    template=read(S/'guardedC20.json')[0]
    settings=[dict(template,limit=2080,aim='veto',scene_seed=seed,extra_lid=True,rim_control=True,
             center_drive=cent,upper_drop=False,enable_next=False) for cent in (True,False)
             for seed in (3989,3329,2963,5923)]
    if correction:
        assert len(done('guardedC26'))==8
        assert 'fit 802 49' in (F/'logs/goal-feedback-full.log').read_text()
        assert '.065 144 29 early []' in (F/'logs/lid-margin.log').read_text()
        settings=[dict(settings[4],scene_seed=seed,pickup_correction=enabled)
                  for enabled in (True,False) for seed in (3989,2963,3329,6043)]
    spec(s,settings)
    assert read(S/(s+'.json'))==settings
    (S/s).mkdir(exist_ok=True)
    job=shell('sbatch','--parsable','-p','raus','-c','8','--mem=82G','--time=25','--gres=gpu:1',f'--array=0-7%{cap}','-J','ct-check-'+s,'--dependency=afterany:'+activeid,'-o',str(S/(s+'-%A-%a.log')),'pilot/approach-confirm.sh',s).split(';')[0]
    assert job.isdigit()
    atomic(S/(s+'.id'),job)
    print(stamp(),s,job,'after',activeid,'max concurrent',cap)
if __name__=='__main__':
    import sys
    prepare('--correction' in sys.argv)
