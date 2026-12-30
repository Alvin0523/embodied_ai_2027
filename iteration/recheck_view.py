"""Replay two verified releases. Compare only the height of the camera-clearing withdrawal."""
from wipe_next import *
def main():
    rows=[]
    for n,k in [(54,10),(53,4)]:
        src=next((S/st(n)).glob(f'{k}-*/summary.json'))
        a=read(src)
        assert placed(a) and a['sponge_permit'] is None and not a.get('assisted') and not a['premature']
        for opt in [False,True]:
            rows.append(dict(src=str(src.parent),name=f'{st(n)}-{k}',seed=a['scene_seed'],servo=False,clear_view=opt))
    if not (F/'a12.id').exists():
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            cap=min(4,lanes(queue()))
            assert alive() and cap>0
            atomic(F/'a12.json',json.dumps(rows,indent=2))
            job=shell('sbatch','--parsable','-p','raus','-c','9','--mem=88G','--time=25','--gres=gpu:1',f'--array=0-3%{cap}','-J','tray-a12','-o',str(F/'logs'/'a12-%A-%a.log'),'pilot/sponge-next.sh','a12').split(';')[0]
            assert job.isdigit()
            atomic(F/'a12.id',job)
            note('a12-views',f'A12 job {job} compares the original post-release controller with added vertical withdrawal on 3478 and 6841. Both had box credit but no sponge approval. Replay only through release. The candidate raises an open wrist in 5 mm increments up to 21 cm above its release command if still waiting. Preserve all live gates. Check for retention and early approvals. [Assisted trials]('+str(O/'GalBot-clear-view.md')+').')
    job=(F/'a12.id').read_text().strip()
    print(stamp(),job,flush=True)
    assert read(F/'a12.json')==rows
    while alive():
        done_rows={v['trial']:v for v in (read(p) for p in (F/'assisted').glob('a12-*/summary.json'))}
        txt=['# Does wrist withdrawal help the seating check?', '',stamp()+f' · Job {job} · [Original release](GalBot-release-C54-10.mp4) · [Autonomous comparison](GalBot-history-continuation.md)','',
             'Assisted replay through the moment of release, then live camera and grip control for about 21 seconds. Check that the part really settled again. A valid start must reproduce the placement. A recovered camera view alone cannot establish a retained grasp.','',
             '| Scene | Extra withdrawal | Valid start | Sponge allowed | Closed | Early | Sponge hold |','|---|---|---|---|---|---|---|']
        for i,m in enumerate(rows):
            v=done_rows.get(i)
            vals=[v['plausible_start'],v['permit'] is not None,v['next_grip'] is not None,v['early'],v['sponge_evidence']] if v else ['Pending']+['—']*4
            txt.append('| '+' | '.join(map(str,[m['seed'],m['clear_view'],*vals]))+' |')
            if v:
                note('a12-feedback-'+str(i),f"Assisted {m['seed']} higher view {m['clear_view']}. Repeated placement valid {v['plausible_start']}. Permission {v['permit']}, close {v['next_grip']}, early {v['early']}, grip {v['sponge_evidence']}.")
                if v['early'] or v['sponge_evidence']=='hold candidate':alert('a12-review-'+str(i),'Review A12 evidence before any deployment.')
        atomic(O/'GalBot-clear-view.md','\n'.join(txt)+'\n')
        if len(done_rows)==4:return
        if not any(j[0].split('_')[0]==job for j in queue()):
            time.sleep(10)
            if len(list((F/'assisted').glob('a12-*/summary.json')))<4:alert('a12-incomplete','Check assisted withdrawal failures.')
            return
        time.sleep(18)
if __name__=='__main__':
    lock=open(D/'a12.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    main()
