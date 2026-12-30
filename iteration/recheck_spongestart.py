"""Advance the new autonomous release into assisted sponge practice. Original seating gate only."""
from wipe_next import *
def run():
    src=next((S/st(50)).glob('4-*/summary.json'));a=read(src)
    assert placed(a) and a['scene_seed']==3190 and a['first_close'] and not a.get('assisted')
    rows=[dict(src=str(src.parent),name='guardedC50-4',seed=3190,servo=v) for v in (False,True)]
    if not (F/'a10.id').exists():
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            prior=(W/'w7.id').read_text().strip()
            jobs=queue();parents=[j for j in jobs if j[0].split('_')[0]==prior]
            assert parents and all(j[1]=='wipe-live-w7' and j[-1]==1 for j in parents)
            assert lanes([j for j in jobs if j not in parents])>=2 and alive()
            atomic(F/'a10.json',json.dumps(rows,indent=2))
            job=shell('sbatch','--parsable','-p','raus','-c','9','--mem=88G','--time=25','--gres=gpu:1','--array=0-1%2','--dependency=afterany:'+prior,'--kill-on-invalid-dep=yes','-J','tray-a10','-o',str(F/'logs'/'a10-%A-%a.log'),'pilot/sponge-next.sh','a10').split(';')[0]
            assert job.isdigit();atomic(F/'a10.id',job)
            note('advance3190',f'Job {job} continues the new autonomous release at 3190 with and without the learned wrist correction, after W7. Release at 21.60 s, stable placement at 22.70 s. Offline original camera check reached confirmation at 23.68 s. Replay through release only, then require fresh live confirmation and load evidence before any wiping. Counts as assisted.')
            print(stamp(),job,flush=True)
    assert read(F/'a10.json')==rows
    while alive():
        out=[read(p) for p in sorted((F/'assisted').glob('a10-*/summary.json'))]
        txt=['# Sponge pickup after the new placement','',stamp()+' · [Autonomous setup on 3190](GalBot-autonomous-C50-4-3190.mp4) · [System](GalBot-final-plan.md)','',
        'The original autonomous run stopped after packing. These trials replay through release and hand control to the camera-based policy. Any subsequent sponge grip is assisted.','',
        '| Wrist correction | Replayed placement valid | Permission tick | Grip tick | Early | Load check |','|---|---|---|---|---|---|']
        for i in [0,1]:
            v=next((q for q in out if q['trial']==i),None)
            vals=[v['plausible_start'],v['permit'],v['next_grip'],v['early'],v['sponge_evidence']] if v else ['Pending','—','—','—','—']
            txt.append('| '+' | '.join(map(str,['On' if i else 'Off',*vals]))+' |')
            if v:note('a10-result-'+str(i),f"A10-{i} assisted after 3190 release. Valid start {v['plausible_start']}, early {v['early']}, grip tick {v['next_grip']}, result {v['sponge_evidence']}.")
        atomic(O/'GalBot-3190.md','\n'.join(txt)+'\n')
        if len(out)==2:return
        if not any(j[1]=='tray-a10' for j in queue()):
            alert('a10-missing','Check the 3190 assisted post-release test before drawing conclusions.');return
        time.sleep(22)
if __name__=='__main__':
    lock=open(W/'a10.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run()
