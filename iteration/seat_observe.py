"""Bounded A13 view tests with account cap, existing stop flags and restart-safe receipt."""
from wipe_next import *
from seat_pilot import CASES,OUT
def draw(state):
    text=['# A13 camera inspection after release','',stamp()+' · '+state+' · [Offline evidence](GalBot-seat-tools.md)','',
    'The recorded prefix ends two seconds after the release command. The base then stays stopped and the fingers stay open. Only the wrist camera is re-aimed using the last visual tray estimate and the public robot joints. Each image shows the original view above the new view. Score events label the replay afterwards. These runs never attempt the sponge and cannot raise the autonomous score.','',
    '| Source | Scene | Source placement | Replay placement | Fingers open | Predicted margin before → after | Images |','|---|---|---|---|---|---|---|']
    n=0
    for k in CASES:
        c,i=k.split('-');p=next((S/st(int(c[1:]))).glob(i+'-*/summary.json'));r=read(p)
        v=next((read(a) for a in OUT.glob(k+'-*/result.json')),None)
        line=[k,str(r['scene_seed']),str(bool(placed(r)))]
        if v:
            n+=1
            line.extend([str(v['actual']),str(v['open']),' → '.join(str(round(min(a))) for a in v['margin']),f'[Before and after](GalBot-inspect-{k}.jpg)'])
            note('camera-a13-'+k,f"A13 assisted camera check {k}. Source placement {bool(placed(r))}, replay placement {v['actual']}, fingers open {v['open']}. {v['reason']}. Inspect [views]({O}/GalBot-inspect-{k}.jpg) before inferring usable visibility. No autonomous progress attributed.")
        else:line.extend(['—']*4)
        text.append('| '+' | '.join(line)+' |')
    text.extend(['','The projected margin uses the more restrictive of two assumed wrist focal lengths for a small region around the remembered tray center. A negative value falls outside the frame. Lens calibration and occlusion still need visual validation.'])
    atomic(O/'GalBot-inspection.md','\n'.join(text)+'\n')
    return n
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    receipt=OUT/'job.id'
    while alive() and not receipt.exists():
        with open(D/'match-submit.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            cap=min(4,lanes(queue()))
            if cap>0 and alive() and not receipt.exists():
                job=shell('sbatch','--parsable','-p','raus','-c','9','--mem=88G','--time=25','--gres=gpu:1',f'--array=0-3%{cap}','-J','tray-a13-view','-o',str(OUT/'view-%A-%a.log'),'pilot/seat-pilot.sh').split(';')[0]
                assert job.isdigit()
                atomic(receipt,job)
                note('camera-a13-start',f"A13 job {job} with up to {cap} GPUs uses two successful and two unsuccessful release prefixes. Compare camera coverage before and after an open-wrist inspection. No sponge attempt. [Monitor]({O}/GalBot-inspection.md)")
                print(stamp(),'submitted',job,cap,flush=True)
                break
        draw('Waiting for capacity under the eight-GPU limit')
        time.sleep(25)
    if not receipt.exists():draw('Submission stopped');return
    job=receipt.read_text().strip()
    while alive():
        entries=[j for j in queue() if j[0].split('_')[0]==job]
        count=draw(f"Slurm {job} · {sum(j[2]=='RUNNING' for j in entries)} running")
        if count==4:draw('Slurm '+job+' completed');return
        if not entries:
            time.sleep(15)
            if draw('Slurm '+job+' finished')!=4:
                alert('camera-a13-incomplete','A13 camera diagnostic incomplete. Review out/recheck/seat-pilot logs.')
            return
        time.sleep(18)
if __name__=='__main__':
    lock=open(D/'a13-view.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    main()
