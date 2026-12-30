"""Confirm a stricter lid-image criterion after reviewing C04 trial 0. Keep earlier logs."""
from carry_follow import *
import numpy as np
def regress():
    n=admitted=early=0
    kept=[]
    for f in S.glob('guarded*/*/lid-motion.npy'):
        if not (f.parent/'summary.json').exists():continue
        r=read(f.parent/'summary.json')
        if r['stage'].startswith('guardedC') and r['stage']>'guardedC04':continue
        n+=1
        if r['transfer'] is None:continue
        g=np.load(f.parent/'guard.npy');h=np.load(f)
        matches=[i for i in np.where((h[:,1]>=10)&(h[:,2]==0))[0] if i>=35 and g[i-35:i+1,1].min()>.69 and g[i-35:i+1,1].mean()>.76 and i*4>=r['transfer']]
        if matches:
            admitted+=1
            early+=int(matches[0]*.08<r['scores'].get('1b_lid_stable_open',float('inf')))
            if (r['stage'],r['k']) in [('guardedL01',1),('guardedL01',4),('guardedL03',5)]:kept.append(r['scene_seed'])
    print('Lid regression',n,admitted,early,kept)
    assert early==0 and len(kept)==3
    atomic(O/'GalBot-lid-recheck.json',json.dumps(dict(n=n,eligible=admitted,early=early,earlier_pickups=kept,mean_min=.76),indent=2))
def campaign():
    while len(done('guardedC04'))!=8:
        if stopped() or (R/'STOP').exists():return
        if not active(queue(),'guardedC04'):raise RuntimeError('C04 incomplete')
        time.sleep(4)
    assert [k for k,r in done('guardedC04').items() if r['premature']]==[0]
    regress()
    # Repeat the known failure alongside earlier lifts before rotating new starts.
    for stage,starts in [('guardedC05',[2447,2539,2963,3329]),('guardedC06',[3761,3889,3989,4093,4211,4337,4421,4493])]:
        if stage=='guardedC05':
            specs=[dict(x,carry_pair=3,min_mean=.76,pickup=w) for w in ('retain1','retain3') for x in rows(
                [('fusion2'+('_w3' if w=='retain3' else ''),v) for v in starts],1520)]
        else:
            a=done('guardedC05')
            winner=max(('retain1','retain3'),key=lambda w:rank([r for r in a.values() if r['pickup']==w]))
            specs=[dict(x,carry_pair=3,min_mean=.76,pickup=winner) for x in rows(
                [('fusion2'+('_w3' if winner=='retain3' else ''),v) for v in starts],1520)]
        while not stopped() and not (R/'STOP').exists():
            have=done(stage)
            if any(r['premature'] for r in have.values()):
                status('Paused after an early pickup signal in '+stage)
                alert(stage+'-lock','Inspect early pickup in '+stage)
                return
            if len(have)==8:
                for r in have.values():audit(r)
                break
            if not ids(stage):
                if capacity()==8 and launch(stage,specs):status('Checking stricter lid detection in '+stage)
            elif not active(queue(),stage):
                if len(ids(stage))==2:raise RuntimeError('Incomplete '+stage)
                submit(stage,sorted(set(range(8))-set(have)),capacity(),retry=True)
            time.sleep(6)
        else:return
    status('Trials complete. Review stable placement and failure evidence.')
    atomic(R/'FINISHED',stamp())
if __name__=='__main__':
    lock=open(R/'follow.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:campaign()
    except Exception:
        traceback.print_exc()
        status('Paused for inspection. See recovery log.')
        alert('carry-recovery','Inspect out/carry/logs/recovery.log')
