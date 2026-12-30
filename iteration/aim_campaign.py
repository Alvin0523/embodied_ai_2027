"""Matched comparisons plus new starts. Separate assisted and autonomous evidence."""
from finish_progress import *
from grip_validation import folder
import numpy as np

def placed(v):
    s=v['scores'].get('3_part_in_box_stable')
    t=v.get('release_tick')
    return s is not None and t is not None and not v.get('grip_lost',v.get('lost',False)) and s>=t/50
def quality(r):
    g=r.get('carry_tick')
    q=bool(g is not None and lift(r) and not r.get('grip_lost'))
    firm=False
    if r.get('first_close') is not None and lift(r):
        f=folder(r)
        with np.load(f/'robot.npz') as z,np.load(f/'trace.npz') as w:
            cmd=w['cmd'];p=w['pose'][:,1,2];t=r['first_close']//4;v=z['g'][:,1]
            ok=(v>1.1)&(v<1.665)&(cmd[::4,15]<0)&(p>p[t]+.035)
            firm=bool(len(ok)>=6 and np.convolve(ok.astype(int),np.ones(6),mode='valid').max()>=6)
    return np.array([int('4a_sponge_picked_up' in r['scores'] and placed(r)),int(placed(r)),int(q and r['release_tick'] is not None),int(q),int(firm),-int(r.get('grip_lost',False))])
def stage(n):return f'guardedC{n:02d}'
def summarize(allrows,modes):
    return {k:np.sum([quality(v) for v in allrows if v['aim']==k],axis=0).tolist() for k in modes}
def report(n):
    values=[v for s in range(14,n+1) for v in done(stage(s)).values()]
    modes=sorted(set(v['aim'] for v in values))
    results=summarize(values,modes)
    atomic(O/'GalBot-wrist-results.json',json.dumps(dict(updated=stamp(),metrics=['sponge and box','release and box','release while holding','carry without detected loss','sustained grasp proxy','negative detected losses'],models=results,counts={m:sum(x['aim']==m for x in values) for m in modes}),indent=2))
    print(stamp(),'outcomes',results,flush=True)
    return results
def main():
    while pending() and not (F/'a2.id').exists():
        if (F/'C13-ready').exists() and not ids('guardedC13'):raise ValueError('Missing C13')
        if any(v['premature'] for v in done('guardedC13').values()):return
        time.sleep(6)
    if not pending():return
    lock=open(R/'follow.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while pending() and capacity()<8:time.sleep(4)
    if not pending():return
    assisted=[read(p) for p in sorted((F/'assisted').glob('a2-*/summary.json'))]
    if len(assisted)<8:alert('a2short','Missing assisted probes. Inspect the assist2 logs.')
    def rank_pair(p):
        a=[r for r in assisted if r['pair']==p and r['plausible_start']]
        return (sum(placed(r) and '4a_sponge_picked_up' in r['scores'] for r in a),
                sum(placed(r) for r in a),-sum(r['early'] for r in a),sum(r['release_tick'] is not None for r in a))
    pair=max([1,3],key=rank_pair)
    def safe():
        data=[r for r in assisted if r['pair']==pair]
        return not any(v['early'] for v in data) and any(placed(v) and v['plausible_start'] for v in data)
    enable=safe()
    print(stamp(),'assisted',len(assisted),[rank_pair(p) for p in [1,3]],pair,enable,flush=True)
    modes=['veto','intent','relative','combine']
    finalists=[]
    for n in range(14,22):
        if not pending():return
        if n<=16:
            seeds={14:[3329,2963],15:[2447,2539],16:[3989,4093]}[n]
            tests=[(m,i) for m in modes for i in seeds]
        elif n==17:
            # Independent repeats for candidates. Do not promote an uninformative tie.
            stats=report(16)
            finalists=sorted(modes,key=lambda x:stats[x],reverse=True)[:2]
            if not any(any(v[:5]) for v in stats.values()):
                finalists=['veto','intent']
            tests=[(m,i) for m in finalists for i in [3329,2963,4517,4561]]
        else:
            if not finalists:raise RuntimeError('Missing finalists')
            starts={18:[4621,4679,4723,4813],19:[4871,4933,5003,5011],20:[5077,5119,5167,5209],21:[5273,5323,5381,5441]}[n]
            tests=[(m,i) for m in finalists for i in starts]
        specs=[dict(rows([('fusion2',seed)],1840)[0],aim=mode,carry_pair=2,event_study=True,min_mean=.76,drop_guard=True,finish_pair=pair,use_descent=True,enable_next=enable) for mode,seed in tests]
        if not dispatch(n,specs):return
        a=list(done(stage(n)).values())
        stats=report(n)
        if any(placed(r) for r in a):
            alert(stage(n)+'-box','Stable placement after release in '+stage(n)+'. Check video and next grip.')
            if not any(r.get('early') for r in assisted if r['pair']==pair):enable=True
    status('Wrist comparison finished. Inspect release, sponge and failure videos.')
    atomic(R/'FINISHED',stamp())
if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc()
        status('Wrist comparison needs inspection')
        alert('wrist-campaign','Review out/finish/logs/campaign.log')
