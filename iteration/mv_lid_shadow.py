"""Offline shadow comparison. Score only the unchanged trajectory before handoff."""
from holdout_lid import D,BASE,views,atomic,O,cv2,np,json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from confirm_watch import stamp,read
from mv_report import note
def files(ns):
    return [p for n in ns for p in sorted((BASE/f'guardedC{n:02}').glob('*/summary.json'))]
def fit():
    samples=[]
    for p in files(range(14,21)):
        r=read(p)
        if r['transfer'] is None or '1b_lid_stable_open' not in r['scores']:continue
        start=int(np.ceil(r['scores']['1b_lid_stable_open']*12.5))
        end=min(start+90,(r['permit'] or r['steps'])//4)
        if end<=start:continue
        h=np.load(p.parent/'lid-motion.npy')
        v=views(p)
        for i in range(start,min(end,len(v),len(h)),6):
            if h[i,1]>=10 and h[i,2]==0 and h[i-3:i+1,0].max()<.065:
                samples.append((r['scene_seed'],v[i]))
    assert samples
    return samples
def run(p):
    r=read(p)
    row=dict(stage=r['stage'],index=r['k'],seed=r['scene_seed'],current=r['permit'],shadow=r['permit'],historical_early=r['premature'],
             stable=r['scores'].get('1b_lid_stable_open'))
    if r['transfer'] is not None:
        h=np.load(p.parent/'lid-motion.npy')
        old=np.load(p.parent/'additional.npy')
        v=views(p)
        stop=min(len(h),len(v),len(old),(r['permit'] or r['steps'])//4+1)
        ref=np.stack([x for seed,x in samples if seed!=r['scene_seed']])
        if stop>=36:
            sims=np.maximum((v[:stop]@ref.T).max(1),old[:stop,:2].max(1))
            win=np.lib.stride_tricks.sliding_window_view(sims,36)
            delta=np.lib.stride_tricks.sliding_window_view(h[:stop,0],4)[32:].max(1)
            valid=(h[35:stop,1]>=16)&(h[35:stop,2]==0)&(delta<.065)&(np.arange(35,stop)*4>=r['transfer'])
            idx=np.flatnonzero(valid&(win.min(1)>.74)&(win.mean(1)>.81))
            if len(idx):row['shadow']=int(4*(35+idx[0]))
    row['early']=row['shadow'] is not None and (row['stable'] is None or row['shadow']/50<row['stable'])
    return row
if __name__=='__main__':
    cv2.setNumThreads(1)
    samples=fit()
    print(stamp(),len(samples),'templates from C14 to C20',flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(run,files([26,27,28,29])))
    lines=['# Offline check of extra lid views','',stamp()+' · Only recorded frames until the original pickup permission. Each run excludes its own scene seed from the added templates. The active policy is unchanged.','',
           '| Batch | Trials | Lid stable | Original permits | With extra views | Original early | Early with extra views |','|---|---:|---:|---:|---:|---:|---:|']
    for n in [26,27,28,29]:
        rs=[r for r in rows if r['stage']==f'guardedC{n}']
        counts=[len(rs),sum(r['stable'] is not None for r in rs),sum(r['current'] is not None for r in rs),sum(r['shadow'] is not None for r in rs),sum(r['historical_early'] for r in rs),sum(r['early'] for r in rs)]
        lines.append('| C'+str(n)+' | '+' | '.join(map(str,counts))+' |')
    lines+=['','Extra templates use previously settled views from C14 through C20. Original permits are the actual decisions from each historical controller. C26 predates the stricter motion check. An original permit stays available, so the extra views cannot repair an existing early decision. Scores are read only for offline assessment. This comparison cannot establish pickup or placement success.']
    print('\n'.join(lines),flush=True)
    atomic(O/'GalBot-lid-shadow.json',json.dumps(rows,indent=2))
    atomic(O/'GalBot-lid-shadow.md','\n'.join(lines)+'\n')
    note('shadow-'+str(len(rows)),f'Tested additional still views from C14 through C20 on {len(rows)} completed C26–C29 runs offline. Excluded same-seed additions and stopped at the original transition. Added {sum(v["current"] is None and v["shadow"] is not None for v in rows)} permissions with {sum(v["early"] and not v["historical_early"] for v in rows)} new early permissions. The earlier C26 controller had one pre-existing early permission. Kept the running controller unchanged. [Offline table]({O}/GalBot-lid-shadow.md)')
