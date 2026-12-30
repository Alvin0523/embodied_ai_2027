"""Scene-disjoint replay evaluation across recorded pre-transition RGB streams only."""
from night_lid_data import D,read
from pathlib import Path
import numpy as np, json, sys
from collections import Counter
BANK={42,3329,2539,2963,2447,4093,4421,3989,4337}
def rows(split):
    panels=read(D/'panel.json')
    for i,spec in enumerate(panels):
        if spec['split']!=split or spec['scene'] in BANK:continue
        with np.load(D/'replay'/f'{i:04d}.npz') as z:
            assert str(z['folder'])==spec['folder']
            v=z['audit']
        prob=np.load(D/'models'/f'prob-{i:04d}.npy')
        assert v.shape==(len(prob),9) and np.isfinite(prob).all() and len(v)*4==spec['frames']
        yield dict(i=i,**spec),v,prob
def window(x,length):
    return np.lib.stride_tricks.sliding_window_view(x,length)
def try_one(row,width,minimum,visual):
    spec,a,y=row
    transfer=spec['transfer']
    ticks=np.arange(len(a))*4
    authorized=ticks>=(transfer if transfer is not None else 10**9)
    stop=lambda r:int(ticks[r][0]) if r.any() else None
    original=stop(authorized&(a[:,8]>0.5))
    extra=np.zeros(len(a),dtype=bool)
    if len(a)>=width:
        supports=window(np.minimum(y[:,0],y[:,1]),width)
        good=(supports.min(1)>minimum)&(window(a[:,4],width).max(1)==0)&(window(np.maximum(a[:,0],a[:,1]),width).min(1)>visual)
        extra[width-1:]=good
        extra&=(a[:,3]>=16)&(a[:,5]>.5)&(a[:,0]>.48)
    new=stop(authorized&extra)
    before=spec['stable']
    early=lambda t:t is not None and (before is None or t/50<before)
    delayed=lambda t:round(t/50-before,4) if t is not None and before is not None else None
    either=min((t for t in [original,new] if t is not None),default=None)
    return {k:spec[k] for k in ('i','folder','scene','stable','permit','transfer','frames')}|dict(
        baseline=original,base_early=early(original),base_delay=delayed(original),
        learned=new,learned_early=early(new),learned_delay=delayed(new),
        merged=either,merged_early=early(either),merged_delay=delayed(either))

def display(entries):
    hold=sum(r['stable']!=None for r in entries)
    d={}
    for prefix,key in [('base','baseline'),('learned','learned'),('merged','merged')]:
        passed=[r for r in entries if r[key]!=None and not r[prefix+'_early']]
        d[prefix]=dict(valid=len(passed),early=sum(r[prefix+'_early'] for r in entries),latency=round(float(np.median([r[prefix+'_delay'] for r in passed])),3) if passed else None)
    d.update(count=len(entries),scenes=len(set(r['scene'] for r in entries)),stable=hold,
             extra=sum(r['merged']!=None and r['baseline']==None and not r['merged_early'] for r in entries),
             faster=sum(r['merged']!=None and r['baseline']!=None and not r['merged_early'] and r['baseline']-r['merged']>=50 for r in entries),
             hard_negative=sum(r['transfer']!=None and r['stable']==None for r in entries))
    return d
def run(split,setting,save=False):
    ent=[try_one(r,*setting) for r in rows(split)]
    stat=display(ent)
    if save:
        p=D/'models'/('gate-'+split+'.json')
        out=dict(summary=stat,setting=setting,excluded=sorted(BANK),entries=ent)
        assert not p.exists() or read(p)==json.loads(json.dumps(out))
        if not p.exists():p.write_text(json.dumps(out,indent=2))
    print(split,setting,stat)
    return ent
if __name__=='__main__':
    rows_cal=list(rows('cal'))
    for n in (20,28,36):
        for v in (.85,.95,.985):
            results=[try_one(r,n,v,.54) for r in rows_cal]
            s=display(results)
            print('cal',n,v,s['merged'],s['extra'],s['faster'],'learned',s['learned'])
    print('calibration baseline',display(results)['base'])
