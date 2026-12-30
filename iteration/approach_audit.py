"""Compare issued commands at the same tick indices used in the 49-episode development check."""
from pathlib import Path
from progress_watch import O,atomic
import numpy as np,csv,json
root=Path('out/transfer')
manifest=list(csv.DictReader(open('out/anchor-check/manifest.csv')))
ticks=[]
for r in manifest:
    if r['split']!='dev':continue
    with np.load(Path('out/joint-pilot/frames')/('%03d.npz'%int(r['episode']))) as f:
        t=f['ix'];off=t-int(f['g'])
        m=((np.arange(len(t))%7==0)|(abs(off)<=16))&(t<=350)
        ticks.extend(t[m])
ix=np.array(ticks)[:,None]+np.arange(4)
assert ix.min()>=0 and ix.max()<354
data=[r for r in csv.DictReader(open(O/'demos/opening-commands.csv')) if r['source'].isdigit()]
assert len(data)==802
out=dict(episodes=802,dev=49,dev_prefix_windows=len(ticks),median_first_close=float(np.median([int(x['first_right_close']) for x in data])),early_episodes=sum(int(x['first_right_close'])<350 for x in data),models=[])
for k in range(4):
    dest,=list((root/'results').glob(f'screen-{k}-*'))
    result=json.load(open(dest/'summary.json'))
    assert result['assisted_demo'] is None and result['steps']==1700
    cmd=np.load(dest/'trace.npz')['cmd'];close=cmd[:,15]<0
    stored=json.load(open(root/'models'/str(k)/'ready.json'))
    log=next(dest.rglob('episode_000000/events.jsonl'))
    events=[e['values'] for e in map(json.loads,open(log)) if e.get('type')=='action']
    assert np.array_equal(np.array(events)[:,15]<0,close)
    dev=stored['dev']['initial']
    out['models'].append(dict(id=k,seed=stored['continuation_seed'],extra_grip=stored['focus_grip'],first_close=int(np.flatnonzero(close)[0]),dev_close_fraction=dev['close_rate'],sim_close_fraction_same_ticks=float(close[ix].mean()),commands_closed_first_350=int(close[:350].sum()),close_ticks=result['close_ticks'],scores=result['scores'],limited_ticks=result['limited']))
out['note']='Same distribution of early tick indices, different robot states and resets. Development measures predicted command prefixes. Simulator measures issued commands, with no duplicated trials in the comparison.'
print(json.dumps(out))
atomic(O/'GalBot-approach-check.json',json.dumps(out,indent=2))
