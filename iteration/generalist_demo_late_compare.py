"""Compare fixed physical traces against the original measurements after a rollout has ended."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from generalist_demo_late_wire import PROJECT,TRACK,ROOT,sha,emit
from generalist_demo_late_report import OUT,analyze
from generalist_demo_late_prepare import SOURCES

def first(condition):
    x=np.flatnonzero(condition)
    return None if not len(x) else int(x[0])
def path(x,w,base,close,target,pair=None):
    onset=first(close)
    release=None if onset is None else first(~close & (np.arange(len(close))>onset))
    gap=np.linalg.norm(x-target,axis=1)
    def item(t):
        if t is None:return None
        return dict(tick=t,object_mm=(x[t]*1000).round(1),wrist_mm=(w[t]*1000).round(1),
            displacement_mm=((x[t]-x[0])*1000).round(1),range_mm=round(float(gap[t]*1000),1),
            base_displacement_mm=((base[t,:2]-base[0,:2])*1000).round(1))
    near=first(x[:,0]<=target[0]+.394)
    cross=first(x[:,0]<=target[0]+.344)
    return dict(first_close=item(None if onset is None else onset+1),
        first_release=item(None if release is None else release+1),
        near_rim=item(near),rim_crossing=item(cross),peak=item(int(np.argmax(x[:,2]))),
        first_pair_contact=item(first(pair==1)) if pair is not None else None,
        closest=item(int(gap.argmin())),end=item(len(gap)-1))
def compare(src):
    row=analyze(src)
    t=row['start'];split=row['split'];ep=row['episode']
    key='spongebody' if row['probe']=='sponge' else 'Chamber002_01'
    object_field='rigid_object/'+key+'/root_pose'
    base_field='articulation/robot/root_pose'
    # Actor and simulator have finished. No expert outputs can enter runtime.
    sys.path.append(str(TRACK/'.venv/lib/python3.12/site-packages'))
    import h5py
    with h5py.File(PROJECT/SOURCES[ep][2],'r') as f:
        src_data=f['data/demo_0'];s=src_data['states'];o=src_data['obs']
        hi=min(t+row['steps'],len(o['joint_pos'])-1)
        x=s[object_field][t-1:hi,:3]
        w=o['eef_pos'][t:hi+1,1]
        b=s[base_field][t-1:hi]
        target=s['rigid_object/Chamber002/root_pose'][25,:3]
        close=o['actions'][t+1:hi+1,15]<0
        expert=path(x,w,b,close,target)
    with np.load(src/'physical.npz',allow_pickle=False) as a:
        assert np.allclose(x[0],a[object_field][0,:3],atol=1e-5)
        assert np.allclose(w[0],a['eef_pos'][0,1],atol=2e-4)
        pred=path(a[object_field][:,:3],a['eef_pos'][:,1],a[base_field],a['issued'][:,15]<0,target,a['pair_contact'])
    return dict(row=row,expert=expert,policy=pred)
def show(d,name,key,f='tick'):
    m=d[name].get(key)
    return '—' if m is None else m[f]
def main(job,study=ROOT.name):
    dest=OUT/job;dest.mkdir(parents=True,exist_ok=True)
    rows=[compare(f.parent) for f in sorted((ROOT.parent/study/job).glob('*/summary.json'))]
    emit(dest/'paths.json',rows)
    text=['# Physical outcomes after a restored start','',
      'Each trial starts from one recorded state. GR00T predicts every subsequent command from live observations. These trials cannot earn end-to-end credit. The reference is read only after the rollout ends. Each tick represents 20 ms.',
      '', '| Case | Episode | Probe | Model | First close, model / expert | First opening, model / expert | Peak rise held | Peak rise overall | Longest carried time |',
      '|---|---|---|---|---|---|---|---|---|']
    for d in rows:
        r=d['row'];probe=r['probe'];actual=r[probe]
        rise=actual['max_held_mm']
        held='—' if rise is None else str(round(rise))+' mm'
        name=r['variant'].replace('-2519','')
        text.append(f"| {r['index']} | {r['split']} {r['episode']} | {probe} | {name} | {show(d,'policy','first_close')} / {show(d,'expert','first_close')} | {show(d,'policy','first_release')} / {show(d,'expert','first_release')} | {held} | {actual['peak_mm']:.0f} mm | {actual['moving_together']['longest_ticks']/50:.2f} s |")
    text+=['','A carried interval requires a closed command, a measured grip in range, elevation, and at least 25 consecutive ticks of wrist-relative co-motion. A dash indicates the corresponding event was absent. The first closing command is counted even when it failed to lift the object.','',
       '| Case | Nearest chamber centre | First release X movement, model / expert | Interior contact time | Settled replacement | Closed lid |',
       '|---|---|---|---|---|---|']
    for d in rows:
        r=d['row'];m=d['policy']
        delta=[]
        for which in ('policy','expert'):
            item=d[which]['first_release']
            delta.append('—' if item is None else str(round(item['displacement_mm'][0]))+' mm')
        ticks=max((r['contact'][k]['sensor']['longest_ticks'] for k in r['contact']),default=None)
        duration='—' if ticks is None else f'{ticks/50:.2f} s'
        text.append(f"| {r['index']} | {m['closest']['range_mm']:.0f} mm | {' / '.join(delta)} | {duration} | {r['placed']} | {r['closed']} |")
    text+=['','The chamber centre is the original part’s settled position before removal. Interior contact time is the longest uninterrupted sensor interval on a single nearest face. X movement is the change from the starting object centre at the first predicted release.']
    (dest/'comparison.md').write_text('\n'.join(text)+'\n')
    print('\n'.join(text))
if __name__=='__main__':main(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else ROOT.name)

