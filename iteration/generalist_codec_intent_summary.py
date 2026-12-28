"""Training-only descriptive checks for motion-attributed grasp events."""
from generalist_codec_intent import ROOT,emit,read,NAMES
from collections import Counter
import numpy as np
def stats(x):
    return np.quantile(x,[.1,.5,.9],axis=0).round(4)
def describe(items):
    out={}
    for name in ('pitch','start','delta','local','approach','axis','median_gap','tip','wrist','object_xyz','base','release_tip','goal_xyz','median_grip','lid'):
        out[name]=stats([x[name] for x in items])
    for label,key in [('lag','first'),('span','release')]:
        out[label]=stats([x[key]-x['start'] for x in items])
    out['right']=sum(x['hand']==1 for x in items)
    out['positive_x']=sum(x['delta'][0]>0 for x in items)
    out['pitch_bins']=np.histogram([x['pitch']for x in items],[0,20,45,181])[0]
    out['left_closed']=sum(x['left_closed'] for x in items)
    out['first_goal']=sum(x['goal_tick']>=0 for x in items)
    return out
def run():
    docs=read(ROOT/'events.json')['records']
    result={}
    for k,name in enumerate(NAMES):
        groups=[[x for x in d['events'] if x['object']==k and not x['ambiguous']]for d in docs]
        assert all(len(g)>0 for g in groups)
        picks=[d['events'][d['pick'][k]]for d in docs]
        ends=[d['events'][d['arrival'][k]]for d in docs]
        last=[g[-1]for g in groups]
        floor={'old':1,'sponge':0,'replacement':1}[name]
        summary=dict(first=describe(picks),arrival=describe(ends),last=describe(last),counts=dict(Counter(len(g)for g in groups)),
              multi=sum(len(g)>1 for g in groups),changed_hand=sum(len({v['hand']for v in g})>1 for g in groups),
              handing=sum(any(p['hand']!=q['hand'] and p['release']>=q['start'] and p['release']-q['start']<100 for p,q in zip(g,g[1:]))for g in groups),
              retry=sum(p!=q for p,q in zip(picks,ends)),
              first_vs_lift=stats([d['first_lift'][k]-z['start'] for z,d in zip(picks,docs)]))
        result[name]=summary
        print(name,'multi, changed, handoff, retry',*[summary[w]for w in ['multi','changed_hand','handing','retry']])
        for label in ['first','last']:
            x=summary[label]
            print(label,'right',x['right'],'pitch',x['pitch_bins'],'right-offset',x['positive_x'],'lid',x['lid'],'pitch°',x['pitch'],'lags',x['lag'],'span',x['span'],'goal',x['first_goal'],'delta_mm',np.round(x['delta'][1]*1000),'grip',x['median_grip'])
    terminal=np.array([d['terminal'] for d in docs])
    result['general']=dict(episodes=len(docs),all_end=int(terminal.all(1).sum()),all_direct=sum(all(d['events'][d['pick'][k]]['goal_tick']>=0 for k in range(3)) for d in docs),
        left_lid_close=sum(d['lid_detail'][0]['closure'][0] for d in docs),
        right_lid_close=sum(d['lid_detail'][0]['closure'][1] for d in docs),
        old_before_sponge_before_replacement=sum(np.all(np.diff(d['first_lift'])>0)for d in docs),
        first3_in_order=sum(np.all(np.diff(d['pick'])>0) for d in docs),
        first_to_arrival=stats([[d['first_arrival'][k]-d['events'][d['pick'][k]]['start']for k in range(3)] for d in docs]),
        discarded_ambiguous=sum(x['ambiguous']for d in docs for x in d['events']))
    print(result['general'])
    emit(ROOT/'events-summary.json',dict(results=result,notes='Per phase P10, median, P90. Pitch is wrist approach tilt in degrees from vertical. Distances in metres use a point 0.21 m along the negative wrist X axis. A motion-attributed carry is defined by measured object motion near the closing hand and compatible fingertip displacement. No simulator contact flags or scores are used.'))
if __name__=='__main__':run()
