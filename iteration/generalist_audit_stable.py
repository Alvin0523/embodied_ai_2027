"""Train-only measured opening times with the local task's geometry and timer.
No actor inputs, simulator launch or score is generated from these data."""
import sys
from pathlib import Path
import numpy as np
sys.path.append('ecm2027_sim_track/.venv/lib/python3.12/site-packages')
import h5py
from generalist_codec_intent import index
from generalist_audit import D,read,write
from generalist_codec_open import OUT
def first(m):return int(np.flatnonzero(m)[0]) if m.any() else None
def measure(r,style):
    i=r['episode'];offset=r['offset'];n=r['frames']
    src=Path('pilot/original1/galbot_success.hdf5')if i==1 else Path(f'out/recheck/generalist-train-original/{i}/galbot_success.hdf5')
    with h5py.File(src,'r')as f:
        d=f['data/demo_0'];name='articulation/Chamber001_01/joint_position'
        theta=np.concatenate((d['initial_state/'+name][:,0],d['states/'+name][:,0]))[offset:offset+n]
        startzero=bool(np.max(abs(d['obs/joint_pos'][offset]))==0)
        first_close=first(d['actions'][offset:offset+n,15]<0)
    # scene04_1.usd Chamber001_Lid001/Lid001_joint lower -90 deg, upper 0
    span=np.float32(np.pi/2)
    norm=np.float32(1)-(theta+span)/span
    angle=np.clip(norm,0,1)*span
    rate=np.abs(np.diff(angle,prepend=np.float32(np.inf)))/np.float32(.02)
    lifted=np.maximum.accumulate(.698*np.sin(angle)>=.01)
    still=lifted&(norm>=.4)&(rate<=.1)
    timer=np.float32(0)
    stable=None
    for tick,k in enumerate(still):
        timer=timer+np.float32(.02) if k else np.float32(0)
        if timer>=1.:
            stable=tick
            break
    a=first(lifted);mid=first(norm>=.4)
    return dict(episode=i,style=style,zero=startzero,first_cm=a,cross_36=mid,stable=stable,
                after_cm=stable-a if stable and a else None,first_right_close=first_close)
def stats(rows):
    out=dict(n=len(rows))
    for key in ('first_cm','cross_36','stable','after_cm','first_right_close'):
        a=np.array([r[key]for r in rows if r[key] is not None])
        out[key]=dict(n=len(a),pct=np.percentile(a,[0,10,50,90,95,99,100]).round(2).tolist(),
            by={str(t):int((a<=t).sum()) for t in [300,400,500,600,700,800,900,1000,1200]})
    return out
def main():
    style={r['episode']:r['style']for r in read(OUT/'styles.json')['cases']}
    rows=[measure(r,style[r['episode']])for r in index()]
    groups=dict(all=rows,zero=[r for r in rows if r['zero']])
    for i,key in enumerate(('left','far','near')):
        groups[key]=[r for r in rows if r['style']==i]
    dist={k:stats(v) for k,v in groups.items()}
    for k,v in dist.items():print(k,v['n'],v['stable'],v['after_cm']['pct'],flush=True)
    write('opening-times.json',dict(reference='Training only, 216 measured demonstrations. Local task angular stability timer, 50 Hz state sample indices after recording offset. Lift uses first crossing. No score, activation, or inference role. Percentiles 0 10 50 90 95 99 100. Angular speed from finite differences and float32 timing, 51 uninterrupted ticks.',groups=dist,rows=rows))
if __name__=='__main__':main()
