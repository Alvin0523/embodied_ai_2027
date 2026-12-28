"""Matched reset head-to-head readout. Never supplies an actor input."""
from pathlib import Path
import numpy as np, torch
from generalist_audit_reach import pose,proximity,values,training
from generalist_audit_approach import CACHE,live,TL
from generalist_audit_camera import model_rows
from generalist_audit_v2 import npz
from generalist_audit import D,write,read
from ground_data import velocity
N=300
def mm(v):return (np.asarray(v,dtype=float)*1000).round(1).tolist()
def rounded(v):return np.asarray(v,dtype=float).round(3).tolist()
def first(ticks,yes):
    indices=np.flatnonzero(yes)
    return int(ticks[indices[0]]) if len(indices) else None

def trace(row,errors):
    f=Path(row['folder'])
    z=npz(f,'robot')
    a=npz(f,'trace')['cmd'][:N]
    state=live(f)
    t=TL[TL<N]
    b=state['body'][:len(t)]
    assert np.array_equal(z['tick'][:len(t)],t) and len(a)==N
    v=velocity(a)
    speed=np.linalg.norm(v[:,:2],axis=1)
    movement=dict(reset=rounded(b[0]),end=rounded(b[-1]),xy_displacement_mm=mm(b[-1,:2]-b[0,:2]),
        actual_path_mm=mm(np.linalg.norm(np.diff(b[:,:2],axis=0),axis=1).sum()),
        mean_wheel_xy=rounded(speed.mean()),peak_wheel_xy=rounded(speed.max()),peak_wheel_turn=rounded(np.max(np.abs(v[:,2]))))
    snaps=[]
    for tau in (0,80,120,160,200,240,296):
        i=tau//4
        snaps.append(dict(t=tau,displacement_mm=mm(b[i,:2]-b[0,:2]),yaw_deg=rounded(np.rad2deg(b[i,2])),
            wrists_mm=mm(state['points'][i,:2]),jaw=rounded(z['g'][i])))
    e=row['events'].get('1a_lid_lifted_1cm')
    stop=min(N-1,int(round(50*e))) if e is not None else N-1
    pre=t[t<=stop]
    k=len(pre)
    c,U,size=pose(z['q'][:k],z['p'][:k],state['rot'][:k])
    bar,fixed,frame,support=proximity(c,U,size)
    hands=[]
    for h in (0,1):
        dist,delta,line,gap,d=values(c,U,size,bar,h)
        i=int(np.argmin(dist))
        below=(dist<.005)&(line[:,2]<0)&(abs(d)<size[h,1-h,0]+.005)
        close=a[:,14+h]<0
        hit=first(np.arange(N),close)
        jaw=z['g'][:len(t),h]
        wrist=state['points'][:len(t),h,2]
        hands.append(dict(hand=h,pad=1-h,bar=h,nearest_tick=int(pre[i]),dist_mm=mm(dist[i]),delta_mm=mm(delta[i]),
            first_near_tick=first(pre,dist<.005),first_lower_tick=first(pre,below),lower_samples=int(below.sum()),
            line_mm=mm(line[i])if np.isfinite(d[i])else None,gap_mm=mm(gap[i])if np.isfinite(d[i])else None,
            along_mm=mm(d[i])if np.isfinite(d[i])else None,max_depth_mm=mm(size[h,1-h,0]),
            first_close_300=hit,passive_before_close=first(t,(jaw>.2)&(t<(N if hit is None else hit))),
            peak_jaw_rad=rounded(jaw.max()),peak_height_gain_mm=mm(wrist.max()-wrist[0]),
            first_rise_100mm=first(t,wrist>wrist[0]+.1)))
    def summary(distance):
        j=np.unravel_index(np.argmin(distance),distance.shape)
        nearest=distance.reshape(k,-1).min(axis=1)
        return dict(nearest_tick=int(pre[j[0]]),distance_mm=mm(distance[j]),hand=int(j[1]),pad=int(j[2]),
            bar=int(j[-1])if len(j)==4 else None,first_near_tick=first(pre,nearest<.003))
    near={key:summary(val)for key,val in dict(any_bar=bar,fixed=fixed,plate=frame,pillar=support).items()}
    m=errors.get(str(f))
    posture={}
    if m:
        for key,d in m['modes'].items():
            onset=d['first']
            posture[key]=dict(first_outside=onset if onset is not None and onset+12<=stop else None,
                at={tick:v for tick,v in d['at'].items()if int(tick)<=stop})
    return dict(variant=row['variant'],scene=row['scene'],path=str(f),id=f.parts[-3:],motion=movement,
        snapshots=snaps,pad_window_end=stop,events=row['events'],first_lift_s=e,
        left=hands[0],right=hands[1],nearest=near,shape_deviation=posture)

def calibrate():
    from generalist_codec_open import OUT,GEO
    from generalist_codec_open_clear import distances
    cases=[]
    for row in read(OUT/'clearance.json')['rows']:
        e=int(row['episode'])
        h=row['h']
        with np.load(OUT/'raw'/f'{e:03}.npz',allow_pickle=False)as z:
            assert z['episode']==e and h in (0,1)
            t=z['t'];on=int(z['onset'])
            active=(t<=min(N-1,on))&(t%4==0)
            result=dict(episode=e,hand=h,at=on)
            for key,lab,r in [('static','finger_global','mat_global'),('dynamic','finger','rot')]:
                c,U,size=z[lab][active],z[r][active],z['size']
                bar=distances(c,U,size,[GEO['lid'][i]for i in ('22','17')])
                dist,delta,line,gap,d=values(c,U,size,bar,h)
                j=np.argmin(dist)
                lower=(dist<.005)&(line[:,2]<0)&(abs(d)<size[h,1-h,0]+.005)
                result[key]=dict(nearest_mm=mm(dist[j]),center_z_mm=mm(delta[j,2]),undershot=bool(lower.any()),
                    first=first(t[active],lower))
            cases.append(result)
    assert len(cases)==216
    metrics={}
    for group,which in [('all',cases),('on_time',[x for x in cases if x['at']<N]),('left',[x for x in cases if not x['hand']]),('right',[x for x in cases if x['hand']])]:
        for kind in ('static','dynamic'):
            vals=[x[kind]for x in which]
            metrics[group+'_'+kind]=dict(n=len(vals),undershot=sum(x['undershot']for x in vals),
                positive_center_height=sum(x['center_z_mm']>0 for x in vals),
                center_z_mm=rounded(np.percentile([x['center_z_mm']for x in vals],[10,50,90])),
                nearest_mm=rounded(np.percentile([x['nearest_mm']for x in vals],[10,50,90])))
    print('Train check',metrics['all_static'],metrics['on_time_static'])
    write('approach-300-reference.json',dict(rows=cases,summary=metrics))
    return metrics

def main():
    torch.set_num_threads(1)
    ref=training()
    ref['matched']=calibrate()
    with np.load(CACHE)as z:
        onset=z['onset']
        assert len(onset)==216
        ref['onset_by_tick_300']=int((onset<N).sum())
        ref['onset_ticks']=np.percentile(onset,[10,50,90]).tolist()
    geom=read(D/'approach-geometry.json')['all']
    errors={v['path']:v for v in geom['rows']}
    rows=[]
    for row in model_rows():
        if row['steps']<=800 or not any('-v%d-'%i in row['folder']for i in range(5,15)):continue
        rows.append(trace(row,errors))
    rows.sort(key=lambda r:(int(r['id'][0]),r['scene']))
    notes=('Controls 0–299 at 50 Hz. Public wrist and jaw measurements every four ticks, ending at tick 296. '
       'Post-run world geometry uses joint offsets plus measured arm poses. Bar distances stop at the first 1 cm lid event, or the end of this window. '
       'Signed box gaps are approximations, not contact forces. A near undershot requires less than 5 mm separation, pad axis below the bar center and depth overlap within 5 mm. '
       'Moving-lid demonstration distances and static early-rollout distances can differ near lift. '
       'Posture deviation uses the first of four successive samples outside the leave-one-episode-out 95th percentile of 216 successful train opening trajectories after allowing arbitrary planar alignment. '
       'No held-out confirmation seeds, phase logic or assisted prefixes.')
    lines=['# First six seconds of the matched model-only trials','',notes,'',
      f"{ref['onset_by_tick_300']} of 216 training trajectories reached 1 cm by tick 299. Median onset was {ref['onset_ticks'][1]:g} ticks. {ref['0']['n']} used the left arm and {ref['1']['n']} used the right.",'',
      f"Measured with the same sampling and static bar boxes, the underside test detected {ref['matched']['on_time_static']['undershot']} of {ref['onset_by_tick_300']} approaches by tick 299. Only the final 200 pre-lift ticks are available for these training comparisons.",'',
      '| Run | Scene | Model | Path mm | Left pad gap mm | Right gap mm @ tick | Right offset xyz mm | First plausible underside L/R | Shape deviation tick | 1 cm tick |',
      '| --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: |']
    def show(v):return '–' if v is None else str(v)
    for r in rows:
        a,b=r['left'],r['right']
        m=r['motion'];s=r['first_lift_s']; event=None if s is None else round(50*s)
        if event is not None and event>=300:event=f'{event} (later)'
        shape=r['shape_deviation'].get('optimal',{}).get('first_outside')
        lines.append(f"| {r['id'][0]} | {r['scene']} | {r['variant']} | {m['actual_path_mm']} | {a['dist_mm']} | {b['dist_mm']} @ {b['nearest_tick']} | {b['delta_mm']} | {show(a['first_lower_tick'])}/{show(b['first_lower_tick'])} | {show(shape)} | {show(event)} |")
    write('approach-300.json',dict(notes=notes,training=ref,posture_p95=geom['crit'],rows=rows))
    with (D/'approach-300.md').open('w') as w:w.write('\n'.join(lines)+'\n')
    print('\n'.join(lines[4:]))
if __name__=='__main__':main()

