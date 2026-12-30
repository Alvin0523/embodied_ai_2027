"""CPU-only comparisons after single-state restoration. No policy, launch, or control imports.
The physical state and expert trajectory are used after prediction for diagnostics only.
"""
from pathlib import Path
from scipy.spatial.transform import Rotation
from generalist_demo_late_targets import fingers,margin,extent,separation,HALF,ORIGIN,h5py
from generalist_demo_late_wire import sha,emit
from generalist_demo_late_report import carry,measures
from generalist_demo_late_audit import span
from generalist_codec_intent import read,index,raw
import numpy as np
import json,sys
ROOT=Path('out/recheck')
OUT=ROOT/'generalist-demo-late-v13'
KEY={'sponge':'spongebody','carry':'spongebody','replacement':'Chamber002_01'}
BODY='articulation/robot/root_pose'
def first(x):
    ids=np.flatnonzero(x)
    return int(ids[0])if len(ids)else None
def last(x):
    ids=np.flatnonzero(x)
    return int(ids[-1])if len(ids)else None
def vec(x):return np.asarray(x,dtype=float).round(5).tolist()
def pct(x):return vec(np.percentile(x,[10,50,90],axis=0))
def xyzname(probe):return 'rigid_object/'+KEY[probe]+'/root_pose'
def local(b,x):return Rotation.from_quat(b[:,3:]).inv().apply(x-b[:,:3])
def crossing(b,x,clock=0):
    # Compare trajectories at matched x instead of wall-clock ticks. No tuning via trial outcomes.
    # X boundaries use the authored half aperture and its midpoint to the chamber center.
    rel=local(b,x); yaw=Rotation.from_quat(b[:,3:]).as_euler('xyz',degrees=True)[:,2]
    results={}
    for level,z in [('outer',.344),('mid',.172),('center',0.)]:
        j=first((x[:,0]<=ORIGIN[0]+z)&(x[:,2]>1.15))
        if j is not None:
            results[level]=dict(tick=j+clock,world=vec(x[j]),base=vec(b[j,:2]),yaw=round(float(yaw[j]),2),body=vec(rel[j]))
    return results

def population():
    events={r['episode']:r for r in read(ROOT/'generalist-render/intent/events.json')['records']}
    rows=[]
    for r in index():
        assert r['split']=='train'
        i=r['episode'];ev=events[i]
        a,q,w,R,b,obj,lid=raw(r)
        # Unambiguous right-hand grasp that includes the first 20mm lift.
        for k,probe in [(1,'sponge'),(2,'replacement')]:
            lift=ev['first_lift'][k]
            group=[e for e in ev['events'] if e['object']==k and e['hand']==1 and not e['ambiguous'] and e['start']<=lift<e['release']]
            if len(group)!=1:continue
            e=group[0];t=e['start'];j=min(e['last']+1,e['release'])
            if j<=t:continue
            v=crossing(b[t:j],obj[t:j,k,:3])
            row=dict(episode=i,split='train',probe=probe,close=t,co_motion_start=e['first'],end=j,**v)
            rows.append(row)
    result={}
    for probe in ['sponge','replacement']:
        selected=[v for v in rows if v['probe']==probe];result[probe]={'eligible':len(selected)}
        for level in ['outer','mid','center']:
            vals=[v[level]for v in selected if level in v]
            result[probe][level]=dict(n=len(vals),**{k:pct([v[k]for v in vals]) for k in ['tick','base','world','body','yaw']})
    emit(OUT/'population.json',dict(quantiles=[10,50,90],units='metres, degrees, 50Hz ticks after first close',summary=result,rows=rows))
    print('train',json.dumps(result,indent=1))
def support(d):
    s=d[xyzname('sponge')]
    x=s[:,:3]-ORIGIN
    R=Rotation.from_quat(s[:,3:]).as_matrix()
    n=len(x)
    W=Rotation.from_quat(d['eef_quat'].reshape(-1,4)).as_matrix().reshape(n,2,3,3)
    c,U,h=fingers(d['joint_pos'],d['eef_pos'],W@np.diag([1.,-1.,-1.]))
    c,U,h=c[:,1]-ORIGIN,U[:,1],h[1]
    sep=separation(x,R,HALF,c,U,h)
    lo,hi=extent(x,R,HALF)
    gap=margin(lo,hi)
    linked=(sep.max(1)<=.006)&(d['gripper_pos'][:,1]>.40)&(d['gripper_pos'][:,1]<1.665)
    entered=(gap[:,:4].min(1)>=-.003)&(gap[:,5]<-.02)&(gap[:,4]>=-.015)
    inside=linked&entered
    onset=first(inside)
    low=first((gap[:,5]<0)&(x[:,0]<.345)&linked)
    def near(j):return None if j is None else dict(tick=j,lower_mm=vec(gap[j,:6]*1000),sep_mm=vec(sep[j]*1000))
    return linked,sep,dict(two_pad_close_first=first(linked),two_pad_close_last=last(linked),
                  under_lip_while_near=near(low),supported_entry=near(onset),any_entry=first(entered),
                  ticks_inside_held=int(inside.sum()),ticks_inside_unheld=int((entered&~linked).sum()))
def analyze(d,ref,probe,teacher=False):
    n=len(d['issued']);x=d[xyzname(probe)][:,:3];b=d[BODY]
    g=d['gripper_pos'][:,1];w=d['eef_pos'][:,1]
    cmd=d['issued'][:,15];closed=cmd<0
    start=first(closed)
    changes=np.flatnonzero(np.diff(closed.astype(int))!=0)+1
    release=None if start is None else first((~closed)&(np.arange(n)>start))
    rot=Rotation.from_quat(d['eef_quat'][:,1])
    off=rot.inv().apply(x-w)
    rest=.765057 if probe=='carry' else x[0,2]
    moving,envelope,sol=carry(d,KEY[probe],rest)
    moving=np.r_[False,moving];env=np.r_[False,envelope]
    lo=first(moving)
    support_record={}
    if probe in ('sponge','carry'):
        near,sep,sides=support(d)
        support_record['pad_proxy']=sides
        if not teacher:
            metrics=measures(d,ref,sponge_rest=rest)
            valid=(d['pair_contact']==1)&near
            support_record.update(raw_pair_ticks=int((d['pair_contact'][1:]==1).sum()),
                supported_pair_ticks=int(valid[1:].sum()),faces=metrics['contact'])
    else:
        near=env
        if not teacher:
            metrics=measures(d,ref)
            support_record.update(placed=metrics['placed'],settled_ticks=metrics['settled_seated']['end_ticks'])
    life=np.arange(len(x))
    def state(j):
        if j is None or not 0<=j<=n:return None
        return dict(tick=j,obj=vec(x[j]),wrist=vec(w[j]),body_object=vec(local(b[j:j+1],x[j:j+1])[0]),
             base=vec(b[j,:2]),jaw=round(float(g[j]),4),wrist_object=vec(off[j]),
             near=bool(near[j]),moving=bool(moving[j]),command=None if j==n else round(float(cmd[j]),4))
    start_ref=lo
    slips={}
    if start_ref is not None:
        drift=np.linalg.norm(off-off[start_ref],axis=1)
        for mm in (15,30,60):
            slips[str(mm)]=first((life>=start_ref)&(drift>mm*.001))
        if release is not None:
            slips['at_release_mm']=round(float(drift[release]*1000),1)
    nearest=int(np.argmin(np.linalg.norm(x-ref,axis=1)))
    first_move=first(np.linalg.norm(b[:,:2]-b[0,:2],axis=1)>.05)
    first_lift=first(x[:,2]-rest>.01)
    result=dict(n=n,close=start,release=release,first_lift=first_lift,first_50mm_base=first_move,changes=changes.tolist(),
          closest_to_goal_mm=round(float(1e3*np.linalg.norm(x[nearest]-ref)),2),closest_tick=nearest,
          max_held_height=sol['max_held_mm'],moving_together=sol['moving_together'],first_moving=lo,last_moving=last(moving),
          held_slip_mm=slips,last_near_before_release=last(near&(life<=(release if release is not None else n))),
          at_release=state(release),after_release=state(None if release is None else release+12),end=state(n),
          crossing=crossing(b,x),snapshots=[state(i)for i in (0,12,24,40,60,80,100,120,160,200,240,300,400) if i<=n],**support_record)
    return result

def recorded(folder,ep,start,steps,spec):
    cap=folder.parents[1]/'input'/f'{ep:03d}-{start}'
    proof=read(cap/'source.json')
    assert (proof['episode'],proof['observation'],proof['split'])==(ep,start,spec['split'])
    assert ep in (1,541,601)
    path=Path(proof['source'])
    with h5py.File(path,'r') as f:
        d=f['data/demo_0'];s=d['states'];o=d['obs'];end=min(start+steps,len(o['joint_pos'])-1)
        z={k:s[k][start-1:end]for k in (BODY,xyzname('sponge'),xyzname('replacement'))}
        z.update({k:o[k][start:end+1]for k in ('eef_pos','eef_quat','joint_pos')})
        z['gripper_pos']=s['articulation/robot/joint_position'][start-1:end][:,[65,69]]
        z['issued']=d['actions'][start:end]
        ref=s['rigid_object/Chamber002/root_pose'][25,:3]
        assert np.array_equal(d['actions'][start-1],o['actions'][start])
    return z,ref,proof
def audit(folder,spec):
    meta=read(folder/'summary.json');start=spec['start'];ep=spec['episode'];probe=spec['probe']
    assert meta['assisted'] and not meta['official'] and meta['readback']['passed'] and meta['issued_equals_prefix']
    assert meta['expert_steps_issued']==0 and meta['post_start_restorations']==0
    assert meta['steps']==spec['steps'] and meta['prefix']==4 and meta['rate']==50
    for k in ('trace.npz','physical.npz','readback.json'):assert sha(folder/k)==meta['hashes'][k]
    d=dict(np.load(folder/'physical.npz',allow_pickle=False));tr=dict(np.load(folder/'trace.npz',allow_pickle=False))
    assert np.array_equal(d['issued'],tr['chunks'][:,:4].reshape(-1,20))
    assert np.array_equal(tr['prior'][1:],d['actions'][4:-1:4])
    assert np.array_equal(tr['q'],d['joint_pos'][:-1:4])
    r,ref,src=recorded(folder,ep,start,spec['steps'],spec)
    for k in (BODY,xyzname(probe),'eef_pos','joint_pos'):
        assert np.max(abs(d[k][0]-r[k][0]))<2.e-4,(k,folder)
    assert np.max(abs(ref-meta['physical']['replacement_target_xyz']))<1.e-5
    life=analyze(d,ref,probe)
    teach=analyze(r,ref,probe,True)
    hkeys={Path(k).name:v for k,v in spec['inputs'].items()}
    return dict(job=folder.parent.name,index=int(folder.name),episode=ep,start=start,split=spec['split'],probe=probe,
       provenance=hkeys,model=spec['variant'],source_hash=meta['hashes']['physical.npz'],
       result=life,teacher=teach,official=False,assisted=True)
def jobset():
    rows=[]
    roots=set(ROOT.glob('night-generalist-handoff-pickup-*'))|set(ROOT.glob('night-generalist-handoff-v13-*'))
    roots.update(ROOT/k for k in ('night-generalist-handoff-v6-forecast','night-generalist-handoff-v4','night-generalist-handoff-v6-2000'))
    for p in sorted(roots):
        if not (p/'job.id').is_file():continue
        job=(p/'job.id').read_text().strip()
        plan=read(p/'plan.json')
        for f in sorted((p/job).glob('*/summary.json')):
            s=plan[int(f.parent.name)]
            if s.get('probe') not in KEY or s['episode']!=541:continue
            if s['start'] not in (1200,1320,4048):continue
            a=audit(f.parent,s);rows.append(a);r=a['result']
            emit(OUT/f"{job}-{f.parent.name}.json",a)
            print(job,a['index'],a['probe'],a['model'],r['close'],r['release'],r['first_moving'],r['last_moving'],
                r['last_near_before_release'],r.get('supported_pair_ticks'),r.get('placed'),flush=True)
    for start in (1200,1320,4048):
        v=[r for r in rows if r['start']==start]
        for k in ('snapshot.hdf5','history.npz','audit.npz'):
            assert len(set(r['provenance'][k] for r in v))<=1,(start,k)
    emit(OUT/'comparison.json',dict(caveat='Single-state assisted observations. 50 Hz ticks start at zero. Contact is a sensor. Grasp is a geometric and co-motion proxy. No official or autonomous credit.',rows=rows))
if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if sys.argv[1:]==['--train']:population()
    elif not sys.argv[1:]:jobset()
    else:raise ValueError('invalid args')
