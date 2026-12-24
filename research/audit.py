"""Run with .train-env/bin/python research/audit.py. Reads only, stdout is JSON."""
import json, os
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
import numpy as np
import pandas as pd
def med(x): return round(float(np.median(x)),4)
def mm(x): return med(x*1e3)
def norm(x): return np.linalg.norm(x,axis=-1)
def wrists(a): return a[:,[0,1,2,7,8,9]].reshape(-1,2,3)
data=Path("pilot/batch1_16")
df=pd.concat([pd.read_parquet(f) for f in sorted((data/"data").rglob("*.parquet"))]).sort_values(['episode_index','frame_index'])
e=df.episode_index.to_numpy()
a=np.stack(df.action).astype(float)
state=np.stack(df['observation.state']).astype(float)
valid=(np.diff(e)==0)&(np.diff(df.frame_index)==1)
out=dict(frames=len(e),episodes=len(set(e)),demo_jump_mm=mm(norm(np.diff(wrists(a),axis=0))[valid]))
for i,side in enumerate(('left','right')):
    q=a[:,7*i+3:7*i+7]
    q=q/norm(q)[:,None]
    out[side+'_antipodal_pairs']=int(((np.sum(q[:-1]*q[1:],axis=1)<-.99)&valid).sum())
    out[side+'_grip_values_counts']=dict(zip(*[list(map(str,x)) for x in np.unique(a[:,14+i],return_counts=True)])) if len(np.unique(a[:,14+i]))<=10 else 'continuous'
run=Path(os.getenv('ECM_AUDIT_RUN','out/benchmark-SfsSDx'))
events=next(run.glob('episodes/*/env_0000/episode_000000/events.jsonl'))
rows=[r for r in map(json.loads,events.open()) if r['type']=='action']
p=np.array([r['values'] for r in rows])
tick=np.array([r['step'] for r in rows])-1
assert np.all(tick==np.arange(len(p)))
idx=tick*30//50
p=p[np.r_[True,np.diff(idx)>0]]
d=norm(np.diff(wrists(p),axis=0))
b=np.arange(1,len(p))%16==0
out.update(ticks=len(rows),targets=len(p),jump_mm=mm(d),within_mm=mm(d[~b]),boundary_mm=mm(d[b]))
for label,x,m in [('demo',a,valid),('policy',p,slice(None))]:
    v=x[:,16:20]
    base=v@np.array([[1,1,1,1],[-1,1,1,-1],[-1,1,-1,1]]).T/4
    if label=='demo':
        counts=[]
        for ep in np.unique(e):
            y=base[e==ep,2][:150]
            counts.append(int(np.count_nonzero(np.diff(np.sign(y[abs(y)>.1])))))
        out['demo_first_5s_reversals_by_episode']=counts
    out[label+'_first_5s_vx_vy_yaw']=base[:150].round(5).tolist()
    out[label+'_first_5s_yaw_reversals_above_0_1']=int((np.diff(np.sign(base[:150,2][abs(base[:150,2])>.1]))!=0).sum())
    dv=np.diff(base,axis=0)[m]
    out[label+'_base_dxy_mps_p50_p95']=np.percentile(norm(dv[:,:2]),[50,95]).tolist()
    out[label+'_base_dyaw_radps_p50_p95']=np.percentile(abs(dv[:,2]),[50,95]).tolist()
    out[label+'_base_speed_mps_p50_p95']=np.percentile(norm(base[:,:2]),[50,95]).tolist()
    out[label+'_base_moving_dxy_mps_p50_p95']=np.percentile(norm(dv[:,:2])[norm(base[1:,:2])[m]>.02],[50,95]).tolist()
    out[label+'_wheels_l2_median']=med(norm(v))
    out[label+'_wheel_step_l2_median']=med(norm(np.diff(v,axis=0))[m])
    out[label+'_wheel_step_l2_p95']=float(np.percentile(norm(np.diff(v,axis=0))[m],95))
    out[label+'_wheel_step_l2_first_5s_median']=med(norm(np.diff(v,axis=0))[:149])
    out[label+'_wheel_step_l2_active_median']=med(norm(np.diff(v,axis=0))[m][norm(v[1:])[m]>.1])
    out[label+'_wheel_active_fraction']=float((norm(v)>.1).mean())
    out[label+'_grip_sign_flips_per_1000_targets']=(1000*np.mean(np.diff(x[:,14:16]>=0,axis=0)[m],axis=0)).tolist()
w=wrists(a)
out['xyz_at_demo_bounds_pct']=float(100*np.mean(np.isclose(wrists(p),w.min(0),atol=1e-5,rtol=0)|np.isclose(wrists(p),w.max(0),atol=1e-5,rtol=0)))
out['score']=json.loads((run/'metrics.json').read_text())['chamber_process']['process_score']
train=json.loads(next(Path('pilot/batch-1798019723').glob('checkpoints/001000/pretrained_model/train_config.json')).read_text())
out['warmup']=[train['scheduler']['num_warmup_steps'],train['steps'],train['policy']['max_steps']]
# Generated from the official USD by iteration/export_kinematics.py.
defaults,chains=json.loads(Path('iteration/kinematics.json').read_text())
def rot(axis,angle):
    x,y,z=axis
    K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    a=angle[:,None,None]
    return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*(K@K)
q=state+np.array(defaults)
for side,chain in enumerate(chains):
    t=np.broadcast_to(np.eye(4),(len(e),4,4)).copy()
    for i,zero,axis,inv in chain:
        r=np.broadcast_to(np.eye(4),t.shape).copy()
        r[:,:3,:3]=rot(axis,q[:,i])
        t=t@zero@r@inv
    # Use the same moving frames for all shifts and never cross an episode boundary.
    xyz=w[:,side]
    ix=np.where(valid&(norm(np.diff(xyz,axis=0))>.004))[0]+1
    ix=ix[(ix>=4)&(ix+30<len(e))]
    ix=ix[e[ix-4]==e[ix+30]]
    out[['left','right'][side]+'_moving_frames']=len(ix)
    out[['left','right'][side]+'_lag_frames_vs_median_mm']={j:mm(norm(t[ix+j,:3,3]-xyz[ix])) for j in [-4,0,2,4,6,8,10,12,14,16,18,20,24,30]}
print(json.dumps(out,indent=2))
