"""Posthoc two-hand physical metrics for independent dev-601 restored experiments only."""
from generalist_codec_late import *
from generalist_demo_late_targets import h5py
from generalist_demo_late_wire import PROJECT
ROOT601=PROJECT/'out/recheck/night-generalist-handoff-v6-dev601'
SOURCE=PROJECT/'out/recheck/generalist-dev-original/601'
def case(d):
    q=d['joint_pos'];f=d['eef_pos'];n=len(q)
    rot=Rotation.from_quat(d['eef_quat'].reshape(-1,4)).as_matrix().reshape(n,2,3,3)@np.diag([1.,-1.,-1.])
    c,P,h=fingers(q,f,rot);c-=ORIGIN
    p=d['rigid_object/spongebody/root_pose'];x=p[:,:3]-ORIGIN;Q=Rotation.from_quat(p[:,3:]).as_matrix()
    cmd=d['actions'][:,14:16]
    assert cmd.shape==(n,2)
    g=q[:,[65,69]];sep=np.stack([separation(x,Q,HALF,c[:,j],P[:,j],h[j]) for j in (0,1)],axis=1)
    prox=(cmd<0)&(g>.4)&(g<1.665)&(sep.max(-1)<=.006)
    together=np.zeros_like(prox)
    for j in [0,1]:
        local=np.einsum('tji,tj->ti',rot[:,j],x+ORIGIN-f[:,j])
        t=np.arange(n-6)
        co=(np.linalg.norm(local[t+6]-local[t],axis=1)<.015)&(np.linalg.norm(x[t+6]-x[t],axis=1)>=.004)
        co&=np.lib.stride_tricks.sliding_window_view(prox[:,j],7).all(1)
        together[:,j]=np.convolve(co.astype(int),np.ones(7,int),mode='full')>0
    low,high=extent(x,Q,HALF);gap=margin(low,high)
    inner=np.stack([low[:,0]-INNER[0],INNER[1]-high[:,0],low[:,1]-INNER[2],INNER[3]-high[:,1],low[:,2]-INNER[4]],axis=1)
    floor=(high[:,2]<PLANES[5]-.025)&(inner.min(1)>=-.015)
    sensor=d.get('pair_contact')
    interior=(gap[:,:4].min(1)>-.003)&(gap[:,5]<-.02)
    m=prox.any(1)
    hi=np.flatnonzero((gap[:-1,5]>0)&(gap[1:,5]<=0)&(gap[1:,1]>0)&m[1:])
    descent=int(hi[0]+1) if len(hi)else -1
    gap_at=int(np.round(gap[descent,2]*1e3)) if descent>=0 else None
    def face(j):
        near=floor&m&(np.abs(inner[:,j])<=.006)
        if sensor is not None:near&=(sensor>0)
        t=np.flatnonzero(near);tangent=np.delete(x,[0,0,1,1,2][j],axis=1)
        speed_mm=np.linalg.norm(np.diff(tangent,axis=0),axis=1)*1e3
        length=speed_mm[near[:-1]&near[1:]].sum()
        return dict(ticks=len(t),longest=int(max([k-i for i,k in runs(near)],default=0)),path_mm=round(float(length),2))
    return dict(sensor_available=sensor is not None,held_entry=first(interior&m,5),descent=descent,near_mm=gap_at,
        open_close=[runs(cmd[:,j]<0) for j in [0,1]],proximity=[runs(prox[:,j])for j in (0,1)],
        moving_together=[runs(together[:,j])for j in (0,1)],both=runs(prox.all(1)),
        max_height_mm=[float(1000*np.max(x[prox[:,j],2]-x[0,2])) if prox[:,j].any()else None for j in (0,1)],
        faces={label:face(j)for j,label in enumerate(FACES)},initial_gap_mm=gap[0]*1000,endpoint_gap_mm=gap[-1]*1000,
        initial_sep_mm=sep[0]*1000,end_sep_mm=sep[-1]*1000,initial_finger_rad=g[0],end_finger_rad=g[-1])
def load_source(t,n):
    with h5py.File(SOURCE/'galbot_success.hdf5','r')as f:
        d=f['data/demo_0'];a={k:d['obs/'+k][t:t+n+1] for k in ['joint_pos','eef_pos','eef_quat','actions']}
        key='rigid_object/spongebody/root_pose';a[key]=d['states/'+key][t-1:t+n]
    return a
def main():
    plan=read(ROOT601/'plan.json');job=(ROOT601/'job.id').read_text().strip() if (ROOT601/'job.id').exists() else None
    totals={}
    for i,r in enumerate(plan):
        assert r['episode']==601 and r['split']=='dev'
        a=load_source(r['start'],r['steps'])
        totals[f'ref-{i}']=case(a)
        src=ROOT601/str(job)/str(i)
        if not (src/'summary.json').exists():continue
        s=read(src/'summary.json')
        assert s['readback']['passed'] and s['issued_equals_prefix'] and s['assisted'] and s['expert_steps_issued']==0
        assert sha(src/'physical.npz')==s['hashes']['physical.npz']
        with np.load(src/'physical.npz') as f:
            d={k:f[k]for k in ('joint_pos','eef_pos','eef_quat','rigid_object/spongebody/root_pose','pair_contact')}
            d['actions']=np.vstack([a['actions'][:1],f['issued']])
        totals[f'{job}-{i}']=case(d)
    for label,r in totals.items():
        print(label,'entry',r['held_entry'],'gap',r['near_mm'],'lift',r['max_height_mm'],'held',r['proximity'],'overlap',r['both'],'face ticks and path mm',[(k,v['ticks'],v['path_mm']) for k,v in r['faces'].items()if v['ticks']])
    if len(totals)==4:emit(LATE/'audit'/f'dev601-{job}.json',totals)
if __name__=='__main__':main()

