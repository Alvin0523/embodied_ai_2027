"""Independent physical evaluation of offline cohorts against restored experiments. No writes to training inputs."""
from generalist_codec_late import *
from generalist_demo_late_targets import h5py
def stats():
    rows=read(LATE/'index.json')['records'];u={}
    for label in ('first_pick','cross_before','cross'):
        q=[r[label] for r in rows if r[label] and r[label]['hand']==1]
        u[label]=dict(n=len(q))
        for k in ('grip','cmd','offset_mm','gap_mm','velocity_mps','base_velocity_mps'):
            u[label][k]=np.round(np.percentile([v[k] for v in q],[10,50,90],axis=0),4)
    return u
def trial(p):
    z=read(p/'summary.json')
    assert z['assisted'] and not z['official'] and z['readback']['passed'] and z['issued_equals_prefix']
    assert sha(p/'physical.npz')==z['hashes']['physical.npz']
    with np.load(p/'physical.npz') as d:
        return calc({k:d[k]for k in ['issued','eef_quat','eef_pos','joint_pos','rigid_object/spongebody/root_pose','articulation/robot/root_pose','pair_contact']},z['probe']=='carry')
def reference():
    f=ROOT.parent.parent/'generalist-dev-original/541/galbot_success.hdf5'
    with h5py.File(f,'r') as h:
        d=h['data/demo_0'];s=slice(1200,2081)
        x={k:d['obs/'+k][s]for k in ['eef_quat','eef_pos','joint_pos']}
        x.update({k:d['states/'+k][1199:2080] for k in ['articulation/robot/root_pose','rigid_object/spongebody/root_pose']})
        x.update(issued=d['actions'][1200:2080],pair_contact=np.full(881,-1,dtype=np.int8))
    return calc(x,False)
def calc(d,loaded):
    w=d['eef_pos'];n=len(w);q=d['joint_pos'];base=d['articulation/robot/root_pose'][:,:3]
    R=Rotation.from_quat(d['eef_quat'].reshape(-1,4)).as_matrix().reshape(n,2,3,3)
    c,P,h=fingers(q,w,R@np.diag([1.,-1.,-1.]))
    b=d['rigid_object/spongebody/root_pose'];Q=Rotation.from_quat(b[:,3:]).as_matrix()
    x=b[:,:3]-ORIGIN;low,high=extent(x,Q,HALF);gap=margin(low,high)
    sep=separation(x,Q,HALF,c[:,1]-ORIGIN,P[:,1],h[1])
    finger=q[:,69]
    cmd=np.r_[d['issued'][0,15],d['issued'][:,15]]
    hold=(sep.max(1)<=.006)&(cmd<0)&(finger>.4)&(finger<1.665)
    off=np.einsum('tji,tj->ti',Q,c[:,1].mean(1)-ORIGIN-x)
    sp=speed(x);vb=speed(base);vw=speed(w[:,1])
    def sample(i):
        if i<0 or i>=n:return None
        return dict(tick=i,cmd=float(cmd[i]),grip=float(finger[i]),gap_mm=(gap[i]*1000).round(2),offset_mm=(off[i]*1000).round(2),
                    separation_mm=(sep[i]*1000).round(2),velocity_mps=sp[i].round(3),
                    base_velocity_mps=vb[i].round(3),wrist_velocity_mps=vw[i].round(3))
    cross=np.flatnonzero((gap[:-1,5]>0)&(gap[1:,5]<=0)&(gap[1:,1]>0))
    edge=int(cross[0]+1) if len(cross) else -1
    up=first(hold&(x[:,2]>x[0,2]+.015),4) if not loaded else 0
    held_wall=(d['pair_contact']==1)&(np.abs(INNER[1]-high[:,0])<.006)&hold&(high[:,2]<PLANES[5]-.025)
    intervals=[]
    for i,j in runs(held_wall):
        y=x[i:j,1:];delta=y[-1]-y[0]
        intervals.append(dict(i=i,j=j,net_mm=(delta*1000).round(3),path_mm=float(np.linalg.norm(np.diff(y,axis=0),axis=-1).sum()*1000)))
    return dict(n=n-1,first_pick=sample(up),cross_before=sample(edge-40),cross=sample(edge),hold=runs(hold),
         first_sensor=first(d['pair_contact']==1),xplus=intervals,wall_path_mm=round(sum(v['path_mm']for v in intervals),2),
         min_gap_to_floor_mm=float(1e3*gap[hold,4].min()) if hold.any() else None,
         post_rim_y_mm=round(1000*(x[min(n-1,edge+16),1]-x[edge,1]),2) if edge>=0 else None)
def main():
    sources={'ref_dev_541':reference()}
    for name,job,starts in [('pickup-v6-forecast',95719,[0,1]),('v6-forecast',95744,[0,2]),('v6-2000',95772,[0])]:
        for i in starts:
            p=ROOT.parent.parent/f'night-generalist-handoff-{name}/{job}/{i}'
            if (p/'summary.json').exists():sources[f'{job}/{i}']=trial(p)
    train=stats()
    for k,u in sources.items():
        print(k,'first pick',u['first_pick']['tick'] if u['first_pick'] else '-', 'contact',u['first_sensor'],'floor',round(u['min_gap_to_floor_mm'],1) if u['min_gap_to_floor_mm'] is not None else None,'x+ path',u['wall_path_mm'])
        for label in ['first_pick','cross_before','cross']:
            r=u[label]
            if r:print(label,r['tick'],'q',round(r['grip'],3),'cmd',round(r['cmd'],3),'off',r['offset_mm'],'y−',r['gap_mm'][2],'v',r['velocity_mps'],'vb',r['base_velocity_mps'])
    print('Training p10 50 90',train['cross']['n'],train['cross']['gap_mm'][:,2],train['cross']['grip'])
    if '--report' in sys.argv:
        dest=LATE/'audit'/('restored-'+str(len(sources))+'.json')
        emit(dest,dict(note='Development and local simulation diagnostics only. Never a training input.',train_distribution=train,other=sources))
if __name__=='__main__':main()

