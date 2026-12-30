"""Timing and route dispersion. Train labels only, no runtime or validation access."""
from pathlib import Path
import numpy as np,torch,json,sys
from scipy.spatial.transform import Rotation
from generalist_audit import D,BASE,digest,write,read
from generalist_audit_v2 import digest_file
from generalist_audit_prefix import summary,first
from ground_data import velocity
R=BASE/'generalist-render'
INDEX=R/'bar-v18/index.json'
OUT=D/'human-support-v20.npz'
def collect():
    sys.path.append('ecm2027_sim_track')
    from generalist_codec_recover_check import Overlay,PILOT
    import h5py
    rec=R/'recover-tree-batch';ds=Overlay([PILOT,rec,rec/'retry'])
    index=read(INDEX)
    assert index['split']=='train'and set(ds.available())==set(index['episodes'])and len(ds.available())==802
    data=[]
    for j,row in enumerate(index['records']):
        i=row['episode']
        assert row['split']==ds.rows[i]['split']=='train'
        path,src,meta=ds.source(i,verify=False)
        assert row['source']==meta
        offset=src['offset'];n=src['frames']
        with h5py.File(path)as f:
            d=f['data/demo_0'];act=d['actions'][()]
            assert digest(act[offset:offset+n])==row['action_hash']==ds.rows[i]['action_hash']
            assert act.shape[1]==20 and n>=1200
            on=offset+row['onset'];mid=offset+row['mid']
            assert 0<on<mid
            begin=max(0,on-100)
            ts=np.array([max(1,on-j)for j in (80,40,20,8,4,0)]+[on+8,mid])
            q=d['obs/joint_pos'][begin:mid+9]
            jaws=q[:mid+1-begin,[65,69]]
            w=d['obs/eef_pos'][begin:mid+9][ts-begin]
            r=d['obs/eef_quat'][begin:mid+9][ts-begin]
            lid=-d['states/articulation/Chamber001_01/joint_position'][max(0,begin-1):mid+8,0][ts-max(1,begin)]
            root=d['states/articulation/robot/root_pose'][max(0,begin-1):mid+8][ts-max(1,begin)]
            commands=act[begin:mid+1,14:16]
            assert (abs(commands)==1).all()
            data.append(dict(episode=i,active=row['active']if row['active_valid']else -1,hand_mask=row['active_valid'],onset=on,mid=mid,
                close=(commands<0).any(0),closed_at_rise=(act[on,14:16]<0),mid_closed=(act[mid,14:16]<0),
                peak_jaw=jaws.max(0),at_rise=jaws[on-begin],q=q[ts-begin],w=w,r=r,lid=lid,root=root))
        if j%200==0:print('Verified',j+1,flush=True)
    packed={k:np.stack([r[k]for r in data])for k in data[0]}
    np.savez(OUT,index=digest_file(INDEX),**packed)
def arrive(d):
    from generalist_codec_open import fingers,HANDLE,HINGE
    from generalist_codec_open_clear import distances,GEO
    U=Rotation.from_quat(d['r'].reshape(-1,4)).as_matrix().reshape(-1,2,3,3)@np.diag([1,-1,-1])
    c,m,h=fingers(d['q'].reshape(-1,77),d['w'].reshape(-1,2,3),U)
    into=Rotation.from_euler('x',d['lid'].reshape(-1,1)).as_matrix()
    c=(into[:,None,None]@(c-HINGE)[...,None])[...,0]
    m=into[:,None,None]@m
    whole=distances(c,m,h,[GEO['lid'][k]for k in ('22','17')])
    root=d['root'].reshape(-1,7)
    yaw=Rotation.from_quat(root[:,3:]).as_euler('xyz',degrees=True)[:,2]
    out={}
    for i in (0,1):
        p=c[:,i,1-i]-HANDLE[i];axis=m[:,i,1-i,:,0]
        # Angles on distal pad long axis in lid coordinates. Positive azimuth toward world +X, tilt positive upward.
        az=np.rad2deg(np.arctan2(axis[:,0],axis[:,1]))
        el=np.rad2deg(np.arcsin(axis[:,2].clip(-1,1)))
        tmp=np.column_stack([1000*(root[:,:2]-HINGE[:2]),yaw,1000*p,az,el,1000*whole[:,i,1-i,i]])
        out[i]=tmp.reshape(-1,8,9)
    return out
def main():
    torch.set_num_threads(1)
    if not OUT.exists():collect()
    from generalist_audit_reach import pose
    d=np.load(OUT);m=np.load(D/'opening-modes-train-v18.npz')
    assert np.array_equal(d['episode'],m['episode'])and str(d['index'])==digest_file(INDEX)
    values=arrive(d)
    def stats(a):return np.round(np.percentile(a,[10,50,90],axis=0),2).tolist()
    masks=dict(all=m['mode']>=-1,left=m['mode']==0,right=m['mode']>0,reverse=m['mode']==1,concurrent=m['mode']==2,rise=m['mode']==3)
    report={}
    for name,mask in masks.items():
        i=0 if name=='left'else 1
        group=dict(n=int(mask.sum()),any_close=d['close'][mask].sum(0).tolist(),both_close=int(d['close'][mask].all(1).sum()),
           at_rise_closed=d['closed_at_rise'][mask].sum(0).tolist(),at_mid_closed=d['mid_closed'][mask].sum(0).tolist(),
           both_open=int((~d['close'][mask].any(1)).sum()),
           passive_over_point2_at_rise=(d['at_rise'][mask]>.2).sum(0).tolist(),passive_peak_over_point2=(d['peak_jaw'][mask]>.2).sum(0).tolist(),
           timing=stats(np.column_stack([d['onset'][mask],d['mid'][mask]])))
        if name!='all':group.update(measured=stats(values[i][mask]))
        report[name]=group
        print(name,group['n'],group['any_close'],group['at_rise_closed'],group['at_mid_closed'],group['passive_peak_over_point2'])
        if name=='reverse':print(np.array(group['measured'])[:,5])
    write('human-support-v20.json',dict(groups=report,labels=['root X from hinge mm','root Y from hinge mm','heading CCW deg','pad X from bar mm','pad Y from bar mm','pad Z from bar mm','pad azimuth from forward toward right deg','pad elevation deg','pad SAT gap mm'],ticks=['rise-80','rise-40','rise-20','rise-8','rise-4','rise','rise+8','mid'],notes='Training only. Both commanded grippers from 100 ticks before rise to mid opening. Positive jaw on physical linkage need not be commanded. Orientation relative to lid. Rows p10, p50, p90.'))
if __name__=='__main__':main()
