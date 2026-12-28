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
OUT=D/'mode-starts-v18.npz'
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
            q=d['obs/joint_pos'][:40]
            key='articulation/robot/root_pose'
            root=np.vstack([d['initial_state/'+key][()],d['states/'+key][:1200]])
        onset=offset+row['onset'];stable=offset+row['stable_tick']
        a=act[:1200];v=velocity(a)
        right=first(a[:,9]>a[0,9]+.1);left=first(a[:,2]>a[0,2]+.1)
        reverse=first(v[:,0]<-.1);lateral=first(abs(v[:,1])>.1)
        r=Rotation.from_quat(root[:,3:])
        delta=(root[:,:3]-root[0,:3])@r[0].as_matrix()
        yaw=(r[0].inv()*r).as_euler('xyz')[:,2]
        route=np.column_stack((delta[:,:2],yaw))
        styles=[row['active'] if row['active_valid']else -1,row['style']if row['style_valid']else -1]
        info=dict(episode=i,batch=int(ds.rows[i]['batch']),offset=offset,zero=int(not q[0].any()),zero_kept=int(not q[offset].any()),
            active=styles[0],style=styles[1],onset=onset,stable=stable,
            timing=np.array([right,reverse,lateral,left]),
            arm=act[:320:4,[0,1,2,7,8,9]],route=route[:321:4],reset=root[0],q_initial=q[0],q_kept=q[offset],
            q_post=q[[4,8,12,16,24,32]],drive=v[:320:4],near_contact=route[min(1200,onset)])
        data.append(info)
        if j%150==0:print('Rows',j+1,flush=True)
    packed={k:np.stack([r[k]for r in data])for k in data[0]}
    np.savez(OUT,index=digest_file(INDEX),**packed)
    return packed
def main():
    torch.set_num_threads(1)
    if not OUT.exists():collect()
    d=np.load(OUT);assert str(d['index'])==digest_file(INDEX)
    right,reverse,lateral,left=d['timing'].T
    mode=np.where(right-reverse>25,2,np.where(right-reverse< -25,0,1))
    def table(use):
        labels=np.column_stack([mode[use],d['style'][use]+1])
        counts=np.zeros((3,4),int);np.add.at(counts,tuple(labels.T),1)
        act=np.zeros((3,3),int);np.add.at(act,(mode[use],d['active'][use]+1),1)
        return dict(n=int(use.sum()),timing_by_style=counts.tolist(),timing_by_hand=act.tolist())
    report=dict(criterion='All verified raw training traces. Arm-first (right +100mm before first reverse faster than .1 m/s by >25 ticks), concurrent (within 25), reverse-first. Raw t0 includes any 8 or 9 observations omitted from released LeRobot media. Style columns are unknown, left, right-far, right-near. Hand columns are unknown, left, right. All measurements are training-only labels.',
        zero_before_trim=int(d['zero'].sum()),zero_after_trim=int(d['zero_kept'].sum()),unique_initial_states=int(len(np.unique(d['q_initial'],axis=0))),
        distinct_start_poses=int(len(np.unique(d['reset'].round(5),axis=0))),no_reverse=int((reverse==1200).sum()),no_right_rise=int((right==1200).sum()))
    for label,use in [('all',np.ones(len(mode),bool)),('true_reset',d['offset']==0),('offset',d['offset']>0)]+[(f'batch{i}',d['batch']==i)for i in range(1,5)]:report[label]=table(use)
    print(report)
    write('mode-starts-v18.json',report)
if __name__=='__main__':main()
