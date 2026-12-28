"""CPU opening reconstruction from measured joint states and authored collision proxies."""
from generalist_codec_intent import ROOT,raw,index,read,emit,first,Rotation,Path,np
import h5py,time,hashlib
OUT=ROOT/'opening'
GEO=read(OUT/'authored.json')
HINGE=np.asarray(GEO['hinge'])
HANDS=('left','right')
HANDLE=np.stack([np.array(GEO['lid'][k]).mean(0) for k in ('22','17')])
def zrotation(q):
    v=np.tile(np.eye(4),(len(q),1,1))
    v[:,0,0]=v[:,1,1]=np.cos(q);v[:,0,1]=-np.sin(q);v[:,1,0]=np.sin(q)
    return v
def fingers(q,w,R):
    n=len(q)
    geom={k:np.zeros((n,2,2,3,3))for k in ('R','Rlid')}
    centers=np.zeros((n,2,2,3));size=np.zeros((2,2,3))
    for h,hand in enumerate(HANDS):
        for f,side in enumerate(('l','r')):
            d=GEO[hand+'_gripper_'+side]
            H,G,A,B=np.asarray(d['transforms'])
            T=H@zrotation(q[:,65+h*4+[1,3][f]])@G@A@zrotation(q[:,73+h*2+f])@B
            bounds=np.array(d['pieces'])
            b=bounds[np.argmax(np.ptp(bounds[:,:,0],axis=1))]
            center=b.mean(0);size[h,f]=(b[1]-b[0])/2
            centers[:,h,f]=w[:,h]+(R[:,h]@((T[:,:3,:3]@center)+T[:,:3,3])[...,None])[...,0]
            geom['R'][:,h,f]=R[:,h]@T[:,:3,:3]
    assert (size[:,:,0]>.029).all()
    return centers,geom['R'],size
def record(r):
    i=r['episode'];n=r['frames'];t0=r['offset'];sl=slice(t0,t0+n)
    p=Path('pilot/original1/galbot_success.hdf5')if i==1 else Path(f'out/recheck/generalist-train-original/{i}/galbot_success.hdf5')
    with h5py.File(p,'r')as f:
        d=f['data/demo_0']
        def states(k):return np.concatenate([d['initial_state/'+k][()],d['states/'+k][()]])[sl]
        lid=-states('articulation/Chamber001_01/joint_position')[:,0]
        pillar=states('articulation/Chamber001_01/root_pose')[:,:3]
        assert abs(pillar-GEO['origin']).max()<1.e-5
        mid=first(lid>.62,8)
        onset=int(np.where(lid[:mid]<=np.arcsin(.01/.698))[0][-1]+1)
        t=np.arange(onset-200,mid+41)
        t=t[t>=0]
        assert len(t) and t.max()<n
        a=d['actions'][sl]
        assert hashlib.sha256(a.tobytes()).hexdigest()==r['action_hash']
        body=states('articulation/robot/root_pose')[t]
        q=d['obs/joint_pos'][sl][t];w=d['obs/eef_pos'][sl][t]
        R=Rotation.from_quat(d['obs/eef_quat'][sl][t].reshape(-1,4)).as_matrix().reshape(len(t),2,3,3)
        # Recorded eef pose has X180 relative to the USD wrist. Cross-checked against both public FK chains.
        R=R@np.diag([1.,-1.,-1.])
        q0=d['obs/joint_pos'][t0];b0=states('articulation/robot/root_pose')[0]
    c,U,s=fingers(q,w,R)
    into=Rotation.from_euler('x',lid[t,None]).as_matrix()
    T=c-HINGE
    Cl=np.einsum('tij,thfj->thfi',into,T)
    Rl=into[:,None,None]@U
    Wl=np.einsum('tij,thj->thi',into,w-HINGE)
    Wrot=into[:,None]@R
    yaw=Rotation.from_quat(body[:,3:]).as_euler('xyz')[:,2]
    assert not (a[t[0]:mid,14:16]==0).any()
    return dict(episode=i,t=t,onset=onset,mid=mid,lid=lid[t],q=q[:,65:],q0=q0,body0=b0,body=np.c_[body[:,:3]-HINGE,yaw],
           command=a[t],first_drive=first(lid>.0143,3),finger_global=T,mat_global=U,finger=Cl,rot=Rl,size=s,wrist=Wl,wrot=Wrot,
           speed=np.gradient(lid,axis=0)[t],world_w=w-HINGE,world_R=R)
def main():
    (OUT/'raw').mkdir(exist_ok=True,parents=True)
    start=time.monotonic();listings=[]
    for j,r in enumerate(index()):
        x=record(r);p=OUT/'raw'/f"{r['episode']:03}.npz"
        np.savez(p,**{k:(v.astype('f')if isinstance(v,np.ndarray)and v.dtype==np.float64 else v)for k,v in x.items()})
        listings.append({k:x[k]for k in ('episode','onset','mid','first_drive')})
        if j%40==0:print('Recorded',j,'elapsed',round(time.monotonic()-start,1),flush=True)
    emit(OUT/'index.json',listings)
if __name__=='__main__':main()
