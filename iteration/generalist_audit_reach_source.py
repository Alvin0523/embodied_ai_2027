"""Independent posthoc geometric reach attribution, initial-state-only comparisons."""
from generalist_audit_fromzero import BASE,D,ROOT as INITIAL,h5py,Rotation,np,read,write,torch,fk
from generalist_codec_open_clear import fingers,GEO,HANDLE,HINGE,distances
ROOT=BASE/'night-generalist-handoff-fromzero-067'
N=1200
def trace(e,folder=None):
    base='articulation/robot/root_pose'
    door='articulation/Chamber001_01/'
    if folder is not None:
        with np.load(folder/'physical.npz')as a:
            def state(k):return a[k][:N]
            def obs(k):return a[k][:N]
            b,o,l,q,w,U=[state(k)for k in (base,door+'root_pose',door+'joint_position','joint_pos','eef_pos','eef_quat')]
    else:
        sp={67:'train',541:'dev'}[e]
        with h5py.File(BASE/f'generalist-{sp}-original/{e}/galbot_success.hdf5')as f:
            d=f['data/demo_0']
            def state(k):return np.concatenate([d['initial_state/'+k][:],d['states/'+k][:N-1]])
            b,o,l=[state(k)for k in (base,door+'root_pose',door+'joint_position')]
            q,w,U=[d['obs/'+k][:N]for k in ('joint_pos','eef_pos','eef_quat')]
    assert abs(o[:,:3]-GEO['origin']).max()<1e-5
    rb=Rotation.from_quat(b[:,3:]).as_matrix()
    vw=Rotation.from_quat(U.reshape(-1,4)).as_matrix().reshape(-1,2,3,3)@np.diag([1.,-1.,-1.])
    mat=fk(torch.from_numpy(q).float())[:,0].numpy()
    wr=mat[:,:,:3,:3];wc=mat[:,:,:3,3]
    ew=np.linalg.norm((rb[:,None]@wc[...,None])[...,0]+b[:,None,:3]-w,axis=-1)
    er=abs(rb[:,None]@wr-vw)
    print('Crosscheck',e,folder,(1000*ew).max(),er.max())
    assert ew.max()<.001 and er.max()<.002
    c,U,h=fingers(q,wc,wr)
    return dict(b=b[:,:3].astype('d'),rb=rb,c=c,U=U,h=h,w=wc,q=q,lid=-l[:,0],fk_mm=float(1000*ew.max()))
def compose(base,arm,br=None,ar=None):
    if br is None:br=slice(None)
    if ar is None:ar=slice(None)
    b=base['b'][br];r=base['rb'][br]
    T=r[:,None,None]
    c=(T@arm['c'][ar,...,None])[...,0]+b[:,None,None,:]-HINGE
    w=(r[:,None]@arm['w'][ar,...,None])[...,0]+b[:,None,:]-HINGE
    U=T@arm['U'][ar]
    return c,U,arm['h'],w
def ref(d):
    lid=d['lid']
    rise=int(np.flatnonzero(lid>.0143)[0])
    contact=int(np.where(lid[:rise]<.0001)[0][-1])
    into=Rotation.from_euler('x',lid[:,None]).as_matrix()
    c,U,h,w=compose(d,d)
    V=into[:,None,None]@U
    C=(into[:,None,None]@c[...,None])[...,0]
    k=distances(C,V,h,[GEO['lid'][str(i)]for i in (22,17)])*1e3
    a,b,g=(int(v)for v in np.unravel_index(np.argmin(np.median(k[rise:rise+5],axis=0)),(2,2,2)))
    first=np.flatnonzero(k[:contact+1,a,b,g]<3)
    print('Contact',a,b,g,contact,rise,first[:5],k[contact-5:contact+3,a,b,g].round(1),(C[contact,a,b]-HANDLE[g])*1e3,V[contact,a,b],h[a,b])
    return dict(hand=a,pad=b,bar=g,contact=contact,onset=rise,first=int(first[0])if len(first)else None)
def main():
    torch.set_num_threads(1)
    for i,e in enumerate((67,541)):
        x=trace(e)
        r=ref(x)
        for f,j in ((INITIAL,'96110'),(ROOT,'96140')):
            d=trace(e,f/j/str(i))
            assert abs(d['lid']).max()<1.e-4
if __name__=='__main__':main()
