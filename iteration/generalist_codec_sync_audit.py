"""Independent open-loop timing and base-frame approximation audit on train-only measured episodes."""
from generalist_codec_sync_data import *
def independent(a):
    # Legacy wheel commands project to 3 body velocities. Four simulator substeps
    # sample the changing heading. Vectorize those substeps independently of odometry().
    matrix=np.array([[1,1,1,1],[-1,1,1,-1],[-1,1,-1,1]],dtype='d')*.25
    velocities=a[:,16:20]@matrix.T
    v=np.repeat(velocities/200.,4,axis=0)
    angle=np.r_[0.,np.cumsum(v[:,2])[:-1]]
    xy=(v[:,0]+1j*v[:,1])*np.exp(1j*angle)
    p=np.r_[0j,np.cumsum(xy)[:-1]]
    return np.c_[p[::4].real,p[::4].imag,np.zeros(len(a))],Rotation.from_euler('z',angle[::4,None]).as_matrix()
def stat(v):
    return dict(n=len(v),mm=np.round(np.percentile(v,[50,90,95,99,100])*1000,4))
def main():
    torch.set_num_threads(1)
    rows,measured,vw=groups();entries={int(r['episode']):r for r in rows}
    order=sorted(measured);lengths=(1,4,8,16)
    approx={h:[]for h in lengths};lag=[];steps=[];check=[];start=time.monotonic()
    for j,e in enumerate(order):
        row=entries[e];r=measured[e]
        data=load(TCP/f'{e:03}.pt')
        R,p,w=raw(e,r);n=len(R)
        _,a,q,_=traces(row)
        t=data['ix'].numpy()
        assert data['measured'] and data['split']=='train' and data['action_hash']==row['action_hash']==r['action_hash']
        nominal=np.einsum('nji,nhj->nhi',R,w-p[:,None])
        P,B=independent(a)
        for h in lengths:
            t0=t[t+h<n];nxt=t0+h
            # Difference in wrist pose caused solely by estimating the base motion.
            rel_base=B[t0].transpose(0,2,1)@B[nxt]
            rpos=(B[t0].transpose(0,2,1)@(P[nxt]-P[t0])[...,None])[...,0]
            guess=np.einsum('qji,qhi->qhj',rel_base,nominal[nxt])+rpos[:,None,:]
            truth=(R[t0].transpose(0,2,1)[:,None]@(w[nxt]-p[t0,None])[...,None])[...,0]
            x=data['tcp'][:len(t0),h-1].numpy().reshape(-1,2,3)
            check.append(float(abs(x-truth).max()))
            err=np.linalg.norm(guess-truth,axis=-1)
            unc=np.linalg.norm(nominal[nxt]-truth,axis=-1)
            approx[h].append(np.c_[err.reshape(-1),unc.reshape(-1)])
        # Timing check distinguishes commanded target from the realized next pose.
        # First differences remove static offsets. All FK values use the instantaneous
        # base here because raw IK targets are expressed in that frame.
        pos=a[:,:14].reshape(n,2,7)[:,:,:3].astype('d')
        t0=t[(t>0)&(t+16<n)]
        move=pos[t0]-pos[t0-1]
        shifting=np.linalg.norm(move,axis=-1)>.001
        bylag=[];magnitude=[]
        for k in range(17):
            actual=nominal[t0+k]
            err=np.linalg.norm(pos[t0]-actual,axis=-1)
            bylag.append(err[shifting])
            vel=actual-nominal[t0+k-1]
            magnitude.append(vel[shifting])
        lag.append(np.stack(bylag,axis=1))
        steps.append(np.concatenate([move[shifting][:,None],np.stack(magnitude,axis=1)],axis=1))
        if j%60==0:print('Check',j,round(time.monotonic()-start,1),flush=True)
    assert max(check)<5e-7
    v=np.concatenate(lag)
    d=np.concatenate(steps)
    def cos(t):return (d[:,0]*d[:,t+1]).sum()/(np.linalg.norm(d[:,0])*np.linalg.norm(d[:,t+1]))
    err=[stat(v[:,i])for i in range(17)]
    cosines=[float(cos(i))for i in range(17)]
    timing=dict(n=len(v),max_cosine_lag=int(np.argmax(cosines)),velocity_cosine=cosines,
       min_median_position_lag=int(np.argmin(np.median(v,axis=0))),distance=err)
    print('Lag',timing['max_cosine_lag'],timing['min_median_position_lag'],np.round(cosines,3),'mm',np.median(v,axis=0).round(5)*1000,flush=True)
    summary={}
    for h in lengths:
        x=np.concatenate(approx[h]);moving=x[:,1]>.02
        summary[h]=dict(estimated=stat(x[:,0]),ignored=stat(x[:,1]),moving_estimated=stat(x[moving,0]),moving_ignored=stat(x[moving,1]))
        print('Base',h,summary[h],flush=True)
    emit(TARGET/'audit.json',dict(episodes=len(order),max_tcp_error=max(check),timing=timing,integration=summary,
         note='Integration error compares measured end-effector displacement in the base at query with motion estimated using only four-substep logged planar commands. Public hand motion is held fixed between methods. Moving subset requires >20 mm change from the base alone. Lag diagnostic samples wrist commands changing >1 mm at visual starts, pooling wrist sides. Kinematic IK setpoint delay is not an image timestamp shift. Labels are post-action observations at t+1 through t+16.'))
if __name__=='__main__':main()
