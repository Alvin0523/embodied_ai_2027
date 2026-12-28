"""Approximate distal-finger clearance from static collision meshes and measured moving lid."""
from generalist_codec_open import *
from collections import Counter
def distances(c,R,half,boxes):
    # Maximum separation along the 15 separating axes of the two OBBs. Negative means
    # overlapping bounding boxes, not exact mesh interpenetration or measured forces.
    c=c.astype('d');R=R.astype('d')
    Q=R.swapaxes(-1,-2)
    U=np.broadcast_to(np.eye(3),Q.shape)
    x=np.cross(Q[...,None,:],U[...,None,:,:]).reshape(*c.shape[:-1],9,3)
    norms=np.linalg.norm(x,axis=-1,keepdims=True)
    A=np.concatenate((U,Q,x/np.maximum(norms,1.e-8)),axis=-2)
    rad=(np.abs(A@R)*half[None,:,:,None,:]).sum(-1)
    b=np.array(boxes)
    x0=b.mean(1);size=(b[:,1]-b[:,0])/2
    proj=np.abs(A@(c[...,None,:]-x0).swapaxes(-1,-2))
    mid=proj-(rad[...,None]+np.abs(A)@size.T)
    mid[...,6:,:]=np.where(norms>1.e-8,mid[...,6:,:],-np.inf)
    return mid.max(-2)
def q(x):return np.round(np.percentile(np.stack(x),[10,50,90],axis=0),4)
def first_at(t,k):return int(np.argmin(abs(t-k)))
def analyze(x):
    t=x['t'];mid=int(x['mid']);start=int(x['onset']);angle=x['lid'];on=first_at(t,start)
    c=x['finger'];R=x['rot'];half=x['size']
    ids=[22,17,21,23,24,25,16,18,19,20,9,1,13,14]
    box=[GEO['lid'][str(i)]for i in ids]
    # Additional rear-edge proxy omitted as fingers are far from the rear.
    lid=distances(c,R,half,box)
    fixed=distances(x['finger_global'],x['mat_global'],half,[GEO['fixed'][str(i)]for i in (11,19,20,36)])
    keys=lid[...,:2]
    h,f,b=map(int,np.unravel_index(np.argmin(np.median(keys[on:on+5],axis=0)),(2,2,2)))
    bar=keys[:,h,f,b]
    all_lower=keys[:,h,f,b]
    near=np.unravel_index(np.argmin(np.linalg.norm((c[on,:,:,None]-HANDLE)*[.5,1,1],axis=-1)),(2,2,2))
    active=keys[:,h,f,b];peers=keys.copy();peers[:,h,f,b]=np.inf
    peer=peers.min((1,2,3));both=np.minimum(keys[:,0].min((1,2)),keys[:,1].min((1,2)))
    fixed_dist=fixed.min(-1)
    rail=lid[...,10:].min(-1)
    supports=lid[...,2:10].min(-1)
    half_extent=(abs(R)*half[None,:,:,None,:]).sum(-1)
    baraxis=R[:,h,f,:,0]
    eps=1e-5
    y=(HANDLE[b,1]-c[:,h,f,1])/np.maximum(baraxis[:,1],eps)
    padline=c[:,h,f]+baraxis*y[:,None]
    top_at_y=padline[:,2]+np.sum(abs(R[:,h,f,2,1:]-baraxis[:,2:3]/np.maximum(baraxis[:,1:2],eps)*R[:,h,f,1,1:])*half[h,f,1:],1)
    bottom_at_y=2*padline[:,2]-top_at_y
    gap=HANDLE[b,2]-.005-top_at_y
    bottom=bottom_at_y-np.array(GEO['lid']['9'])[1,2]
    s=np.minimum(on+1,len(t)-1)
    before=(t>=start-100)&(t<start);past=before&(t<start-4)
    opening=(t>=start)&(t<=mid);early=opening&(t<start+25)
    middle=opening&(angle>=.20)&(angle<.37)
    late=opening&(angle>=.50)
    active_range=(t>=start-4)&(t<=mid)
    around=(t>=start-12)&(t<=start+4)
    active_frames=np.flatnonzero((active<=.003)&(t<=start+4))
    dt=next((start-int(t[j])for j in active_frames if np.max(active[j:on+1],initial=-.1)<.006),-1)
    first_contact=int(t[active_frames[0]]) if len(active_frames) else -1
    role=np.array([np.median(v,axis=0)for v in [keys[early],keys[middle]if middle.any()else keys[early],keys[late]if late.any()else keys[early]]]).min((2,3))
    median_motion=lambda period:np.median(active[period]) if period.any() else np.nan
    ix=[first_at(t,start+j)for j in [-160,-112,-80,-50,-24,-12,-6,0,12,24]]
    ii=ix[7]
    start_delta=c[ii,h,f]-HANDLE[b]
    z=dict(episode=int(x['episode']),onset=start,mid=mid,rise=mid-start,pre_rise=start-int(x['first_drive']),duration=len(t),h=h,f=f,b=b,
           same_center=bool(tuple(near)==(h,f,b)),role=role,first_contact=first_contact,dt=dt,
           closed_at_onset=(x['command'][on,14:16]<0),closed_during=(x['command'][before|opening,14:16]<0).any(0),
           measured_at_onset=x['q'][on,[0,4]],max_joint=x['q'][before|opening][:,[0,4]].max(0),
           prior_joint=x['q'][before][:,[0,4]].max(0),early_joint=x['q'][early][:,[0,4]].max(0),
           max_joint_all=abs(x['q'][before|opening]).max(0),body=x['body'][ix],origin=x['body0'],delta=start_delta,
           pad=(c[ix,h,f]-HANDLE[b]),pad_both=c[ix]-HANDLE[None,:,None,:],direction=baraxis[ix],
           wrist=x['wrist'][ix,h]-HANDLE[b],wrot=x['wrot'][ix,h],vel=(x['finger_global'][ix[7],h,f]-x['finger_global'][ix[5],h,f])*(50/12),
           grip=x['q'][ix][:,[0,4]],cmd=x['command'][ix,14:16],bar=bar[ix],role_bar=keys[ix].min((2,3)),
           rail=rail[ix,h,f],frame=fixed_dist[ix,h,f],support=supports[ix,h,f],gap=gap[ix],pad_above_plate=bottom[ix],bar_downfinger=y[ix],
           angle=angle[ix],clear_early=min(rail[before,h,f].min(),fixed_dist[before,h,f].min()),
           plate_early=rail[before,h,f].min(),stand_early=supports[before,h,f].min(),frame_early=fixed_dist[before,h,f].min(),
           clearance_all=(min(rail[before].min(),fixed_dist[before].min())),active_early_frac=(active[early]<.004).mean(),
           active_frac=(active[opening]<.004).mean(),other_frac=(peer[opening]<.004).mean(),other_start=peer[ii],other_first25=peer[early].min(),
           loaded_diff=median_motion(early),secondary_diff=median_motion(late),min_distance=active[opening].min(),
           lift_height=(x['finger_global'][first_at(t,mid),h,f,2]-x['finger_global'][on,h,f,2]),
           cross_side=keys[active_range,1-h].min(),cross_frac=(keys[opening,1-h].min((1,2))<.004).mean())
    return z
def main():
    rows=[];start=time.monotonic()
    for j,r in enumerate(read(OUT/'index.json')):
        p=OUT/'raw'/f"{r['episode']:03}.npz"
        rows.append(analyze(dict(np.load(p))))
        if j%40==0:print(j,round(time.monotonic()-start,1),flush=True)
    print(Counter((r['h'],r['f'],r['b'])for r in rows))
    print('center agrees',sum(r['same_center']for r in rows),'closed',np.sum([r['closed_during']for r in rows],0))
    for key in ('rise','pre_rise','dt','plate_early','stand_early','frame_early','clearance_all','active_early_frac','active_frac','other_frac','other_start','cross_side','cross_frac','lift_height'):
        v=[r[key]for r in rows]
        print(key,q(v))
    emit(OUT/'clearance.json',dict(rows=rows))
if __name__=='__main__':main()
