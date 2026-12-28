"""Generate motion labels for existing training-only queries, separate from inference."""
from generalist_codec_late import (CLEAR,LATE,INNER,PLANES,ORIGIN,HALF,raw,index,load,sha,save,read,emit,
                                   np,torch,Path,Rotation,extent,allowed)
import sys,time
DEST=Path('out/recheck/night-generalist-late-fit')
BANK=LATE/'bank'
LEADS=(16,48)
NAMES=('dx_m','dy_m','dz_m','proximity_fraction','tangent_mps','jaw_excursion_rad','slow_fraction')
def motion(x,Q,g,held,ticks):
    # All lengths in chamber coordinates. At corners, use the nearest wall to
    # the box at the beginning of the segment and require continuity of that face.
    low,high=extent(x,Q,HALF)
    gap=np.stack((low[:,0]-INNER[0],INNER[1]-high[:,0],low[:,1]-INNER[2],
                  INNER[3]-high[:,1],low[:,2]-INNER[4]),1)
    inside=(gap.min(1)>=-.015)&(high[:,2]<PLANES[5]-.025)
    adjacent=inside[:,None]&(abs(gap)<=.006)
    n=len(x);t=np.arange(n)
    a=np.maximum(t-3,0);b=np.minimum(t+3,n-1)
    vel=50*(x[b]-x[a])/(b-a)[:,None]
    tangent=np.sqrt(np.maximum(0,np.sum(vel**2,axis=1)[:,None]-vel[:,[0,0,1,1,2]]**2))
    # Pick a single nearest face per observation to avoid double counting at corners.
    which=np.where(adjacent,np.abs(gap),1.).argmin(1)
    near=adjacent[t,which];speed=tangent[t,which]
    traj=np.zeros((len(ticks),len(LEADS),len(NAMES)),np.float32)
    valid=np.zeros(traj.shape[:2],bool);touch=np.zeros_like(valid)
    for k,h in enumerate(LEADS):
        eligible=ticks+h<n;ix=np.flatnonzero(eligible);q=ticks[ix]
        window=q[:,None]+np.arange(h+1)
        uninterrupted=held[window].all(1)
        ix=ix[uninterrupted.any(1)];hand=uninterrupted[uninterrupted.any(1)].argmax(1)
        w=ticks[ix,None]+np.arange(h+1)
        # Support remains uninterrupted in the same hand. Never splice motions
        # across handoff or rely on a future re-grasp to call an interval held.
        valid[ix,k]=True
        count=near[w].sum(1);den=np.maximum(count,1)
        touch[ix,k]=count>=h//2
        traj[ix,k,:3]=x[w[:,-1]]-x[w[:,0]]
        traj[ix,k,3]=count/(h+1)
        traj[ix,k,4]=(near[w]*speed[w]).sum(1)/den
        traj[ix,k,5]=np.ptp(g[w,hand[:,None]],axis=1)
        traj[ix,k,6]=np.sum(near[w]&(speed[w]<.04),axis=1)/den
        traj[~touch[:,k],k,4]=0
        traj[~touch[:,k],k,6]=0
    assert np.isfinite(traj).all() and (touch<=valid).all() and (traj[~valid]==0).all()
    return traj,valid,touch
def main():
    assert __debug__ and allowed(DEST) and not (DEST/'plan.json').exists()
    DEST.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    assert sha(BANK/'index.json')=='e843559389f5f75a8820b6b1246e9913f7d34b4d996cd65bf68e899db4bc5ce6'
    info=read(LATE/'index.json');by={r['episode']:r for r in info['records']}
    clear={r['episode']:r for r in read(CLEAR/'index.json')['records']}
    assert len(by)==len(clear)==216 and set(by)==set(clear)
    out={};start=time.time()
    for row in index():
        assert allowed(DEST)
        i=row['episode'];meta=by[i];assert meta['split']=='train' and row['action_hash']==meta['action_hash']==clear[i]['action_hash']
        p=LATE/'train'/f'{i:03}.pt';c=CLEAR/'train'/f'{i:03}.pt'
        assert sha(p)==meta['sha256'] and sha(c)==clear[i]['sha256']
        block=load(p);z=load(c);ticks=torch.where(block['keep'])[0]
        assert block['episode']==z['episode']==i and len(ticks)==meta['balanced']
        a,q,_,_,_,pose,_=raw(row)
        x=pose[:,1,:3]-ORIGIN
        Q=Rotation.from_quat(pose[:,1,3:]).as_matrix()
        traj,valid,touch=motion(x,Q,q[:,[65,69]],block['held'].numpy(),ticks.numpy())
        assert np.all(z['mask'][ticks,1:3].numpy()<=valid)
        tracked=dict(ix=ticks,episode=torch.full_like(ticks,i),motion=torch.from_numpy(traj),
              motion_mask=torch.from_numpy(valid),surface_mask=torch.from_numpy(touch))
        for key,value in tracked.items():out.setdefault(key,[]).append(value)
    out={k:torch.cat(v) for k,v in out.items()}
    assert len(out['ix'])==15936 and len(torch.unique(out['episode']))==216
    active=out['surface_mask'];t=out['motion']
    slow=(t[:,:,6]>=.50)&active;fast=(t[:,:,4]>.08)&active
    print('support',out['motion_mask'].sum(0),'surface',active.sum(0),'slow',slow.sum(0),'fast',fast.sum(0),flush=True)
    for m in [slow[:,0],fast[:,0],active[:,0]]:
        print('n,ep',int(m.sum()),len(torch.unique(out['episode'][m])),'speed p10/50/90',torch.quantile(t[m,0,4],torch.tensor([.1,.5,.9])))
    for k in range(2):
        m=out['motion_mask'][:,k];print('h',LEADS[k],'p50 p90 p99',torch.quantile(t[m,k].abs(),torch.tensor([.50,.90,.99]),dim=0))
    assert (active.sum(0)>250).all() and (slow.sum(0)>10).all() and (fast.sum(0)>100).all()
    p=DEST/'held-motion.pt';save(dict(out,split='train',channels=NAMES,leads=LEADS),p)
    refs=[Path(__file__).resolve(),Path('iteration/generalist_codec_late.py'),Path('iteration/generalist_demo_late_targets.py'),
          BANK/'index.json',LATE/'index.json',CLEAR/'index.json',p]
    emit(DEST/'motion.json',dict(split='train',episodes=216,windows=len(t),leads=LEADS,channels=NAMES,
        support=out['motion_mask'].sum(0),proximity=active.sum(0),slow=slow.sum(0),fast=fast.sum(0),files={str(p):sha(p)for p in refs},
        notes='Every forecast interval requires at least one same hand supporting the sponge throughout. Tangential speed and slow fraction are supervised only if near an inner chamber plane (≤6mm) for at least half the future interval. Velocity uses a centered six-tick derivative. Slow means below 40mm/s near a plane. The target describes geometry rather than force or official contact. Jaw excursion is max minus min measured drive angle.'))
    print('Verified',round(time.time()-start,2),flush=True)
if __name__=='__main__':main()

