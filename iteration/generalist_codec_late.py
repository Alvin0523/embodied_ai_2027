"""Training-only event windows for late imitation. Never imported by an actor."""
from generalist_demo_late_targets import (OUT as CLEAR, ORIGIN, PLANES, HALF, ROOT, save, read, emit, sha, fingers, margin, extent, separation, raw, index, Rotation, Path, torch, np)
from generalist_codec_intent import runs, first
from generalist_balance_rows import tags,MIX
from night_start import allowed
import time, sys
LATE=ROOT.parent/'late-v1'
CATS=('sponge_pick','carry','rim','wipe','return','replacement_pick','placement','closure')
FACES=('x-','x+','y-','y+','floor')
CAP=np.array([6,8,8,12,8,6,8,8])
# Lower chamber walls at aperture depth, measured from colliders 5,4,11,6,2.
INNER=np.array([-.34388810,.34389001,-.34076983,.35312015,-.18142603])
def pick(z,k,rng):
    if len(z)<=k:return z
    cuts=np.arange(k+1)*len(z)//k
    return z[rng.integers(cuts[:-1],cuts[1:])]
def span(n,i,j):
    t=np.arange(n);return (i<=t)&(t<j)
def load(f):return torch.load(f,weights_only=True,map_location='cpu',mmap=True)
def speed(c):
    t=np.arange(len(c));i=np.maximum(0,t-3);j=np.minimum(len(c)-1,t+3)
    return (c[j]-c[i])*(50./(j-i))[:,None]
def placement_support(n,es,hand,obj):
    run=np.zeros(n,dtype=bool)
    for e in es:
        if e['object']==obj and e['hand']==hand:
            run[e['first']:min(e['last']+1,e['release'])]=True
    return run
def extract(r,events,ticks,cl,debug=False):
    n=r['frames'];i=r['episode'];a,q,w,rot,base,obj,lid=raw(r)
    es=[e for e in events['events'] if not e['ambiguous']]
    assert (events['episode'],events['source_offset'],events['frames'])==(i,r['offset'],n)
    assert not (a[:,14:16]==0).any()
    t=np.arange(n)
    sponge=obj[:,1,:3]-ORIGIN
    Q=Rotation.from_quat(obj[:,1,3:]).as_matrix()
    low,top=extent(sponge,Q,HALF); gap=margin(low,top)
    c,P,h=fingers(q,w,rot@np.diag([1.,-1.,-1.]));c-=ORIGIN
    g=q[:,[65,69]]
    close=np.vstack((np.zeros((1,2),bool),a[:-1,14:16]<0))
    held=np.zeros((n,2),bool)
    for hand in range(2):
        m=placement_support(n,es,hand,1)&close[:,hand]&(g[:,hand]>.4)&(g[:,hand]<1.665)
        if m.any():
            held[m,hand]=separation(sponge[m],Q[m],HALF,c[m,hand],P[m,hand],h[hand]).max(1)<=.006
    assert np.array_equal(held[:,1],cl['support'].numpy())
    np.testing.assert_allclose(gap[held[:,1]],cl['clearance'][held[:,1],0,:6].numpy(),atol=1.e-7)
    m=held.any(1)
    body_speed=speed(base[:,:3]);sponge_speed=speed(sponge)
    # A floor or side move proxy requires measured motion parallel to a nearby interior plane.
    inner=np.stack([low[:,0]-INNER[0],INNER[1]-top[:,0],low[:,1]-INNER[2],INNER[3]-top[:,1],low[:,2]-INNER[4]],axis=1)
    in_lower=m&(inner.min(1)>=-.015)&(top[:,2]<PLANES[5]-.025)
    tangential=np.sqrt(np.maximum(0,np.sum(sponge_speed**2,axis=1)[:,None]-sponge_speed[:,[0,0,1,1,2]]**2))
    face=in_lower[:,None]&(abs(inner)<=.006)&(tangential>.04)
    in_aperture=(gap[:,:4].min(1)>=-.003)
    inside=(gap[:,5]<-.02)&in_aperture
    # First *measured* entry, even if handoff is ambiguous. Never infer successful carry from future presence.
    cross=first(inside,5)
    assert cross>0,(i,cross)
    entry=first(inside&m,5)
    s=[e for e in es if e['object']==1]
    y=[e for e in es if e['object']==2]
    other0=obj[20,0,:3];new=obj[:,2,:3]
    seated=np.linalg.norm(new-other0,axis=1)<.065
    seat=first(seated,5);shut=int(events['shut'])
    assert 0<seat<shut<n and s and y
    # Pre-grasp starts come from measured co-motion attempts; retries stay eligible.
    pick_s=np.zeros(n,bool);pick_y=np.zeros(n,bool)
    for group,mask in [(s,pick_s),(y,pick_y)]:
        for e in group:
            mask[max(0,e['start']-48):min(e['first']+1,e['start']+28)]=True
    carry=m&(t<cross)&(sponge[:,2]>sponge[20,2]+.015)
    rim=m&span(n,cross-64,cross+25)&(abs(gap[:,5])<.24)
    # No cross-over of an unsupported entry into a false supported class.
    if not (m[cross]&m[cross-1]):rim[:]=False
    wipe=face.any(1)
    release=max(e['release'] for e in s)
    final_interior=np.flatnonzero(in_lower&(t>cross)&(t<release))
    outside=(gap[:,1]<-.02)&(sponge[:,0]>0)
    ret=np.zeros(n,bool)
    if len(final_interior):
        leave=final_interior[-1]
        if np.any(outside[leave:release]):
            ret=m&span(n,leave,release)
    part=np.zeros(n,bool)
    for hand in (0,1):
        part|=placement_support(n,es,hand,2)&close[:,hand]&(g[:,hand]>.4)&(g[:,hand]<1.665)
    # Include transport and near-seat release under a measured approach, even if released before settling.
    placed=(part&(t<=seat+32)) | span(n,seat-20,seat+24)
    for e in y:
        if abs(e['release']-seat)<=100:
            placed|=span(n,e['release']-12,e['release']+12)
    close_lid=seated&span(n,max(shut-150,seat),shut+32)
    cohorts=np.stack((pick_s,carry,rim,wipe,ret,pick_y,placed,close_lid),axis=1)
    assert not (cohorts[:,1:5].any(1)&~m).any()
    # Use the full pre-existing set of unique cached query starts. No manufactured intermediate images.
    vr=ticks.astype('int64')
    assert len(vr)==len(np.unique(vr)) and vr.min()>=0 and vr.max()<n
    vis=np.zeros(n,bool);vis[vr]=True
    selected=np.zeros_like(cohorts)
    rng=np.random.default_rng(925071+i)
    retain=np.zeros(n,bool);retain[pick(vr,16,rng)]=True
    for j,k in enumerate(CAP):
        eligible=vis&cohorts[:,j]
        # Allocate scarce per-face wipe examples first, then spread the rest over measured time.
        if CATS[j]=='wipe':
            for f in range(5):
                candidates=np.flatnonzero(eligible&face[:,f])
                selected[pick(candidates,2,rng),j]=True
        elif CATS[j]=='placement':
            selected[pick(np.flatnonzero(eligible&(abs(t-seat)<25)),3,rng),j]=True
        elif CATS[j]=='closure':
            selected[pick(np.flatnonzero(eligible&span(n,shut-44,shut+1)),4,rng),j]=True
        selected[pick(np.flatnonzero(eligible&~selected[:,j]),k-selected[:,j].sum(),rng),j]=True
    assert np.all(~selected|cohorts) and np.all(~selected|vis[:,None])
    keep=selected.any(1)|retain
    def signals(j):
        if j<0 or j>=n or not m[j]:return None
        hand=int(held[j].argmax());mid=c[j,hand].mean(0)
        yaw=Rotation.from_quat(base[j,3:]).as_euler('xyz')[2]
        return dict(tick=int(j),hand=hand,grip=float(g[j,hand]),cmd=float(a[j,14+hand]),
              offset_mm=1000*(Q[j].T@(mid-sponge[j])),pad_in_chamber_mm=mid*1e3,
              xyz_mm=1e3*sponge[j],gap_mm=1e3*gap[j],velocity_mps=sponge_speed[j],
              base_velocity_mps=body_speed[j],base_yaw_rad=float(yaw))
    # Quantitative comparisons use the first downward crossing, not the arbitrary first detected contact.
    down=np.flatnonzero((gap[:-1,5]>0)&(gap[1:,5]<=0)&(t[:-1]<cross)&(gap[1:,1]>0))
    edge=int(down[-1]+1) if len(down) else -1
    initial=first(carry,4)
    meta=dict(episode=i,split='train',frames=n,action_hash=r['action_hash'],offset=r['offset'],source_sha=r['source_sha'],
              first_pick=signals(initial),cross_before=signals(edge-40) if edge>=40 else None,
              cross=signals(edge),first_interior=cross,first_held_interior=entry,seat=seat,shut=shut,
              balanced=int(keep.sum()),visual=len(vr),eligible=cohorts[vr].sum(0),selected=selected.sum(0),
              physical=cohorts.sum(0),held=held.sum(0),wipe_faces=face[vr].sum(0),selected_faces=face[selected[:,3]].sum(0))
    masks=dict(cohort=cohorts,selected=selected,face=face,held=held,retain=retain,keep=keep,visual=vis)
    packet=dict(episode=i,split='train',frames=n,action_hash=r['action_hash'],categories=CATS,faces=FACES,
          **{key:torch.from_numpy(val)for key,val in masks.items()})
    return packet,meta
def run(check=False):
    assert __debug__ and allowed(LATE) and (check or not (LATE/'index.json').exists())
    t0=time.monotonic();torch.set_num_threads(1)
    rows=index();tab=tags()
    records={r['episode']:r for r in read(CLEAR/'index.json')['records']}
    events={r['episode']:r for r in read(ROOT/'events.json')['records']}
    assert len(rows)==216 and set(events)==set(records)==set(r['episode']for r in rows)
    out=[]
    if not check:(LATE/'train').mkdir(exist_ok=True,parents=True)
    for j,r in enumerate(rows):
        assert allowed(LATE)
        i=r['episode'];src=CLEAR/'train'/f'{i:03}.pt'
        assert sha(src)==records[i]['sha256'] and records[i]['action_hash']==r['action_hash']
        cl=load(src)
        assert cl['episode']==i and cl['split']=='train' and cl['action_hash']==r['action_hash']
        d,m=extract(r,events[i],np.sort(tab[i][:,1]),cl)
        if not check:
            path=LATE/'train'/f'{i:03}.pt';save(d,path)
            m['sha256']=sha(path)
        out.append(m)
        if (j+1)%36==0:print('episodes',j+1,'elapsed',round(time.monotonic()-t0,2),flush=True)
    totals={}
    for key in ['physical','eligible','selected','wipe_faces','selected_faces','held','visual','balanced']:
        a=np.array([r[key] for r in out]);totals[key]=dict(rows=a.sum(0).tolist(),episodes=(a>0).sum(0).tolist())
        print(key,totals[key],flush=True)
    if check:return
    pins=[Path(__file__),Path('iteration/generalist_demo_late_targets.py'),ROOT/'events.json',CLEAR/'index.json',MIX/'queries.npz',MIX/'cohorts.json']
    emit(LATE/'index.json',dict(version='late-v1',split='train',episodes=216,records=out,categories=CATS,faces=FACES,
        source={str(p):sha(p) for p in pins},totals=totals,cap=CAP,rate_hz=50,notes=[
        'All times are manifest observation rows. Selection is offline training-only; the actor cannot read these masks.',
        'Cohort columns overlap. Selected is stratified per episode and class on actual cached starts only. Keep is their union with 16 uniform-time retain samples per episode.',
        'Sponge support is measured co-motion attribution, prior closed action, driven finger in (.4,1.665) and both pad boxes within 6 mm on each SAT axis. Either hand can count. No force data.',
        'Rim requires support at entry. Wipe requires held interior motion parallel to a physical wall or floor at >40mm/s within 6mm of plane. Geometric proxy only. Return is held exit toward the positive X table.',
        'Placement includes supported transport or a window near actual placement and release. Closure includes the final approach with part within 65mm of its reference and the last hinge return.',
        'Velocity is a centered 6-tick difference, world m/s. Offsets describe pad midpoint minus sponge center in sponge axes. Gap order is sponge x− x+ y− y+ floor lip, millimetres.']))
if __name__=='__main__':run('--check' in sys.argv)

