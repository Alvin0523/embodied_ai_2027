"""Training-only geometric attribution of grasp and transport attempts. No control code."""
from pathlib import Path
import hashlib,json,csv
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path('out/recheck/generalist-render/intent')
T=ROOT.parent/'targets-v1'
OBJECTS=('Chamber002','spongebody','Chamber002_01')
NAMES=('old','sponge','replacement')
def read(k):return json.loads(k.read_text())
def emit(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(obj,default=lambda x:np.asarray(x).tolist(),allow_nan=False,indent=2)+'\n')
    tmp.replace(p)
def index():
    records=read(T/'index.json')['records']
    rows={int(r['episode']):r for r in csv.DictReader(open('out/anchor-check/manifest.csv')) if r['split']=='train'}
    for r in records:
        e=r['episode']
        assert r['split']=='train' and (e==1 or rows[e]['batch']=='2') and rows[e]['action_hash']==r['action_hash']
    assert len(records)==len({r['episode'] for r in records})==216
    return records
def raw(r):
    import h5py
    e=r['episode'];n=r['frames'];t0=r['offset'];sl=slice(t0,t0+n)
    path=Path('pilot/original1/galbot_success.hdf5') if e==1 else Path(f'out/recheck/generalist-train-original/{e}/galbot_success.hdf5')
    with h5py.File(path,'r') as f:
        d=f['data/demo_0']
        a=d['actions'][sl]
        assert hashlib.sha256(a.tobytes()).hexdigest()==r['action_hash']
        q=d['obs/joint_pos'][sl];w=d['obs/eef_pos'][sl]
        rot=Rotation.from_quat(d['obs/eef_quat'][sl].reshape(-1,4)).as_matrix().reshape(n,2,3,3)
        state=lambda key:np.vstack((d['initial_state/'+key][()],d['states/'+key][()]))[sl]
        body=state('articulation/robot/root_pose')
        obj=np.stack([state('rigid_object/'+k+'/root_pose') for k in OBJECTS],axis=1)
        lid=-state('articulation/Chamber001_01/joint_position')[:,0]
    return a,q,w,rot,body,obj,lid
def norm(v):return np.linalg.norm(v,axis=-1)
def runs(b):return np.flatnonzero(np.diff(np.r_[False,b,False])).reshape(-1,2)
def first(b,n=1,default=-1):
    return next((int(i) for i,j in runs(b) if j-i>=n),default)
def angle(r):return np.rad2deg(np.arccos(np.clip(r[2,0],-1,1)))
def extract(r):
    e=r['episode'];a,q,w,rot,body,pose,lid=raw(r)
    obj=pose[:,:,:3];n=len(q);tip=w-.21*rot[:,:,:,0];g=q[:,[65,69]]
    t0=np.median(obj[15:35],axis=0)
    chamber=t0[0]
    pack=np.array([.69786,-.42227])
    # Motion-defined outcome regions for offline analysis only. Never challenge credits.
    inpack=(abs(obj[:,0,:2]-pack).max(1)<.165)&(obj[:,0,2]<.84)
    replaced=(norm(obj[:,2]-chamber)<.065)
    inside=(abs(obj[:,1,:2]-chamber[:2]).max(1)<.335)&(obj[:,1,2]<1.1)
    inside&=obj[:,1,2]>.79
    height=obj[:,:,2]-t0[None,:,2]
    onset=[first(z>.02,5)for z in height.T]
    transitions=[first(z,5)for z in (inpack,inside,replaced)]
    delivery=(inpack,inside,replaced)
    events=[];attempts=[]
    for h in (0,1):
        for s,end in runs(a[:,14+h]<0):
            s=int(s);end=int(end)
            if end-s<15:continue
            t=np.arange(s,min(end-6,n-6))
            d=norm(tip[t,h,None]-obj[t])
            delta=obj[t+6]-obj[t]
            travel=norm(delta)
            slip=norm(delta-(tip[t+6,h]-tip[t,h])[:,None,:])
            # Six-tick measured object translation close to, and moving with, a closing hand.
            support=(d<.185)&(travel>.006)&(slip<.018+.45*travel)&(g[t,h,None]>.40)
            count=support.sum(0)
            k=int(count.argmax());ii=t[support[:,k]]
            hold=len(ii)
            up=float(np.max(obj[s:end,k,2])-obj[s,k,2])
            displacement=float(np.max(norm(obj[t,k]-obj[s,k])))
            if hold<6 or (up<.018 and displacement<.04):
                attempts.append([h,s,end,int(np.argmin(d.min(0))),float(d.min()),hold])
                continue
            lo=int(ii[0]);hi=int(ii[-1]+6)
            p0=min(n-1,s+18);mid=int(ii[len(ii)//2])
            near=int(ii[np.argmin(abs(ii-(s+60)))])
            after=min(n,end+60)
            goal=first(delivery[k][s:after],5)
            gap=norm(tip[ii,h]-obj[ii,k])
            direction=rot[s,h,:,0]
            local=Rotation.from_quat(pose[s,k,3:]).inv().apply(tip[s,h]-obj[s,k])
            active=(g[ii,h]>.5)
            measured=float(np.median(g[ii[active],h])) if active.any() else float(g[mid,h])
            event=dict(hand=h,object=k,start=s,release=end,first=lo,last=hi,near=near,count=hold,
                   peak=up,travel=displacement,goal_tick=s+goal if goal>=0 else -1,
                   object_xyz=obj[s,k],tip=tip[s,h],delta=tip[s,h]-obj[s,k],local=local,
                   goal_xyz=obj[min(n-1,end),k],release_tip=tip[min(n-1,end),h],
                   median_gap=float(np.median(gap)),max_gap=float(gap.max()),median_grip=measured,
                   pitch=angle(rot[s,h]),axis=direction,approach=tip[s,h]-tip[max(0,s-24),h],
                   wrist=w[s,h],base=body[s,:3],left_closed=bool(a[s,14]<0),lid=float(lid[s]),
                   ambiguous=bool(np.partition(count,1)[1]>.2*hold))
            events.append(event)
    events.sort(key=lambda z:z['start'])
    choice=[];arrival=[]
    for k in range(3):
        options=[j for j,z in enumerate(events) if z['object']==k and not z['ambiguous']]
        choice.append(options[0]if options else -1)
        landed=[j for j in options if events[j]['goal_tick']>=0 and events[j]['goal_tick']<=events[j]['last']+65]
        arrival.append(landed[-1]if landed else -1)
    opened=first(lid>.62,8)
    shut=first(lid[opened+50:]<.1,8) if opened>=0 else -1
    shut=shut+opened+50 if shut!=-1 else -1
    detail=[]
    for v in [opened,shut]:
        if v<0:continue
        near=tip[max(0,v-12):v+13].mean(0)
        detail.append(dict(tick=v,tip=near,closure=(a[v,14:16]<0).tolist(),grip=g[v],vertical=tip[min(n-1,v+12),:,2]-tip[max(0,v-12),:,2]))
    return dict(episode=e,frames=n,source_offset=r['offset'],narrow_layout=pose[0,1].round(4),
                first_lift=onset,first_arrival=transitions,opened=opened,shut=shut,lid_detail=detail,
                terminal=[bool(inpack[-1]),bool(replaced[-1]),bool(lid[-1]<.1)],events=events,rejected=attempts,
                pick=choice,arrival=arrival)
def run():
    rows=index();allrows=[]
    for j,r in enumerate(rows):
        d=extract(r);allrows.append(d)
        if j%40==0:print(j,d['episode'],d['pick'],d['arrival'],flush=True)
    emit(ROOT/'events.json',dict(records=allrows,note='Diagnostic labels from motion and proximity in 216 training episodes. No simulator or scorer calls.'))
if __name__=='__main__':run()
